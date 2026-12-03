"""Resumable experiment grid: calibrate, derive, and compare across pairs and windows.

One provider A is compared with several B providers ("pairs") at several Pi
context windows. For each window:

1. Calibration: one fixed-provider run on A and on every B (A is shared by all pairs).
2. Derivation, per pair: a compaction-aware-multi config (segment forecasts from
   that window's A and B calibration runs) and the timing control's switch point
   (one fewer than the earliest first compaction in those runs, at least 1).
3. Evaluation, per repeat: fixed-A once (shared by every pair), then per pair
   fixed-B, compaction-aware-multi and switch-at-request. Arm order rotates by
   repeat. Calibration runs are never reused as evaluation runs.

Phases run in order: calibration and the first evaluation block of each window,
then the remaining repeats, so both windows are covered before replication.

Checkpointing: every attempt has its own folder under jobs/. An attempt is done
when its summary.json exists, or final when error.json exists (the harness
raised; recorded by exception type only, never retried). A folder with neither
was interrupted: it is renamed <job>.interrupted-N, its spend is counted from
its gateway journal, and the attempt runs again. Derived configs and switch
points are written once and reused. results.json and ledger.json are rewritten
atomically after every attempt, and spec.json must match on resume.

Spend: every run has a hard cap enforced by the gateway before each dispatch
(TaskRunConfig.max_usd). A run launches only if the ledger (finished,
failed and interrupted spend plus --already-spent-usd) plus the caps of the runs
in flight plus its own cap fits under --total-cap-usd. So the total cannot pass
the cap even across restarts.

Dry-run by default; --execute makes billable requests.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from .calibration import attempt_metrics, load_key, validate_feasibility
from .compare import attempt_spend, outside_access_mentions, routing_metrics, tests_unchanged
from .derive_adaptive_config import manifest_prices
from .derive_multi_boundary_config import derive_boundaries, split_segments
from .phase1 import read_journal
from .policy import (FixedPolicy, RoutingPolicy, SwitchAtRequestPolicy, load_multi_boundary_policy)
from .task_harness import TaskRunConfig, TaskRunner, TaskSpec, verify_task_starts_failing

ARMS = ("fixed-b", "multi", "timing")


@dataclass(frozen=True)
class Job:
    job_id: str
    phase: str
    window: str
    kind: str          # "calibration" or "evaluation"
    arm: str           # fixed-a, fixed-b, multi, timing
    pair: str | None   # None for A runs
    repeat: int


def plan_jobs(spec: Mapping[str, Any]) -> list[list[Job]]:
    """Phases of jobs in run order; jobs within a phase may run concurrently."""
    pairs = list(spec["pairs"])
    windows = [w["name"] for w in spec["windows"]]
    phases: list[list[Job]] = []
    for repeat in range(spec["repeats"]):
        for window in windows:
            if repeat == 0:
                phases.append([Job(f"cal-{window}-A", f"cal-{window}", window, "calibration", "fixed-a", None, 0)] +
                              [Job(f"cal-{window}-{p}", f"cal-{window}", window, "calibration", "fixed-b", p, 0)
                               for p in pairs])
            arms = [("fixed-a", None)] + [(arm, p) for p in pairs for arm in ARMS]
            shift = repeat % len(arms)
            arms = arms[shift:] + arms[:shift]
            phases.append([Job(f"eval-{window}-r{repeat}-{arm}" + (f"-{p}" if p else ""), f"eval-{window}-r{repeat}",
                               window, "evaluation", arm, p, repeat) for arm, p in arms])
    return phases


def atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def journal_spend(folder: Path, bound: Decimal) -> Decimal:
    """Spend of an unfinished attempt: inline costs, or the bound for billed calls without one."""
    total = Decimal(0)
    for row in read_journal(folder / "journals" / "gateway.jsonl") if (folder / "journals" / "gateway.jsonl").exists() else []:
        if row.get("event") != "request_finished":
            continue
        cost = row.get("inline_cost_usd")
        if cost is not None:
            total += Decimal(str(cost))
        elif row.get("generation_id") or row.get("status") == "completed":
            total += bound
    return total


def classify(folder: Path) -> str:
    if (folder / "summary.json").exists():
        return "done"
    if (folder / "error.json").exists():
        return "failed"
    return "interrupted" if folder.exists() else "pending"


class Grid:
    def __init__(self, spec: Mapping[str, Any], root: Path, *, run_attempt: Callable[..., dict[str, Any]],
                 prices: Mapping[str, Mapping[str, Any]], log: Callable[[str], None] = print) -> None:
        self.spec, self.root, self.run_attempt, self.prices, self.log = spec, root, run_attempt, prices, log
        self.jobs_dir, self.config_dir = root / "jobs", root / "configs"
        self.bound = Decimal(str(spec["request_bound_usd"]))
        self.windows = {w["name"]: w for w in spec["windows"]}
        self.rows: dict[str, dict[str, Any]] = {}
        self.extra_spend: dict[str, str] = {}

    # --- checkpoint state -------------------------------------------------
    def prepare(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(exist_ok=True)
        self.config_dir.mkdir(exist_ok=True)
        spec_path = self.root / "spec.json"
        if spec_path.exists():
            if json.loads(spec_path.read_text(encoding="utf-8")) != json.loads(json.dumps(self.spec, default=str)):
                raise ValueError("spec.json differs from this run's spec; use a new output folder")
        else:
            atomic_write_json(spec_path, self.spec)
        ledger_path = self.root / "ledger.json"
        if ledger_path.exists():
            self.extra_spend = json.loads(ledger_path.read_text(encoding="utf-8")).get("interrupted", {})
        for phase in plan_jobs(self.spec):
            for job in phase:
                folder = self.jobs_dir / job.job_id
                state = classify(folder)
                if state == "done":
                    self.rows[job.job_id] = self.row(job, folder)
                elif state == "failed":
                    self.rows[job.job_id] = json.loads((folder / "error.json").read_text(encoding="utf-8"))
                elif state == "interrupted":
                    self.set_aside(job, folder)
        self.save()

    def set_aside(self, job: Job, folder: Path) -> None:
        n = 1
        while (folder.parent / f"{job.job_id}.interrupted-{n}").exists():
            n += 1
        target = folder.parent / f"{job.job_id}.interrupted-{n}"
        spend = journal_spend(folder, self.bound)
        os.replace(folder, target)
        self.extra_spend[target.name] = str(spend)
        self.log(f"{job.job_id}: interrupted attempt kept as {target.name}, spend ~${spend:.4f} counted; will rerun")

    def spent(self) -> Decimal:
        total = Decimal(str(self.spec.get("already_spent_usd", "0")))
        total += sum((Decimal(r["spend_used_for_budget_usd"]) for r in self.rows.values()), Decimal(0))
        total += sum((Decimal(v) for v in self.extra_spend.values()), Decimal(0))
        return total

    def save(self) -> None:
        atomic_write_json(self.root / "ledger.json", {
            "total_cap_usd": str(self.spec["total_cap_usd"]), "spent_usd": str(self.spent()),
            "already_spent_usd": str(self.spec.get("already_spent_usd", "0")),
            "attempts": {k: r["spend_used_for_budget_usd"] for k, r in sorted(self.rows.items())},
            "interrupted": self.extra_spend})
        atomic_write_json(self.root / "results.json", {"rows": [self.rows[k] for k in sorted(self.rows)],
                                                       "spent_usd": str(self.spent())})

    def row(self, job: Job, folder: Path) -> dict[str, Any]:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        initial = self.spec["provider_a"] if job.arm != "fixed-b" else self.spec["pairs"][job.pair]["provider"]
        task = TaskSpec.load(Path(self.spec["task"]))
        return {"job_id": job.job_id, "phase": job.phase, "window": job.window, "kind": job.kind, "arm": job.arm,
                "pair": job.pair, "repeat": job.repeat, **attempt_metrics(summary, initial),
                **routing_metrics(folder, summary), "tests_unchanged": tests_unchanged(task, folder / "work"),
                "outside_access_mentions": outside_access_mentions(folder),
                "cost_limit_reached": summary.get("cost_limit_reached"),
                "spend_used_for_budget_usd": str(attempt_spend(summary, self.prices))}

    # --- derivation ---------------------------------------------------------
    def cell_config(self, window: str, pair: str) -> tuple[Path | None, int]:
        """Multi config path (None if calibration lacks a boundary) and switch point, derived once."""
        meta_path = self.config_dir / f"{window}-{pair}.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return (self.config_dir / meta["multi_config"] if meta["multi_config"] else None), meta["switch_after"]
        a, b = self.spec["provider_a"], self.spec["pairs"][pair]["provider"]
        summaries = []
        for job_id, tag in ((f"cal-{window}-A", a), (f"cal-{window}-{pair}", b)):
            if classify(self.jobs_dir / job_id) != "done":
                raise ValueError(f"{job_id} did not finish; cannot derive {window}/{pair}")
            summaries.append((tag, json.loads((self.jobs_dir / job_id / "summary.json").read_text(encoding="utf-8"))))
        counts = []
        for _, summary in summaries:
            n = 0
            for call in summary["calls"]:
                if call["kind"] == "compaction":
                    break
                n += call["kind"] == "agent" and call.get("status", "completed") == "completed"
            counts.append(n)
        switch_after = max(1, min(counts) - 1)
        multi_name, reason = None, None
        try:
            boundaries = derive_boundaries([(tag, split_segments(s)) for tag, s in summaries], (a, b), 1)
            config = {"schema": "compaction_aware_multi/v1", "model": self.spec["model"], "providers": [a, b],
                      "initial_provider": a, "margin_usd": str(self.spec["margin_usd"]),
                      "tokens_per_byte": str(self.spec["tokens_per_byte"]), "max_switches": None,
                      "prices": manifest_prices(Path(self.spec["pairs"][pair]["feasibility"]) / "manifest.json",
                                                self.spec["model"], (a, b)),
                      "boundaries": boundaries}
            multi_name = f"{window}-{pair}.multi.json"
            atomic_write_json(self.config_dir / multi_name, config)
            load_multi_boundary_policy(self.config_dir / multi_name, self.spec["model"])  # validate
        except (ValueError, KeyError, statistics.StatisticsError) as exc:
            multi_name, reason = None, type(exc).__name__
        atomic_write_json(meta_path, {"window": window, "pair": pair, "switch_after": switch_after,
                                      "first_compaction_agent_counts": counts, "multi_config": multi_name,
                                      "multi_unavailable_reason": reason,
                                      "boundaries": (len(json.loads((self.config_dir / multi_name).read_text())["boundaries"])
                                                     if multi_name else 0)})
        self.log(f"derived {window}/{pair}: switch_after={switch_after}, multi={'yes' if multi_name else 'no (' + str(reason) + ')'}")
        return (self.config_dir / multi_name if multi_name else None), switch_after

    def make_policy(self, job: Job) -> tuple[RoutingPolicy, str] | None:
        a = self.spec["provider_a"]
        if job.arm == "fixed-a":
            return FixedPolicy(a), a
        b = self.spec["pairs"][job.pair]["provider"]
        if job.arm == "fixed-b":
            return FixedPolicy(b), b
        multi, switch_after = self.cell_config(job.window, job.pair)
        if job.arm == "timing":
            return SwitchAtRequestPolicy(a, b, switch_after), a
        if multi is None:
            return None
        return load_multi_boundary_policy(multi, self.spec["model"]), a

    # --- execution ----------------------------------------------------------
    def run(self) -> str | None:
        cap = Decimal(str(self.spec["total_cap_usd"]))
        stop_reason = None
        for phase in plan_jobs(self.spec):
            todo = [j for j in phase if j.job_id not in self.rows]
            if not todo:
                continue
            in_flight: dict[Future, tuple[Job, Decimal]] = {}
            with ThreadPoolExecutor(max_workers=self.spec["concurrency"]) as pool:
                queue = list(todo)
                while queue or in_flight:
                    while queue and len(in_flight) < self.spec["concurrency"] and not stop_reason:
                        job = queue[0]
                        run_cap = Decimal(str(self.windows[job.window]["run_cap_usd"]))
                        committed = self.spent() + sum((c for _, c in in_flight.values()), Decimal(0))
                        if committed + run_cap > cap:
                            if not in_flight:
                                stop_reason = f"total cap: ${committed:.4f} committed + ${run_cap} run cap > ${cap}"
                            break
                        queue.pop(0)
                        try:
                            made = self.make_policy(job)
                        except ValueError as exc:
                            self.rows[job.job_id] = self.error_row(job, "derive_" + type(exc).__name__, Decimal(0))
                            self.save()
                            continue
                        if made is None:
                            self.rows[job.job_id] = self.error_row(job, "multi_config_unavailable", Decimal(0))
                            self.save()
                            continue
                        policy, initial = made
                        folder = self.jobs_dir / job.job_id
                        window = self.windows[job.window]
                        future = pool.submit(self.run_attempt, policy, initial, folder, uuid4().hex[:12], window)
                        in_flight[future] = (job, run_cap)
                        self.log(f"start {job.job_id} (cap ${run_cap}, committed ${committed + run_cap:.4f})")
                    if stop_reason and not in_flight:
                        break
                    if not in_flight:
                        continue
                    done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    for future in done:
                        job, _ = in_flight.pop(future)
                        folder = self.jobs_dir / job.job_id
                        try:
                            future.result()
                            self.rows[job.job_id] = self.row(job, folder)
                            r = self.rows[job.job_id]
                            self.log(f"done  {job.job_id}: cost ${float(r['spend_used_for_budget_usd']):.4f} "
                                     f"score {r['score_tests_passed']}/{r['score_tests_total']} "
                                     f"compactions {r['compaction_count']} switches {r['requested_switches']} "
                                     f"wall {r['wall_time_s']:.0f}s | spent ${self.spent():.4f}")
                        except Exception as exc:  # record type only; never replay automatically
                            spend = journal_spend(folder, self.bound) if folder.exists() else Decimal(0)
                            self.rows[job.job_id] = self.error_row(job, type(exc).__name__, spend)
                            if folder.exists():
                                atomic_write_json(folder / "error.json", self.rows[job.job_id])
                            self.log(f"error {job.job_id}: {type(exc).__name__}, spend ~${spend:.4f}")
                        self.save()
            if stop_reason:
                break
        self.save()
        self.log(f"finished: spent ${self.spent():.4f} of ${cap}" + (f"; stopped: {stop_reason}" if stop_reason else ""))
        return stop_reason

    def error_row(self, job: Job, error: str, spend: Decimal) -> dict[str, Any]:
        return {"job_id": job.job_id, "phase": job.phase, "window": job.window, "kind": job.kind, "arm": job.arm,
                "pair": job.pair, "repeat": job.repeat, "error": error, "spend_used_for_budget_usd": str(spend)}


def load_spec(path: Path) -> dict[str, Any]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    for key in ("task", "model", "provider_a", "pairs", "windows", "repeats", "concurrency", "total_cap_usd",
                "request_bound_usd", "max_requests", "wall_time_seconds", "margin_usd", "tokens_per_byte"):
        if key not in spec:
            raise ValueError(f"spec is missing {key}")
    if spec["repeats"] < 1 or spec["concurrency"] < 1 or not spec["pairs"] or not spec["windows"]:
        raise ValueError("spec needs pairs, windows, repeats >= 1 and concurrency >= 1")
    return spec


def check_feasibility(spec: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Prices from each pair's feasibility manifest; readiness per provider.

    By default a pair's own reconciled report must pass every check for both
    providers. spec["provider_evidence"] may name, per provider tag, another
    feasibility folder whose reconciled report passed that provider's checks
    (e.g. when a later probe saw no cache reads on a provider that had passed
    before). Prices must agree across every manifest that lists a provider.
    """
    prices: dict[str, Mapping[str, Any]] = {}
    evidence = spec.get("provider_evidence", {})
    for pair in spec["pairs"].values():
        folder = Path(pair["feasibility"])
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        report = json.loads((folder / "summary-reconciled.json").read_text(encoding="utf-8"))
        tags = (spec["provider_a"], pair["provider"])
        if not any(t in evidence for t in tags):
            endpoints = validate_feasibility(manifest, report, spec["model"], *tags)
        else:
            if manifest.get("model") != spec["model"]:
                raise ValueError("feasibility manifest model differs from requested model")
            if not report.get("same_actual_model_across_endpoints"):
                raise ValueError("feasibility did not establish one actual model on both providers")
            endpoints = {e["tag"]: e for e in manifest.get("endpoints", [])}
            for tag in tags:
                source = Path(evidence[tag]) if tag in evidence else folder
                source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
                source_report = json.loads((source / "summary-reconciled.json").read_text(encoding="utf-8"))
                checks = source_report.get("endpoints", {}).get(tag, {})
                if tag not in endpoints or source_manifest.get("model") != spec["model"] or any(
                        checks.get(k) != "pass" for k in ("tool_round_trip", "provider_identity", "cache_reads", "billing")):
                    raise ValueError(f"{tag} has not passed reconciled tool/cache/provider/billing checks")
                source_prices = {e["tag"]: e["pricing"] for e in source_manifest["endpoints"]}
                if source_prices.get(tag) != endpoints[tag]["pricing"]:
                    raise ValueError(f"{tag} prices differ between {source} and {folder}")
        for tag in tags:
            if tag in prices and prices[tag] != endpoints[tag]["pricing"]:
                raise ValueError(f"feasibility manifests disagree on {tag} prices")
            prices[tag] = endpoints[tag]["pricing"]
    return prices


def estimate(spec: Mapping[str, Any]) -> tuple[int, Decimal]:
    jobs = [j for phase in plan_jobs(spec) for j in phase]
    caps = {w["name"]: Decimal(str(w["run_cap_usd"])) for w in spec["windows"]}
    return len(jobs), sum((caps[j.window] for j in jobs), Decimal(0))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--execute", action="store_true", help="Make billable requests")
    args = parser.parse_args(argv)
    try:
        spec = load_spec(args.spec)
        task = TaskSpec.load(Path(spec["task"]))
        prices = check_feasibility(spec)
        verify_task_starts_failing(task)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    n, worst = estimate(spec)
    print(json.dumps({"jobs": n, "phases": [[j.job_id for j in p] for p in plan_jobs(spec)],
                      "sum_of_run_caps_usd": str(worst), "total_cap_usd": str(spec["total_cap_usd"]),
                      "already_spent_usd": str(spec.get("already_spent_usd", "0")), "prices": prices}, indent=2))
    if not args.execute:
        print("Dry run only. Add --execute to make billable requests.")
        return
    key = load_key(args.env_file)
    if not key:
        parser.error("set OPENROUTER_API_KEY or provide --env-file")

    def run_attempt(policy: RoutingPolicy, initial: str, folder: Path, marker: str,
                    window: Mapping[str, Any]) -> dict[str, Any]:
        config = TaskRunConfig(spec["model"], args.pi_bin, context_window=window["context_window"],
                               reserve_tokens=window["reserve_tokens"], max_output_tokens=spec.get("max_output_tokens", 2048),
                               max_requests=spec["max_requests"], wall_time_s=spec["wall_time_seconds"],
                               billing_wait_s=5, accept_inline_cost=True,
                               max_usd=Decimal(str(window["run_cap_usd"])),
                               request_bound_usd=Decimal(str(spec["request_bound_usd"])))
        return TaskRunner(task, config, key).run(policy, initial, folder, marker)

    root = args.output_dir.resolve()
    log_path = root / "grid.log"
    root.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    grid = Grid(spec, root, run_attempt=run_attempt, prices=prices, log=log)
    grid.prepare()
    grid.run()


if __name__ == "__main__":
    main()
