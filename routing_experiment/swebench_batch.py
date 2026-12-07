"""Paired SWE-bench runs: every instance under every arm, with a hard total spend cap.

An arm is NAME=fixed:<openrouter endpoint tag> or NAME=router:<router config path>,
optionally followed by ,strategy=<compaction strategy> (default pi-default), e.g.
ledger=fixed:morph/fp8,strategy=ledger-code.
Jobs are ordered instance by instance (arm order rotates per instance) and run
concurrently, so the arms of one instance usually run at the same time and see
the same provider conditions.

Spend: each run has its own cap (--per-run-cap-usd), enforced by the gateway
before every dispatch. A run starts only if spend so far (finished runs, plus
interrupted runs counted from their gateway journals, plus --already-spent-usd)
plus the caps of the runs in flight plus its own cap fits under --total-cap-usd,
so the total cannot pass the cap, even across restarts.

Checkpointing: a job is done when <output>/<instance>/<arm>/summary.json exists.
A job folder without one was interrupted: it is renamed <arm>.interrupted-N,
its spend is counted, and the job runs again. A runner that exits without a
summary gets error.json with its exit code only (never free-form text) and is
not retried. results.csv is rewritten after every job.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from decimal import Decimal
from pathlib import Path

from routing_experiment.swebench_runner import STRATEGIES, journal_spend

MANIFESTS = Path(__file__).parent / "swebench_manifests"
BOUND = Decimal("0.01")


def parse_arm(text: str) -> tuple[str, str, str, str]:
    name, _, spec = text.partition("=")
    spec, _, option = spec.partition(",")
    kind, _, value = spec.partition(":")
    if not name or kind not in ("fixed", "router") or not value:
        raise argparse.ArgumentTypeError("arm must be NAME=fixed:<endpoint> or NAME=router:<config>[,strategy=<s>]")
    strategy = "pi-default"
    if option:
        key, _, strategy = option.partition("=")
        if key != "strategy" or strategy not in STRATEGIES:
            raise argparse.ArgumentTypeError(f"arm option must be strategy=<one of {', '.join(STRATEGIES)}>")
    return name, kind, value, strategy


def jobs(instances: list[str], arms: list[tuple], repeats: int = 1) -> list[tuple[str, tuple]]:
    """(instance key, arm) in run order; with repeats > 1 the key is r<k>/<instance>."""
    out = []
    for r in range(repeats):
        for i, iid in enumerate(instances):
            k = (r * len(instances) + i) % len(arms)
            key = f"r{r + 1}/{iid}" if repeats > 1 else iid
            out += [(key, arm) for arm in arms[k:] + arms[:k]]
    return out


def run_spend(folder: Path) -> Decimal:
    summary = folder / "summary.json"
    if summary.exists():
        cost = (json.loads(summary.read_text()).get("billing") or {}).get("total_cost_usd")
        if cost is not None:
            return Decimal(str(cost))
    # No summary, or its total is null because a charge was still pending: the
    # journal has every inline cost (in-flight requests counted at the bound).
    return journal_spend(folder / "journals" / "gateway.jsonl", BOUND)


def command(args: argparse.Namespace, iid: str, arm: tuple, out: Path) -> list[str]:
    kind, value = arm[1], arm[2]
    strategy = arm[3] if len(arm) > 3 else "pi-default"
    cmd = [sys.executable, "-m", "routing_experiment.swebench_runner",
           "--manifest", str(MANIFESTS / f"{iid.split('/')[-1]}.json"), "--output-dir", str(out),
           "--model", args.model, "--max-usd", str(args.per_run_cap_usd), "--env-file", str(args.env_file),
           "--context-window", str(args.context_window), "--reserve-tokens", str(args.reserve_tokens),
           "--max-requests", str(args.max_requests), "--timeout", str(args.timeout),
           "--swebench-python", args.swebench_python, "--summary-max-words", str(args.summary_max_words),
           "--compaction-strategy", strategy, "--keep-recent-tokens", str(args.keep_recent_tokens),
           "--max-output-tokens", str(args.max_output_tokens), "--grade"]
    cmd += ["--gateway-provider", value] if kind == "fixed" else ["--router-config", value]
    return cmd


def row(iid: str, arm: str, folder: Path) -> dict:
    r: dict = {"instance": iid.split("/")[-1], "repeat": iid.split("/")[0] if "/" in iid else "r1", "arm": arm}
    if (folder / "error.json").exists():
        return {**r, "error": "runner_exit_" + str(json.loads((folder / "error.json").read_text())["exit_code"])}
    s = json.loads((folder / "summary.json").read_text())
    b, g, routing = s.get("billing") or {}, s.get("grade") or {}, (s.get("billing") or {}).get("routing") or {}
    gs = s.get("grade_stashed") or {}
    agent = s.get("agent") or {}
    return {**r, "strategy": (s.get("compaction_strategy") or {}).get("name", "pi-default"),
            "compactions_failed": agent.get("compactions_failed"),
            "error": s.get("error"), "resolved": g.get("resolved"),
            "f2p_passed": (g.get("fail_to_pass") or {}).get("passed"),
            "p2p_failed": (g.get("pass_to_pass") or {}).get("failed"),
            "patch_bytes": (s.get("patch") or {}).get("bytes"), "stashed_resolved": gs.get("resolved"),
            "cost_usd": b.get("total_cost_usd"), "requests": b.get("request_count"),
            "compactions": b.get("compaction_count"), "agent_wall_s": s.get("agent_wall_s"),
            "agent_switches": routing.get("agent_switches"),
            "compactions_routed_away": routing.get("compaction_calls_routed_away")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--instances", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", type=parse_arm, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--total-cap-usd", type=Decimal, required=True)
    ap.add_argument("--per-run-cap-usd", type=Decimal, required=True)
    ap.add_argument("--already-spent-usd", type=Decimal, default=Decimal(0))
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--env-file", type=Path, required=True)
    ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017")
    ap.add_argument("--context-window", type=int, default=32768)
    ap.add_argument("--reserve-tokens", type=int, default=4500)
    ap.add_argument("--max-requests", type=int, default=1000)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--swebench-python", default=sys.executable)
    ap.add_argument("--repeats", type=int, default=1, help="run every instance x arm this many times (r1/, r2/, ...)")
    ap.add_argument("--summary-max-words", type=int, default=1500)
    ap.add_argument("--keep-recent-tokens", type=int, default=0)
    ap.add_argument("--max-output-tokens", type=int, default=8192,
                    help="Pi's maxTokens and the strategies' summary limit (16384 for the strategy ablation)")
    args = ap.parse_args(argv)
    for iid in args.instances:
        if not (MANIFESTS / f"{iid}.json").exists():
            ap.error(f"no manifest for {iid}")
    root = args.output_dir.absolute()
    root.mkdir(parents=True, exist_ok=True)
    spec = {"instances": args.instances, "arms": args.arms, "per_run_cap_usd": str(args.per_run_cap_usd),
            "model": args.model, "context_window": args.context_window, "reserve_tokens": args.reserve_tokens,
            "repeats": args.repeats, "summary_max_words": args.summary_max_words,
            "keep_recent_tokens": args.keep_recent_tokens, "max_output_tokens": args.max_output_tokens}
    spec_path = root / "spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != json.loads(json.dumps(spec)):
        ap.error("spec.json differs from these arguments; use a new --output-dir")
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")

    spent = args.already_spent_usd
    todo = []
    for iid, arm in jobs(args.instances, args.arms, args.repeats):
        folder = root / iid / arm[0]
        for old in folder.parent.glob(f"{arm[0]}.interrupted-*"):
            spent += run_spend(old)
        if (folder / "summary.json").exists() or (folder / "error.json").exists():
            spent += run_spend(folder)
            continue
        if folder.exists():
            n = len(list(folder.parent.glob(f"{arm[0]}.interrupted-*"))) + 1
            interrupted = folder.with_name(f"{arm[0]}.interrupted-{n}")
            folder.rename(interrupted)
            spent += run_spend(interrupted)
        todo.append((iid, arm))

    lock = threading.Lock()
    halted = threading.Event()

    def write_results() -> None:
        rows = [row(iid, arm[0], root / iid / arm[0]) for iid, arm in jobs(args.instances, args.arms, args.repeats)
                if (root / iid / arm[0] / "summary.json").exists() or (root / iid / arm[0] / "error.json").exists()]
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("repeat", "instance", "arm"), k))
        tmp = root / "results.csv.tmp"
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(root / "results.csv")

    def job(iid: str, arm: tuple[str, str, str]) -> Decimal:
        folder = root / iid / arm[0]
        folder.parent.mkdir(parents=True, exist_ok=True)
        log = folder.parent / f"{arm[0]}.log"
        with log.open("wb") as f:
            proc = subprocess.run(command(args, iid, arm, folder), stdout=f, stderr=subprocess.STDOUT)
        if not (folder / "summary.json").exists():
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "error.json").write_text(json.dumps({"exit_code": proc.returncode}) + "\n")
        cost = run_spend(folder)
        summary = folder / "summary.json"
        if summary.exists() and json.loads(summary.read_text()).get("error") == "agent_error":
            halted.set()  # e.g. the account ran out of credit: don't start more runs into the same failure
        with lock:
            write_results()
            print(json.dumps({"done": f"{iid}/{arm[0]}", "cost_usd": str(cost)}), flush=True)
        return cost

    in_flight: dict[Future, tuple[str, tuple]] = {}
    skipped = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while todo or in_flight:
            while todo and len(in_flight) < args.concurrency and not halted.is_set():
                reserved = args.per_run_cap_usd * (len(in_flight) + 1)
                if spent + reserved > args.total_cap_usd:
                    break
                iid, arm = todo.pop(0)
                print(json.dumps({"start": f"{iid}/{arm[0]}", "spent_usd": str(spent)}), flush=True)
                in_flight[pool.submit(job, iid, arm)] = (iid, arm)
            if not in_flight:
                skipped = [f"{i}/{a[0]}" for i, a in todo]
                break
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                in_flight.pop(fut)
                spent += fut.result()
    write_results()
    if halted.is_set():
        skipped = [f"{i}/{a[0]}" for i, a in todo]
    print(json.dumps({"total_spent_usd": str(spent), "not_run_budget": [] if halted.is_set() else skipped,
                      "halted_on_agent_error": halted.is_set(),
                      "not_run_halted": skipped if halted.is_set() else []}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
