"""Compare routing policies on one coding task through the Pi task harness.

Dry-run by default. With --execute, each attempt runs the task in a fresh
workspace behind a fresh gateway, under one policy:

  fixed-a            pin A for every request
  fixed-b            pin B for every request
  compaction-aware   start on A; decide once at the first post-compaction
                     request, from a frozen --adaptive-config
  compaction-aware-multi
                     reconsider A or B at every post-compaction boundary,
                     from a frozen --multi-config
  switch-at-request  start on A; switch to B after --switch-after agent
                     requests, ignoring compaction (timing control)
  sticky             OpenRouter's sticky routing restricted to A and B

Policy order rotates each repeat. --concurrency N runs up to N attempts at
once, each with its own task marker; the budget then reserves money for every
attempt in flight. The budget cap uses resolved charges when
available and a token-based estimate (uncached input + cache reads + output at
list prices) while charges are pending, so it holds even when billing lags.
Pending charges are reconciled once at the end, without replaying requests.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from .calibration import attempt_metrics, load_key, validate_feasibility
from .openrouter import OpenRouterClient
from .phase1 import read_journal, reconcile_pending
from .policy import (FixedPolicy, NativeStickyPolicy, RoutingPolicy, SwitchAtRequestPolicy,
                     load_compaction_aware_policy, load_multi_boundary_policy)
from .task_harness import (TaskRunConfig, TaskRunner, TaskSpec, sha256_file, summarize_attempt,
                           verify_task_starts_failing)
from .telemetry import utc_now

POLICIES = ("fixed-a", "fixed-b", "compaction-aware", "compaction-aware-multi",
            "switch-at-request", "sticky")
DEFAULT_POLICIES = ("fixed-a", "fixed-b", "compaction-aware", "switch-at-request", "sticky")


def build_policy(name: str, a: str, b: str, *, adaptive_config: Path | None, model: str,
                 switch_after: int | None, multi_config: Path | None = None) -> tuple[RoutingPolicy, str | None]:
    """A fresh policy instance (some keep per-run state) and its initial provider."""
    if name == "fixed-a":
        return FixedPolicy(a), a
    if name == "fixed-b":
        return FixedPolicy(b), b
    if name == "compaction-aware":
        if adaptive_config is None:
            raise ValueError("compaction-aware needs --adaptive-config")
        policy = load_compaction_aware_policy(adaptive_config, model)
        if (policy.from_provider, policy.to_provider) != (a, b):
            raise ValueError("adaptive config must switch from provider A to provider B")
        return policy, a
    if name == "compaction-aware-multi":
        if multi_config is None:
            raise ValueError("compaction-aware-multi needs --multi-config")
        policy = load_multi_boundary_policy(multi_config, model)
        if policy.providers != (a, b) or policy.initial_provider != a:
            raise ValueError("multi config providers must be provider A then provider B")
        return policy, a
    if name == "switch-at-request":
        if switch_after is None:
            raise ValueError("switch-at-request needs --switch-after")
        return SwitchAtRequestPolicy(a, b, switch_after), a
    if name == "sticky":
        return NativeStickyPolicy((a, b)), None
    raise ValueError(f"unknown policy {name!r}")


def estimate_call_cost(call: Mapping[str, Any], prices: Mapping[str, Mapping[str, Any]]) -> Decimal:
    """List-price estimate for one call; the dearer endpoint if the route is unknown."""
    def cost(p: Mapping[str, Any]) -> Decimal:
        prompt, cached = call.get("prompt_tokens") or 0, call.get("cached_tokens") or 0
        return ((prompt - cached) * Decimal(str(p["prompt"]))
                + cached * Decimal(str(p.get("input_cache_read", p["prompt"])))
                + (call.get("completion_tokens") or 0) * Decimal(str(p["completion"])))
    tag = call.get("requested_provider")
    return cost(prices[tag]) if tag in prices else max(cost(p) for p in prices.values())


def attempt_spend(summary: Mapping[str, Any], prices: Mapping[str, Mapping[str, Any]]) -> Decimal:
    total = Decimal(0)
    for call in summary["calls"]:
        resolved = call.get("cost_usd")
        total += Decimal(str(resolved)) if resolved is not None else estimate_call_cost(call, prices)
    return total


LEAK_MARKERS = ("task_cases", "/hidden/", "/solution/")


def outside_access_mentions(out: Path) -> int:
    """Session-log lines that mention the task's own folders (hidden tests, reference
    solutions). Pi's bash tool is not sandboxed, so this audits instead of preventing."""
    count = 0
    for path in (out / "sessions").glob("*.jsonl"):
        with path.open(encoding="utf-8", errors="replace") as lines:
            count += sum(any(marker in line for marker in LEAK_MARKERS) for line in lines)
    return count


def routing_metrics(out: Path, summary: Mapping[str, Any]) -> dict[str, Any]:
    """Switches requested by the policy and the providers that actually served."""
    decisions = [r for r in read_journal(out / "journals" / "gateway.jsonl") if r["event"] == "routing_decision"]
    switches = [i for i, r in enumerate(decisions) if r.get("switched")]
    first = switches[0] if switches else None
    calls = summary["calls"]
    served = [c.get("actual_provider") for c in calls]
    changes = sum(1 for x, y in zip(served, served[1:]) if x and y and x != y)
    by_provider: dict[str, Decimal] = {}
    for c in calls:
        key = c.get("actual_provider") or c.get("requested_provider") or "unknown"
        by_provider[key] = by_provider.get(key, Decimal(0)) + Decimal(str(c.get("cost_usd") or 0))
    provider_order = []
    for decision in decisions:
        provider = decision.get("requested_provider")
        if provider and (not provider_order or provider != provider_order[-1]):
            provider_order.append(provider)
    multi_decisions = [r for r in decisions if r.get("policy") == "compaction_aware_multi"
                       and r.get("first_post_compaction") and r.get("kind") == "agent"]
    return {
        "requested_switches": len(switches),
        "first_switch_request_index": first,
        "first_switch_at_compaction_boundary": bool(first is not None and decisions[first].get("first_post_compaction")),
        "first_switch_reason": decisions[first]["reason"] if first is not None else None,
        "served_provider_changes": changes,
        "cost_by_served_provider": {k: str(v) for k, v in by_provider.items()},
        "compaction_cost_usd": str(sum(Decimal(str(c.get("cost_usd") or 0)) for c in calls if c["kind"] == "compaction")),
        "boundaries_evaluated": len(multi_decisions),
        "providers_in_order": provider_order,
        "multi_boundary_decisions": [{"reason": r["reason"], "estimates": r.get("estimates")}
                                     for r in multi_decisions],
        "adaptive_decision": next(({"reason": r["reason"], "estimates": r.get("estimates")}
                                   for r in decisions if r.get("policy") == "compaction_aware"
                                   and r.get("first_post_compaction")), None),
    }


def tests_unchanged(task: TaskSpec, work: Path) -> bool:
    for path in task.seed.rglob("*.py"):
        name = path.name
        if name.startswith("test_") or name.endswith("_test.py"):
            copy = work / path.relative_to(task.seed)
            if not copy.is_file() or copy.read_bytes() != path.read_bytes():
                return False
    return True


def aggregate(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in dict.fromkeys(a["policy"] for a in attempts):
        rows = [a for a in attempts if a["policy"] == name]
        costs = [float(a["total_cost_usd"]) for a in rows if a["total_cost_usd"] is not None]
        walls = [a["wall_time_s"] for a in rows]
        out[name] = {
            "attempts": len(rows),
            "task_success_rate": sum(bool(a["task_success"]) for a in rows) / len(rows),
            "tests_unchanged_rate": sum(bool(a["tests_unchanged"]) for a in rows) / len(rows),
            "resolved_cost_attempts": len(costs),
            "median_cost_usd": statistics.median(costs) if costs else None,
            "mean_cost_usd": statistics.mean(costs) if costs else None,
            "median_wall_time_s": statistics.median(walls),
            "median_compactions": statistics.median(a["compaction_count"] for a in rows),
            "median_requests": statistics.median(a["request_count"] for a in rows),
            "attempts_with_switch": sum(a["requested_switches"] > 0 for a in rows),
            "switches_at_compaction_boundary": sum(a["first_switch_at_compaction_boundary"] for a in rows),
        }
        if name == "compaction-aware-multi":
            out[name].update(
                median_requested_switches=statistics.median(a["requested_switches"] for a in rows),
                median_boundaries_evaluated=statistics.median(a["boundaries_evaluated"] for a in rows),
                provider_orders=[a["providers_in_order"] for a in rows])
        scored = [a for a in rows if a.get("score_pass_fraction") is not None]
        if scored:
            out[name].update(
                scored_attempts=len(scored),
                median_score_pass_fraction=statistics.median(a["score_pass_fraction"] for a in scored),
                mean_score_pass_fraction=statistics.mean(a["score_pass_fraction"] for a in scored),
                median_files_fully_passing=statistics.median(a["score_files_fully_passing"] for a in scored))
    base = out.get("fixed-a", {}).get("median_cost_usd")
    for row in out.values():
        row["median_cost_vs_fixed_a"] = (row["median_cost_usd"] / base - 1
                                         if base and row["median_cost_usd"] is not None else None)
    return out


def run_comparison(*, policies: Sequence[str], repeats: int, make_policy: Callable[[str], tuple[RoutingPolicy, str | None]],
                   run_attempt: Callable[[RoutingPolicy, str | None, Path, str], dict[str, Any]],
                   task: TaskSpec, prices: Mapping[str, Mapping[str, Any]], output: Path,
                   max_usd: Decimal, initial_reserve_usd: Decimal, concurrency: int = 1,
                   reserve_multiplier: Decimal = Decimal(2),
                   log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run every (repeat, policy) attempt, up to `concurrency` at a time.

    Attempts launch in rotated order. Each launch reserves max(initial reserve,
    2x the dearest attempt so far); nothing launches unless resolved spend plus
    every in-flight reserve plus the new one fits under max_usd. Sequentially
    (concurrency 1) the repeat's attempts share one task marker, as before; in
    parallel each attempt gets its own marker, so simultaneous runs never share
    a prompt prefix beyond the system prompt. An attempt that raises is recorded
    and charged its reserve, since what it spent is unknown.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    jobs = [(repeat, name) for repeat in range(repeats)
            for name in list(policies[repeat % len(policies):]) + list(policies[:repeat % len(policies)])]
    repeat_markers: dict[int, str] = {}
    attempts: list[tuple[int, dict[str, Any]]] = []
    spent, worst = Decimal(0), Decimal(0)
    stop_reason = None
    in_flight: dict[Future, tuple[int, str, int, str | None, Path, Decimal]] = {}

    def record(index: int, row: dict[str, Any]) -> None:
        attempts.append((index, row))
        attempts.sort(key=lambda item: item[0])
        write_summary(output, [r for _, r in attempts], stop_reason, spent)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        next_job = 0
        while in_flight or (next_job < len(jobs) and not stop_reason):
            while next_job < len(jobs) and not stop_reason and len(in_flight) < concurrency:
                reserve = max(initial_reserve_usd, reserve_multiplier * worst)
                if spent + sum(job[5] for job in in_flight.values()) + reserve > max_usd:
                    if not in_flight:
                        stop_reason = "budget_reserve_exceeded"
                    break  # otherwise wait for an attempt to finish and free its reserve
                repeat, name = jobs[next_job]
                marker = (repeat_markers.setdefault(repeat, uuid4().hex[:12]) if concurrency == 1
                          else uuid4().hex[:12])
                policy, initial = make_policy(name)
                location = output / "attempts" / f"r{repeat:02d}-{name}"
                future = pool.submit(run_attempt, policy, initial, location, marker)
                in_flight[future] = (next_job, name, repeat, initial, location, reserve)
                next_job += 1
            if not in_flight:
                break
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                index, name, repeat, initial, location, reserve = in_flight.pop(future)
                try:
                    summary = future.result()
                except Exception as exc:  # record and continue; never replay the attempt
                    spent += reserve
                    record(index, {"policy": name, "repeat": repeat, "spend_used_for_budget_usd": str(reserve),
                                   "error": type(exc).__name__})
                    log(f"{location.name}: error {type(exc).__name__}")
                    continue
                cost = attempt_spend(summary, prices)
                spent += cost
                worst = max(worst, cost)
                row = {"policy": name, "repeat": repeat, **attempt_metrics(summary, initial or "sticky"),
                       **routing_metrics(location, summary), "tests_unchanged": tests_unchanged(task, location / "work"),
                       "outside_access_mentions": outside_access_mentions(location),
                       "spend_used_for_budget_usd": str(cost), "summary_path": str(location.relative_to(output) / "summary.json")}
                record(index, row)
                log(f"{location.name}: success={row['task_success']} switches={row['requested_switches']} "
                    f"compactions={row['compaction_count']} requests={row['request_count']} "
                    f"cost={row['total_cost_usd'] or f'~{cost:.6f} (pending)'} spent~{spent:.4f}")
    rows = [r for _, r in attempts]
    write_summary(output, rows, stop_reason, spent)
    return {"attempts": rows, "stop_reason": stop_reason, "spent_usd": spent}


def write_summary(output: Path, attempts: list[dict[str, Any]], stop_reason: str | None, spent: Decimal) -> None:
    good = [a for a in attempts if "error" not in a]
    (output / "summary.json").write_text(json.dumps({
        "attempts": attempts, "stop_reason": stop_reason, "spent_usd_including_estimates": str(spent),
        "pending_charges": sum(a["pending_charge_count"] for a in good),
        "by_policy": aggregate(good) if good else {},
    }, indent=2, default=str) + "\n", encoding="utf-8")


def reconcile_all(output: Path, attempts: list[dict[str, Any]], client: OpenRouterClient, task: TaskSpec,
                  prices: Mapping[str, Mapping[str, Any]], wait_s: float, log: Callable[[str], None] = print) -> None:
    """Read-only billing lookups until every charge resolves or wait_s passes."""
    deadline, round_ = time.monotonic() + wait_s, 0
    while True:
        pending = [a for a in attempts if "error" not in a and a["pending_charge_count"]]
        if not pending:
            return
        round_ += 1
        for a in pending:
            location = output / a["summary_path"]
            location = location.parent
            reconcile_pending(location, client, f"final-{round_:02d}")
            old = json.loads((location / "summary.json").read_text(encoding="utf-8"))
            new = summarize_attempt(location, task_id=old["task_id"], policy=old["policy"],
                                    wall_time_s=old["wall_time_s"], check=old["check"],
                                    pi_error_type=old["pi_error_type"],
                                    request_limit_reached=old["request_limit_reached"])
            (location / "summary-reconciled.json").write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
            a.update(attempt_metrics(new, a["provider_tag"]))
            a.update(routing_metrics(location, new))
            a["spend_used_for_budget_usd"] = str(attempt_spend(new, prices))
        still = sum(a["pending_charge_count"] for a in attempts if "error" not in a)
        log(f"billing round {round_}: {still} charges still pending")
        if not still or time.monotonic() >= deadline:
            return
        time.sleep(30)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider-a", required=True)
    parser.add_argument("--provider-b", required=True)
    parser.add_argument("--feasibility-manifest", type=Path, required=True)
    parser.add_argument("--feasibility-report", type=Path, required=True)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--adaptive-config", type=Path)
    parser.add_argument("--multi-config", type=Path)
    parser.add_argument("--switch-after", type=int, help="Agent requests on A before switch-at-request moves to B")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-usd", type=Decimal, required=True, help="Hard cap for this comparison")
    parser.add_argument("--initial-reserve-usd", type=Decimal, required=True,
                        help="Budget held back before each attempt until real attempt costs are known")
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--max-requests", type=int, default=60)
    parser.add_argument("--context-window", type=int, default=16384,
                        help="Pi context window; compaction starts at context-window minus reserve-tokens")
    parser.add_argument("--reserve-tokens", type=int, default=10000)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--wall-time-seconds", type=float, default=900)
    parser.add_argument("--final-billing-wait-seconds", type=float, default=900)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Send billable model requests")
    parser.add_argument("--reserve-multiplier", type=Decimal, default=Decimal(2),
                        help="Reserve per launch = max(initial reserve, this x the dearest attempt so far)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Attempts to run at once (1 = sequential, as in comparison-01/02)")
    parser.add_argument("--no-inline-cost", action="store_true",
                        help="Wait for the /generation lookup instead of using the cost in each response")
    args = parser.parse_args(argv)
    try:
        policies = [p.strip() for p in args.policies.split(",") if p.strip()]
        if not policies or len(set(policies)) != len(policies):
            raise ValueError("--policies must list distinct policy names")
        task = TaskSpec.load(args.task)
        config = TaskRunConfig(args.model, args.pi_bin, context_window=args.context_window,
                               max_output_tokens=args.max_output_tokens, reserve_tokens=args.reserve_tokens,
                               max_requests=args.max_requests,
                               wall_time_s=args.wall_time_seconds, billing_wait_s=5,
                               accept_inline_cost=not args.no_inline_cost)
        config.validate()
        if (args.repeats < 1 or args.max_usd <= 0 or args.initial_reserve_usd <= 0 or args.concurrency < 1
                or args.reserve_multiplier < 1):
            raise ValueError("repeats, concurrency, max-usd and initial-reserve-usd must be positive")
        manifest = json.loads(args.feasibility_manifest.read_text(encoding="utf-8"))
        report = json.loads(args.feasibility_report.read_text(encoding="utf-8"))
        endpoints = validate_feasibility(manifest, report, args.model, args.provider_a, args.provider_b)
        prices = {tag: endpoints[tag]["pricing"] for tag in (args.provider_a, args.provider_b)}

        def make_policy(name: str) -> tuple[RoutingPolicy, str | None]:
            return build_policy(name, args.provider_a, args.provider_b, adaptive_config=args.adaptive_config,
                                model=args.model, switch_after=args.switch_after,
                                multi_config=args.multi_config)

        for name in policies:
            make_policy(name)  # validate every policy before spending anything
        verify_task_starts_failing(task)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    plan = {"task": task.task_id, "policies": policies, "repeats": args.repeats, "concurrency": args.concurrency,
            "reserve_multiplier": str(args.reserve_multiplier),
            "context_window": config.context_window, "reserve_tokens": config.reserve_tokens,
            "max_output_tokens": config.max_output_tokens,
            "auto_compaction_threshold_tokens": config.context_window - config.reserve_tokens,
            "attempts": len(policies) * args.repeats, "provider_a": args.provider_a,
            "provider_b": args.provider_b, "max_usd": str(args.max_usd),
            "max_requests": config.max_requests, "wall_time_s": config.wall_time_s}
    print(json.dumps(plan, indent=2))
    if not args.execute:
        print("Dry run only. Add --execute to make billable requests.")
        return
    key = load_key(args.env_file)
    if not key:
        parser.error("set OPENROUTER_API_KEY or provide --env-file")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps({
        "created": utc_now(), **plan, "model": args.model,
        "task_spec_sha256": sha256_file(task.spec_path), "task_seed_sha256": task.seed_sha256(),
        "task_hidden_sha256": task.hidden_sha256(),
        "adaptive_config": str(args.adaptive_config) if args.adaptive_config else None,
        "adaptive_config_sha256": sha256_file(args.adaptive_config) if args.adaptive_config else None,
        "multi_config": str(args.multi_config) if args.multi_config else None,
        "multi_config_sha256": sha256_file(args.multi_config) if args.multi_config else None,
        "switch_after": args.switch_after, "concurrency": args.concurrency,
        "feasibility_manifest_sha256": sha256_file(args.feasibility_manifest),
        "feasibility_report_sha256": sha256_file(args.feasibility_report),
    }, indent=2) + "\n", encoding="utf-8")
    runner = TaskRunner(task, config, key)
    result = run_comparison(policies=policies, repeats=args.repeats, make_policy=make_policy,
                            run_attempt=runner.run, task=task, prices=prices, output=output,
                            max_usd=args.max_usd, initial_reserve_usd=args.initial_reserve_usd,
                            concurrency=args.concurrency, reserve_multiplier=args.reserve_multiplier)
    reconcile_all(output, result["attempts"], OpenRouterClient(key), task, prices, args.final_billing_wait_seconds)
    spent = sum((Decimal(a["spend_used_for_budget_usd"]) for a in result["attempts"]), Decimal(0))
    write_summary(output, result["attempts"], result["stop_reason"], spent)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps({"stop_reason": summary["stop_reason"], "spent_usd": summary["spent_usd_including_estimates"],
                      "pending_charges": summary["pending_charges"], "by_policy": summary["by_policy"]}, indent=2))


if __name__ == "__main__":
    main()
