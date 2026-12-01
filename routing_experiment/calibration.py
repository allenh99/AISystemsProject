"""Small fixed-provider coding-task pilot for native Pi compaction.

Dry-run by default. --execute sends billable requests through one fresh gateway
per attempt, with identical task snapshots and settings on providers A and B.
This estimates task success, compaction occurrence, remaining calls, cache use,
cost, and wall time before an adaptive policy is calibrated.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from .openrouter import OpenRouterClient
from .phase1 import reconcile_pending
from .policy import FixedPolicy
from .task_harness import (TaskRunConfig, TaskRunner, TaskSpec, sha256_file, summarize_attempt,
                           verify_task_starts_failing)
from .telemetry import utc_now

DEFAULT_TASK = Path(__file__).with_name("task_cases") / "config_limit" / "task.json"


def validate_feasibility(manifest: Mapping[str, Any], report: Mapping[str, Any],
                         model: str, provider_a: str, provider_b: str) -> dict[str, Mapping[str, Any]]:
    if manifest.get("model") != model:
        raise ValueError("feasibility manifest model differs from requested model")
    if provider_a == provider_b:
        raise ValueError("choose distinct provider endpoint tags")
    endpoints = {e["tag"]: e for e in manifest.get("endpoints", [])}
    if not {provider_a, provider_b} <= endpoints.keys():
        raise ValueError("both exact provider tags must be in the feasibility manifest")
    for tag in (provider_a, provider_b):
        checks = report.get("endpoints", {}).get(tag, {})
        if any(checks.get(key) != "pass" for key in
               ("tool_round_trip", "provider_identity", "cache_reads", "billing")):
            raise ValueError(f"{tag} has not passed reconciled tool/cache/provider/billing checks")
    if not (report.get("ready_for_cache_study") or report.get("same_actual_model_across_endpoints")):
        raise ValueError("feasibility did not establish one actual model on both providers")
    return endpoints


def planning_estimate(config: TaskRunConfig, endpoints: Mapping[str, Mapping[str, Any]],
                      tags: Sequence[str], repeats: int) -> str:
    """Conservative uncached list-price plan, not a guaranteed spending cap."""
    total = Decimal(0)
    for _ in range(repeats):
        for tag in tags:
            prices = endpoints[tag]["pricing"]
            total += config.max_requests * (
                config.context_window * Decimal(str(prices["prompt"]))
                + config.max_output_tokens * Decimal(str(prices["completion"]))
            )
    return str(total)


def attempt_metrics(summary: Mapping[str, Any], provider_tag: str) -> dict[str, Any]:
    calls = summary["calls"]
    first_post = next((index for index, row in enumerate(calls) if row["first_post_compaction"]), None)
    later_agent_calls = (sum(row["kind"] == "agent" for row in calls[first_post:])
                         if first_post is not None else None)
    outputs = [row["completion_tokens"] for row in calls
               if row["kind"] == "agent" and row["completion_tokens"] is not None]
    score = (summary.get("check") or {}).get("score") or {}
    return {
        "provider_tag": provider_tag, "task_success": summary["task_success"],
        "score_pass_fraction": score.get("pass_fraction"), "score_tests_passed": score.get("tests_passed"),
        "score_tests_total": score.get("tests_total"), "score_files_fully_passing": score.get("files_fully_passing"),
        "score_files_total": score.get("files_total"), "score_mean_file_fraction": score.get("mean_file_fraction"),
        "compaction_count": summary["compaction_count"],
        "remaining_agent_calls_after_first_compaction": later_agent_calls,
        "median_agent_output_tokens": statistics.median(outputs) if outputs else None,
        "first_post_cached_tokens": calls[first_post]["cached_tokens"] if first_post is not None else None,
        "first_post_prompt_tokens": calls[first_post]["prompt_tokens"] if first_post is not None else None,
        "total_cost_usd": summary["total_cost_usd"], "wall_time_s": summary["wall_time_s"],
        "request_count": summary["request_count"],
        "pending_charge_count": summary["pending_charge_count"],
        "failed_request_count": summary["failed_request_count"],
        "unbilled_failed_request_count": summary.get("unbilled_failed_request_count", 0),
        "pi_error_type": summary["pi_error_type"],
        "request_limit_reached": summary["request_limit_reached"],
        "actual_models": summary["actual_models"], "actual_providers": summary["actual_providers"],
    }


def invalidating_failures(metrics: Mapping[str, Any]) -> int:
    """Failed requests other than unbilled ones with no generation (Pi retries those)."""
    return metrics["failed_request_count"] - metrics.get("unbilled_failed_request_count", 0)


def identity_ok(metrics: Mapping[str, Any], expected_name: str | None) -> bool:
    return bool(expected_name and metrics["actual_providers"] == [expected_name])


def outcome_ok(metrics: Mapping[str, Any]) -> bool:
    """A usable outcome: the check passed, or (for tasks with hidden-test scoring, where
    full marks are rare and the score is the outcome) the run was graded."""
    return bool(metrics["task_success"] or metrics.get("score_pass_fraction") is not None)


def attempt_problem(metrics: Mapping[str, Any]) -> bool:
    """True if the attempt can't be used. Provider identity comes from the billing
    lookup, so it is only judged once no charge is pending."""
    return bool(metrics["pi_error_type"] or metrics["request_limit_reached"] or invalidating_failures(metrics)
                or not metrics["compaction_count"] or not outcome_ok(metrics)
                or (not metrics["pending_charge_count"] and not metrics["provider_identity_ok"]))


def settle_billing(output: Path, attempts: list[dict[str, Any]], reconcile: Callable[[Path, str], Any],
                   wait_s: float, *, poll_s: float = 30, sleep: Callable[[float], None] = time.sleep,
                   clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print) -> None:
    """One billing reconcile for the whole calibration instead of a wait after every
    attempt: look up every pending charge now, then every poll_s until wait_s passes.
    Reconciled attempts point summary_path at summary-reconciled.json."""
    deadline, round_ = clock() + wait_s, 0
    while any(a["pending_charge_count"] for a in attempts):
        if round_:
            if clock() >= deadline:
                return
            sleep(poll_s)
        round_ += 1
        for a in [a for a in attempts if a["pending_charge_count"]]:
            location = (output / a["summary_path"]).parent
            reconcile(location, f"final-{round_:02d}")
            old = json.loads((location / "summary.json").read_text(encoding="utf-8"))
            new = summarize_attempt(location, task_id=old["task_id"], policy=old["policy"],
                                    wall_time_s=old["wall_time_s"], check=old["check"],
                                    pi_error_type=old["pi_error_type"],
                                    request_limit_reached=old["request_limit_reached"])
            (location / "summary-reconciled.json").write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
            a.update(attempt_metrics(new, a["provider_tag"]))
            a["provider_identity_ok"] = identity_ok(a, a["expected_provider_name"])
            a["summary_path"] = str(location.relative_to(output) / "summary-reconciled.json")
        log(f"billing round {round_}: {sum(a['pending_charge_count'] for a in attempts)} charges still pending")


def load_key(env_file: Path | None) -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key or env_file is None:
        return key
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=DEFAULT_TASK)
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider-a", required=True)
    parser.add_argument("--provider-b", required=True)
    parser.add_argument("--feasibility-manifest", type=Path, required=True)
    parser.add_argument("--feasibility-report", type=Path, required=True)
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--reserve-tokens", type=int, default=10000)
    parser.add_argument("--wall-time-seconds", type=float, default=180)
    parser.add_argument("--max-requests", type=int, default=18)
    parser.add_argument("--billing-wait-seconds", type=float, default=5,
                        help="Wait after each attempt before its first billing lookup")
    parser.add_argument("--final-billing-wait-seconds", type=float, default=600,
                        help="After all attempts, keep looking up pending charges for up to this long")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-pilot-usd", type=Decimal, default=Decimal("0.20"),
                        help="Stop between attempts if the resolved total reaches this amount")
    parser.add_argument("--attempt-reserve-usd", type=Decimal,
                        help="Gate each attempt on max(this, 2x the dearest attempt so far) instead of the "
                             "uncached worst-case planning estimate, which is far too high for long tasks")
    parser.add_argument("--env-file", type=Path, help="Local .env containing OPENROUTER_API_KEY")
    parser.add_argument("--output-dir", type=Path, default=Path("results/calibration-01"))
    parser.add_argument("--execute", action="store_true", help="Send billable model requests")
    args = parser.parse_args(argv)
    try:
        task = TaskSpec.load(args.task)
        config = TaskRunConfig(args.model, args.pi_bin, args.context_window,
                               args.max_output_tokens, args.reserve_tokens,
                               args.wall_time_seconds, args.max_requests,
                               args.billing_wait_seconds)
        config.validate()
        if args.repeats < 1 or not args.max_pilot_usd.is_finite() or args.max_pilot_usd <= 0:
            raise ValueError("repeats and max-pilot-usd must be positive")
        if args.attempt_reserve_usd is not None and not (0 < args.attempt_reserve_usd <= args.max_pilot_usd):
            raise ValueError("attempt-reserve-usd must be positive and at most max-pilot-usd")
        manifest = json.loads(args.feasibility_manifest.read_text(encoding="utf-8"))
        report = json.loads(args.feasibility_report.read_text(encoding="utf-8"))
        endpoints = validate_feasibility(manifest, report, args.model, args.provider_a, args.provider_b)
        verify_task_starts_failing(task)
        estimate = planning_estimate(config, endpoints, (args.provider_a, args.provider_b), args.repeats)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"task": task.task_id, "providers": [args.provider_a, args.provider_b],
                      "planned_attempts": 2 * args.repeats,
                      "compaction_strategy": "pi-default", "keep_recent_tokens": 0,
                      "auto_compaction_threshold_tokens": config.context_window - config.reserve_tokens,
                      "max_requests_per_attempt": config.max_requests,
                      "uncached_list_price_planning_estimate_usd": estimate,
                      "max_pilot_usd": str(args.max_pilot_usd),
                      "attempt_reserve_usd": str(args.attempt_reserve_usd) if args.attempt_reserve_usd else None},
                     indent=2))
    if not args.execute:
        print("Dry run only. Add --execute to make billable requests.")
        return
    key = load_key(args.env_file)
    if not key:
        parser.error("set OPENROUTER_API_KEY or provide --env-file")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps({
        "created": utc_now(), "task_id": task.task_id,
        "task_spec_sha256": sha256_file(task.spec_path), "task_seed_sha256": task.seed_sha256(),
        "task_hidden_sha256": task.hidden_sha256(),
        "model": args.model, "provider_a": args.provider_a, "provider_b": args.provider_b,
        "feasibility_manifest_sha256": sha256_file(args.feasibility_manifest),
        "feasibility_report_sha256": sha256_file(args.feasibility_report),
        "config": {"context_window": config.context_window,
                   "reserve_tokens": config.reserve_tokens,
                   "max_output_tokens": config.max_output_tokens,
                   "wall_time_s": config.wall_time_s, "max_requests": config.max_requests,
                   "repeats": args.repeats, "max_pilot_usd": str(args.max_pilot_usd)},
    }, indent=2) + "\n", encoding="utf-8")
    runner = TaskRunner(task, config, key)
    attempts: list[dict[str, Any]] = []
    spent = worst = Decimal(0)
    stop_reason = None
    for repeat in range(args.repeats):
        marker = uuid4().hex[:12]
        order = [("A", args.provider_a), ("B", args.provider_b)]
        if repeat % 2:
            order.reverse()
        for label, tag in order:
            if spent >= args.max_pilot_usd:
                stop_reason = "pilot_budget_reached"
                break
            need = (max(args.attempt_reserve_usd, 2 * worst) if args.attempt_reserve_usd is not None
                    else Decimal(planning_estimate(config, endpoints, (tag,), 1)))
            if spent + need > args.max_pilot_usd:
                stop_reason = "next_attempt_exceeds_planning_budget"
                break
            location = output / "attempts" / f"r{repeat:02d}-{label}"
            result = runner.run(FixedPolicy(tag), tag, location, marker)
            metrics = attempt_metrics(result, tag)
            expected_name = endpoints[tag].get("provider_name")
            metrics["expected_provider_name"] = expected_name
            metrics["provider_identity_ok"] = identity_ok(metrics, expected_name)
            metrics.update(repeat=repeat, arm=label,
                           summary_path=str(location.relative_to(output) / "summary.json"))
            attempts.append(metrics)
            print(f"{location.name}: success={metrics['task_success']} compactions={metrics['compaction_count']} "
                  f"requests={metrics['request_count']} cost_usd={metrics['total_cost_usd']}", flush=True)
            # Billing usually lags a few minutes; settle it once at the end. Until then
            # count a pending attempt at its conservative uncached planning estimate.
            cost = (Decimal(metrics["total_cost_usd"]) if metrics["total_cost_usd"] is not None
                    else Decimal(planning_estimate(config, endpoints, (tag,), 1)))
            spent += cost
            worst = max(worst, cost)
            if attempt_problem(metrics):
                stop_reason = "attempt_invalid_for_calibration"
            (output / "summary.json").write_text(json.dumps({
                "attempts": attempts, "stop_reason": stop_reason,
                "resolved_total_cost_usd": str(spent) if all(a["total_cost_usd"] is not None for a in attempts) else None,
            }, indent=2) + "\n", encoding="utf-8")
            if stop_reason:
                break
        if stop_reason:
            break
    settle_billing(output, attempts, lambda location, label: reconcile_pending(location, OpenRouterClient(key), label),
                   args.final_billing_wait_seconds)
    if all(a["total_cost_usd"] is not None for a in attempts):
        spent = sum((Decimal(a["total_cost_usd"]) for a in attempts), Decimal(0))
    if not stop_reason and any(a["pending_charge_count"] for a in attempts):
        stop_reason = "pending_billing"
    if not stop_reason and any(attempt_problem(a) for a in attempts):
        stop_reason = "attempt_invalid_for_calibration"
    same_model = (len({model for attempt in attempts for model in attempt["actual_models"]}) == 1
                  and bool(attempts))
    report_out = {"attempts": attempts, "stop_reason": stop_reason,
                  "same_actual_model_across_attempts": same_model,
                  "resolved_total_cost_usd": str(spent) if all(a["total_cost_usd"] is not None for a in attempts) else None}
    (output / "summary.json").write_text(json.dumps(report_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report_out.items() if k != "attempts"}, indent=2))
    if stop_reason or len(attempts) != args.repeats * 2 or not same_model or any(
        a["pi_error_type"] or a["pending_charge_count"] or invalidating_failures(a) or
        not outcome_ok(a) or not a["compaction_count"] or not a["provider_identity_ok"] for a in attempts
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
