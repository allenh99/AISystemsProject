"""Calibrate -> derive config -> compare policies, as one resumable pipeline.

This is the orchestration used for the overnight run and Tests A/B, made
portable: paths are relative to the repo root, and every step is a call to an
existing module (calibration, derive_adaptive_config, compare).

Dry-run by default: prints the commands it would run and the budget plan.
With --execute it runs them, writing a log beside the results. Steps whose
output already exists are skipped, so a stopped pipeline can be resumed with
the same command (new output names start fresh).

Example (Test A, 16k, Crusoe vs DeepInfra flex on the hidden-test task):

  python3 -m routing_experiment.pipeline \\
    --task routing_experiment/task_cases/exercism_hidden/task.json \\
    --provider-a crusoe/fp8 --provider-b deepinfra/fp8/flex \\
    --feasibility results/feasibility-06 \\
    --calibration-dir results/calibration-20 --calibration-cap 0.15 --attempt-reserve 0.06 \\
    --config-out routing_experiment/task_cases/exercism_hidden/adaptive.crusoe-deepinfra-16k-b.json \\
    --comparison-dir results/comparison-20 --policies fixed-a,fixed-b,compaction-aware \\
    --repeats 2 --concurrency 3 --comparison-cap 0.35 --initial-reserve 0.06 --reserve-multiplier 1.2 \\
    --max-requests 150 --wall-time-seconds 3600 --total-cap 0.50 --env-file .env
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Sequence

from .calibration import attempt_problem

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"


def switch_after(calibration_dir: Path, rule: str) -> int:
    """Agent requests before the timing control switches, from calibration runs.

    "half": half the median number of completed agent requests before the first
    compaction (the overnight run). "late": one fewer than the earliest first
    compaction (the Exercism rerun). Both at least 1.
    """
    top = json.loads((calibration_dir / "summary.json").read_text(encoding="utf-8"))
    counts = []
    for attempt in top["attempts"]:
        calls = json.loads((calibration_dir / attempt["summary_path"]).read_text(encoding="utf-8"))["calls"]
        n = 0
        for call in calls:
            if call["kind"] == "compaction":
                break
            n += call["kind"] == "agent" and call.get("status", "completed") == "completed"
        counts.append(n)
    if not counts:
        raise ValueError("calibration has no attempts")
    value = int(statistics.median(counts)) // 2 if rule == "half" else min(counts) - 1
    return max(1, value)


def valid_providers(calibration_dir: Path) -> set[str]:
    top = json.loads((calibration_dir / "summary.json").read_text(encoding="utf-8"))
    return {a["provider_tag"] for a in top["attempts"] if not attempt_problem(a)}


def plan(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    """The steps as (name, command) pairs; commands are module invocations."""
    py, feas = sys.executable, Path(args.feasibility)
    feasibility = ["--feasibility-manifest", str(feas / "manifest.json"),
                   "--feasibility-report", str(feas / "summary-reconciled.json")]
    common = ["--task", args.task, "--model", args.model, "--provider-a", args.provider_a,
              "--provider-b", args.provider_b, *feasibility, "--max-requests", str(args.max_requests),
              "--wall-time-seconds", str(args.wall_time_seconds)]
    env = ["--env-file", args.env_file] if args.env_file else []
    steps: list[tuple[str, list[str]]] = []
    policies = args.policies.split(",")
    multi_config = getattr(args, "multi_config", None)
    multi_config_out = getattr(args, "multi_config_out", None)
    if "switch-at-request" in policies and not args.switch_after and not args.calibration_dir:
        raise ValueError("switch-at-request needs --switch-after, or --calibration-dir to derive it from")
    need_old = "compaction-aware" in policies and not args.config
    need_multi = "compaction-aware-multi" in policies and not multi_config
    if need_old and (not args.calibration_dir or not args.config_out):
        raise ValueError("compaction-aware needs --config, or --calibration-dir and --config-out")
    if need_multi and (not args.calibration_dir or not multi_config_out):
        raise ValueError("compaction-aware-multi needs --multi-config, or --calibration-dir and --multi-config-out")
    if need_old or need_multi:
        steps.append(("calibrate", [py, "-m", "routing_experiment.calibration", *common,
                                    "--context-window", str(args.context_window),
                                    "--reserve-tokens", str(getattr(args, "reserve_tokens", 10000)),
                                    "--repeats", str(args.calibration_repeats), "--max-pilot-usd", str(args.calibration_cap),
                                    *(["--attempt-reserve-usd", str(args.attempt_reserve)] if args.attempt_reserve else []),
                                    "--billing-wait-seconds", "5", "--final-billing-wait-seconds", "300", *env,
                                    "--output-dir", args.calibration_dir, "--execute"]))
    if need_old:
        steps.append(("derive", [py, "-m", "routing_experiment.derive_adaptive_config", "--calibration",
                                  args.calibration_dir, *args.extra_calibration,
                                  "--feasibility-manifest", str(feas / "manifest.json"),
                                  "--from-provider", args.provider_a, "--to-provider", args.provider_b,
                                  "--tokens-per-byte", str(args.tokens_per_byte), "--margin-usd", str(args.margin_usd),
                                  "--output", args.config_out]))
    if need_multi:
        max_switches = (["--max-switches", str(getattr(args, "max_switches", None))]
                        if getattr(args, "max_switches", None) is not None else [])
        steps.append(("derive-multi", [py, "-m", "routing_experiment.derive_multi_boundary_config",
                                        "--calibration", args.calibration_dir, *args.extra_calibration,
                                        "--feasibility-manifest", str(feas / "manifest.json"),
                                        "--providers", args.provider_a, args.provider_b,
                                        "--tokens-per-byte", str(args.tokens_per_byte),
                                        "--margin-usd", str(args.margin_usd), *max_switches,
                                        "--min-attempts", str(getattr(args, "min_attempts", 2)),
                                        "--output", multi_config_out]))
    config = args.config or args.config_out
    compare = [py, "-m", "routing_experiment.compare", *common, "--context-window", str(args.context_window),
               "--reserve-tokens", str(getattr(args, "reserve_tokens", 10000)),
               "--policies", args.policies, "--repeats", str(args.repeats), "--concurrency", str(args.concurrency),
               "--max-usd", str(args.comparison_cap), "--initial-reserve-usd", str(args.initial_reserve),
               "--reserve-multiplier", str(args.reserve_multiplier), *env, "--output-dir", args.comparison_dir, "--execute"]
    if config and "compaction-aware" in policies:
        compare[compare.index("--policies"):compare.index("--policies")] = ["--adaptive-config", config]
    resolved_multi = multi_config or multi_config_out
    if resolved_multi and "compaction-aware-multi" in policies:
        compare[compare.index("--policies"):compare.index("--policies")] = ["--multi-config", resolved_multi]
    steps.append(("compare", compare))
    return steps


def run_pipeline(args: argparse.Namespace, run: Callable[[list[str]], int] | None = None,
                 log: Callable[[str], None] = print) -> int:
    selected = args.policies.split(",")
    needs_calibration = (("compaction-aware" in selected and not args.config) or
                         ("compaction-aware-multi" in selected and not getattr(args, "multi_config", None)))
    caps = args.comparison_cap + (args.calibration_cap if needs_calibration else 0)
    if args.total_cap is not None and caps > args.total_cap:
        raise ValueError(f"step caps add up to ${caps}, above --total-cap ${args.total_cap}")
    steps = plan(args)
    log(f"pipeline: {len(steps)} steps; step caps ${caps}" + (f" of ${args.total_cap}" if args.total_cap else ""))
    for name, cmd in steps:
        if not args.execute:
            log(f"[dry run] {name}: " + " ".join(cmd[1:]))
            continue
        output = {"calibrate": args.calibration_dir, "derive": args.config_out,
                  "derive-multi": getattr(args, "multi_config_out", None),
                  "compare": args.comparison_dir}[name]
        if output and (ROOT / output).exists():
            log(f"skip {name}: {output} exists")
        else:
            if name == "compare" and "switch-at-request" in args.policies.split(","):
                n = args.switch_after or switch_after(ROOT / args.calibration_dir, args.switch_rule)
                cmd = cmd[:-1] + ["--switch-after", str(n), "--execute"]
                log(f"timing control switches after {n} agent requests ({args.switch_rule} rule)")
            log("$ " + " ".join(cmd))
            code = (run or _run)(cmd)
            log(f"exit {code}")
            if name in ("derive", "derive-multi") and code != 0:
                log("stopped: config derivation failed")
                return 1
        if name == "calibrate":
            valid = valid_providers(ROOT / args.calibration_dir)
            if valid != {args.provider_a, args.provider_b}:
                log(f"stopped: calibration has valid runs only on {sorted(valid) or 'neither provider'}")
                return 1
    return 0


def _run(cmd: list[str]) -> int:
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider-a", required=True)
    parser.add_argument("--provider-b", required=True)
    parser.add_argument("--feasibility", required=True, help="Feasibility folder with manifest.json and summary-reconciled.json")
    parser.add_argument("--policies", default="fixed-a,fixed-b,compaction-aware,switch-at-request,sticky")
    parser.add_argument("--config", help="Existing compaction-aware config (skips calibration and derivation)")
    parser.add_argument("--multi-config", help="Existing multi-boundary config")
    parser.add_argument("--calibration-dir")
    parser.add_argument("--extra-calibration", nargs="*", default=[], help="More result folders to derive the config from")
    parser.add_argument("--config-out")
    parser.add_argument("--multi-config-out")
    parser.add_argument("--calibration-repeats", type=int, default=2)
    parser.add_argument("--calibration-cap", type=Decimal, default=Decimal("0.15"))
    parser.add_argument("--attempt-reserve", type=Decimal)
    parser.add_argument("--tokens-per-byte", type=Decimal, default=Decimal("0.269"))
    parser.add_argument("--margin-usd", type=Decimal, default=Decimal("0.00008"))
    parser.add_argument("--max-switches", type=int)
    parser.add_argument("--min-attempts", type=int, default=2)
    parser.add_argument("--comparison-dir", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--comparison-cap", type=Decimal, required=True)
    parser.add_argument("--initial-reserve", type=Decimal, required=True)
    parser.add_argument("--reserve-multiplier", type=Decimal, default=Decimal(2))
    parser.add_argument("--switch-after", type=int, help="Fixed switch point for the timing control")
    parser.add_argument("--switch-rule", choices=("half", "late"), default="late")
    parser.add_argument("--max-requests", type=int, default=150)
    parser.add_argument("--wall-time-seconds", type=float, default=3600)
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--reserve-tokens", type=int, default=10000,
                        help="Pi reserve; compaction starts at context-window minus reserve-tokens")
    parser.add_argument("--total-cap", type=Decimal, help="Refuse to start if the step caps add up to more")
    parser.add_argument("--env-file")
    parser.add_argument("--execute", action="store_true", help="Run the steps (billable)")
    args = parser.parse_args(argv)
    try:
        code = run_pipeline(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
