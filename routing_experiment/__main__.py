"""CLI for the OpenRouter request-replay skeleton."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .core import Candidate, ExperimentRunner, RequestStep, Scenario
from .openrouter import OpenRouterTransport


def load_scenarios(path: Path) -> tuple[Scenario, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("scenario file must contain a JSON array")
    scenarios = []
    for item in raw:
        steps = tuple(
            RequestStep(
                phase=step["phase"],
                messages=tuple(step["messages"]),
                kind=step.get("kind", "agent"),
                options=step.get("options", {}),
            )
            for step in item["steps"]
        )
        scenarios.append(Scenario(item["scenario_id"], steps))
    return tuple(scenarios)


def _run_dict(run: Any) -> dict[str, Any]:
    """Export metadata only: never write prompts or model answers."""

    return {
        "run_id": run.run_id,
        "pair_id": run.pair_id,
        "scenario_id": run.scenario_id,
        "candidate": asdict(run.candidate),
        "repeat": run.repeat,
        "task_success": run.task_success,
        "cost_usd": run.cost_usd,
        "response_time_s": run.response_time_s,
        "steps": [_step_dict(step) for step in run.steps],
    }


def _step_dict(step: Any) -> dict[str, Any]:
    return {
        "phase": step.phase,
        "kind": step.kind,
        **{
            key: value
            for key, value in asdict(step.generation).items()
            if key != "response_text"
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", required=True, type=Path)
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--provider-a")
    parser.add_argument("--model-b", required=True)
    parser.add_argument("--provider-b")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="send billable OpenRouter requests; otherwise validate inputs only",
    )
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios)
    left = Candidate("A", args.model_a, args.provider_a)
    right = Candidate("B", args.model_b, args.provider_b)
    if left.model_id == right.model_id and left.provider_slug == right.provider_slug:
        parser.error("A and B must differ by model or provider")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    planned = 2 * args.repeats * sum(len(s.steps) for s in scenarios)
    print(f"Validated {len(scenarios)} scenario(s); {planned} model requests planned.")
    if not args.execute:
        print("No API requests sent. Add --execute to run the comparison.")
        return

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY before --execute")
    journal = args.output.with_suffix(".jsonl")
    if args.output.exists() or journal.exists():
        parser.error("output or journal already exists; choose a new --output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Persist each completed, potentially billable generation before the next.
    with journal.open("x", encoding="utf-8") as stream:
        def on_step(run_id: str, scenario: Scenario, candidate: Candidate, repeat: int, step: Any) -> None:
            row = {
                "run_id": run_id,
                "pair_id": run_id.split(":", 1)[0],
                "scenario_id": scenario.scenario_id,
                "candidate": asdict(candidate),
                "repeat": repeat,
                **_step_dict(step),
            }
            stream.write(json.dumps(row, default=str) + "\n")
            stream.flush()

        comparison = ExperimentRunner(OpenRouterTransport(key), on_step=on_step).compare_two_models(
            left, right, scenarios, args.repeats
        )
    report = {
        "left_baseline": asdict(comparison.left),
        "right_baseline": asdict(comparison.right),
        "cost_difference_usd": comparison.cost_difference_usd,
        "cost_change_percent": comparison.cost_change_percent,
        "response_time_difference_s": comparison.response_time_difference_s,
        "runs": [_run_dict(run) for run in comparison.runs],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, default=str) + "\n")
    print(f"Wrote metadata-only report to {args.output}")
    print(f"A mean billed cost: {comparison.left.mean_cost_usd}")
    print(f"B mean billed cost: {comparison.right.mean_cost_usd}")
    print(f"B minus A: {comparison.cost_difference_usd} USD")


if __name__ == "__main__":
    main()
