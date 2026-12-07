"""Derive a compaction-aware routing config from finished fixed-provider calibration runs.

Read-only: uses attempt summaries and a feasibility manifest; makes no requests.

The forecast covers every agent call from the first post-compaction request to
the end of the attempt, aligned by position:

- turn count: median number of those calls across attempts;
- input_delta_tokens: median prompt size relative to the first call;
- output_tokens: median completion tokens across all attempts;
- stay_cached_fraction: mean cached share on the from-provider's attempts;
- switch_cached_fraction: 0 on the first call (B has no cache for this
  session after a switch) and the to-provider's mean afterwards;
- cache-write fractions: mean billed write share (zero if none were billed).

Cache shares use the mean, not the median, because the forecast is an expected
cost: occasional mid-run cache misses (seen on Pearl Research) are a real risk
that a median would hide. Sizes use the median so one unusual turn does not
reshape the forecast.

Compaction requests are not part of the forecast because the policy's switch
affects only agent calls. tokens_per_byte must be measured separately (pair a
request's gateway `prompt_bytes` with its billed `prompt_tokens`).

Usage:
  python3 -m routing_experiment.derive_adaptive_config \\
    --calibration results/calibration-04 --feasibility-manifest results/feasibility-05/manifest.json \\
    --from-provider deepinfra/fp8/flex --to-provider pearl-research/fp8 \\
    --tokens-per-byte 0.269 --margin-usd 0.00008 --output PATH
"""

from __future__ import annotations

import argparse
import json
import statistics
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable


def post_compaction_calls(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Agent calls from the first post-compaction request onward."""
    calls = summary["calls"]
    start = next((i for i, c in enumerate(calls)
                  if c["kind"] == "agent" and c["first_post_compaction"]), None)
    if start is None:
        return []
    return [c for c in calls[start:] if c["kind"] == "agent" and c["status"] == "completed"]


def load_attempts(directories: Iterable[Path]) -> list[tuple[str, list[dict[str, Any]]]]:
    attempts = []
    for directory in directories:
        top = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        for attempt in top["attempts"]:
            usable = attempt["task_success"] or attempt.get("score_pass_fraction") is not None
            if not usable or attempt["pending_charge_count"] or attempt.get("pi_error_type"):
                continue
            summary = json.loads((directory / attempt["summary_path"]).read_text(encoding="utf-8"))
            calls = post_compaction_calls(summary)
            if calls:
                attempts.append((attempt["provider_tag"], calls))
    return attempts


def fraction(values: list[float]) -> str:
    return str(Decimal(str(statistics.mean(values))).quantize(Decimal("0.001")))


def derive_turns(attempts: list[tuple[str, list[dict[str, Any]]]], from_provider: str,
                 to_provider: str) -> list[dict[str, Any]]:
    stay = [calls for tag, calls in attempts if tag == from_provider]
    switch = [calls for tag, calls in attempts if tag == to_provider]
    if not stay or not switch:
        raise ValueError("need successful attempts on both providers")
    count = int(statistics.median(len(calls) for _, calls in attempts))

    def share(rows: list[dict[str, Any]], key: str) -> list[float]:
        return [(r[key] or 0) / r["prompt_tokens"] for r in rows if r["prompt_tokens"]]

    # If no attempt on a provider reaches position k, use that provider's calls at
    # positions >= 1 instead of truncating: a shorter horizon biases against switching.
    later = {id(group): [c for calls in group for c in calls[1:]] for group in (stay, switch)}
    turns = []
    for k in range(count):
        at_k = [calls for _, calls in attempts if len(calls) > k]
        stay_k = [calls[k] for calls in stay if len(calls) > k] or later[id(stay)]
        switch_k = [calls[k] for calls in switch if len(calls) > k] or later[id(switch)]
        if not stay_k or not switch_k:
            raise ValueError("each provider needs at least two post-compaction calls")
        turns.append({
            "input_delta_tokens": int(statistics.median(c[k]["prompt_tokens"] - c[0]["prompt_tokens"]
                                                        for c in at_k)),
            "output_tokens": int(statistics.median(c[k]["completion_tokens"] for c in at_k)),
            "stay_cached_fraction": fraction(share(stay_k, "cached_tokens")),
            "stay_cache_write_fraction": fraction(share(stay_k, "cache_write_tokens")),
            "switch_cached_fraction": "0.000" if k == 0 else fraction(share(switch_k, "cached_tokens")),
            "switch_cache_write_fraction": fraction(share(switch_k, "cache_write_tokens")),
        })
    turns[0]["input_delta_tokens"] = 0
    return turns


def manifest_prices(path: Path, model: str, tags: tuple[str, str]) -> dict[str, dict[str, str]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("model") != model:
        raise ValueError("feasibility manifest model differs")
    endpoints = {e["tag"]: e["pricing"] for e in manifest["endpoints"]}
    prices = {}
    for tag in tags:
        p = endpoints[tag]
        # The snapshot has no cache-write rate; the uncached rate is a placeholder,
        # used only if a forecast write fraction is nonzero.
        prices[tag] = {"uncached_input": p["prompt"], "cached_read": p["input_cache_read"],
                       "cache_write": p.get("input_cache_write", p["prompt"]),
                       "output": p["completion"], "request": p.get("request", "0")}
    return prices


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--feasibility-manifest", type=Path, required=True)
    parser.add_argument("--from-provider", required=True)
    parser.add_argument("--to-provider", required=True)
    parser.add_argument("--tokens-per-byte", required=True)
    parser.add_argument("--margin-usd", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        model = json.loads((args.calibration[0] / "manifest.json").read_text(encoding="utf-8"))["model"]
        attempts = load_attempts(args.calibration)
        config = {
            "model": model, "from_provider": args.from_provider, "to_provider": args.to_provider,
            "margin_usd": args.margin_usd, "tokens_per_byte": args.tokens_per_byte,
            "turns": derive_turns(attempts, args.from_provider, args.to_provider),
            "prices": manifest_prices(args.feasibility_manifest, model,
                                      (args.from_provider, args.to_provider)),
        }
        if args.output.exists():
            raise ValueError(f"{args.output} exists; choose a new path")
    except (OSError, KeyError, ValueError, StopIteration) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}: {len(config['turns'])} turns from {len(attempts)} attempts")


if __name__ == "__main__":
    main()
