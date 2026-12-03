"""Derive multi-boundary segment forecasts from fixed-provider calibration runs.

Each segment starts at a first-post-compaction agent call and ends after the
compaction calls preceding the next boundary, or at the end of the attempt.
Turn counts and token sizes use medians; cache fractions use means so
occasional misses remain represented in expected cost.
"""

from __future__ import annotations

import argparse
import json
import statistics
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from .derive_adaptive_config import fraction, manifest_prices


def split_segments(summary: dict[str, Any]) -> list[list[dict[str, Any]]]:
    calls = summary["calls"]
    starts = [i for i, call in enumerate(calls)
              if call.get("kind") == "agent" and call.get("first_post_compaction")]
    segments = []
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(calls)
        segment = [call for call in calls[start:end] if call.get("status") == "completed"]
        if segment and segment[0].get("kind") == "agent":
            segments.append(segment)
    return segments


def load_attempts(directories: Iterable[Path]) -> list[tuple[str, list[list[dict[str, Any]]]]]:
    attempts = []
    for directory in directories:
        top = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        for attempt in top["attempts"]:
            usable = attempt["task_success"] or attempt.get("score_pass_fraction") is not None
            if not usable or attempt["pending_charge_count"] or attempt.get("pi_error_type"):
                continue
            summary = json.loads((directory / attempt["summary_path"]).read_text(encoding="utf-8"))
            segments = split_segments(summary)
            if segments:
                attempts.append((attempt["provider_tag"], segments))
    return attempts


def _share(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [(row.get(key) or 0) / row["prompt_tokens"] for row in rows if row.get("prompt_tokens")]


def _fractions(rows_by_provider: dict[str, list[dict[str, Any]]], providers: tuple[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    cached, written = {}, {}
    for provider in providers:
        rows = rows_by_provider[provider]
        if not rows:
            raise ValueError(f"no forecast data for provider {provider}")
        cached[provider] = fraction(_share(rows, "cached_tokens"))
        written[provider] = fraction(_share(rows, "cache_write_tokens"))
    return cached, written


def derive_boundaries(attempts: list[tuple[str, list[list[dict[str, Any]]]]],
                      providers: tuple[str, str], min_attempts: int = 2) -> list[dict[str, Any]]:
    if type(min_attempts) is not int or min_attempts < 1:
        raise ValueError("min_attempts must be a positive integer")
    if len(providers) != 2 or providers[0] == providers[1]:
        raise ValueError("providers must be distinct")
    boundaries = []
    boundary_index = 0
    while True:
        selected = [(tag, segments[boundary_index]) for tag, segments in attempts
                    if tag in providers and len(segments) > boundary_index]
        counts = {tag: sum(provider == tag for provider, _ in selected) for tag in providers}
        if any(counts[tag] < min_attempts for tag in providers):
            break
        agent_groups = [(tag, segment, [call for call in segment if call["kind"] == "agent"])
                        for tag, segment in selected]
        turn_count = int(statistics.median(len(rows) for _, _, rows in agent_groups))
        if turn_count < 1:
            raise ValueError("boundary segments must contain agent calls")
        later = {tag: [call for provider, _, rows in agent_groups if provider == tag for call in rows[1:]]
                 for tag in providers}
        turns = []
        for position in range(turn_count):
            available = [(segment, rows[position]) for _, segment, rows in agent_groups if len(rows) > position]
            by_provider = {}
            for tag in providers:
                by_provider[tag] = [rows[position] for provider, _, rows in agent_groups
                                    if provider == tag and len(rows) > position] or later[tag]
            cached, written = _fractions(by_provider, providers)
            turns.append({
                "kind": "agent",
                "input_delta_tokens": int(statistics.median(
                    call["prompt_tokens"] - next(row["prompt_tokens"] for row in segment if row["kind"] == "agent")
                    for segment, call in available)),
                "output_tokens": int(statistics.median(call["completion_tokens"] for _, call in available)),
                "cached_fraction": cached,
                "cache_write_fraction": written,
            })
        turns[0]["input_delta_tokens"] = 0

        attempts_with_compaction = [(tag, segment) for tag, segment in selected
                                    if any(call["kind"] == "compaction" for call in segment)]
        if len(attempts_with_compaction) > len(selected) / 2:
            compaction_rows = [(tag, segment, [call for call in segment if call["kind"] == "compaction"])
                               for tag, segment in attempts_with_compaction]
            all_compactions = [(segment, call) for _, segment, rows in compaction_rows for call in rows]
            by_provider = {tag: [call for provider, _, rows in compaction_rows if provider == tag for call in rows]
                           for tag in providers}
            # A provider can miss this boundary's compaction in a minority attempt;
            # use its compaction observations at this or later calibrated segments.
            for tag in providers:
                if not by_provider[tag]:
                    by_provider[tag] = [call for provider, segments in attempts if provider == tag
                                        for segment in segments[boundary_index:] for call in segment
                                        if call["kind"] == "compaction"]
            cached, written = _fractions(by_provider, providers)
            turns.append({
                "kind": "compaction",
                "input_delta_tokens": int(statistics.median(
                    call["prompt_tokens"] - next(row["prompt_tokens"] for row in segment if row["kind"] == "agent")
                    for segment, call in all_compactions)),
                "output_tokens": int(statistics.median(call["completion_tokens"] for _, call in all_compactions)),
                "cached_fraction": cached,
                "cache_write_fraction": written,
            })
        boundaries.append({"turns": turns, "attempts": len(selected)})
        boundary_index += 1
    if not boundaries:
        raise ValueError("both providers need min-attempts attempts reaching the first boundary")
    return boundaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--feasibility-manifest", type=Path, required=True)
    parser.add_argument("--providers", nargs=2, required=True, metavar=("A", "B"))
    parser.add_argument("--tokens-per-byte", required=True)
    parser.add_argument("--margin-usd", required=True)
    parser.add_argument("--max-switches", type=int)
    parser.add_argument("--min-attempts", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        providers = tuple(args.providers)
        if providers[0] == providers[1]:
            raise ValueError("--providers must be distinct")
        model = json.loads((args.calibration[0] / "manifest.json").read_text(encoding="utf-8"))["model"]
        attempts = load_attempts(args.calibration)
        config = {"schema": "compaction_aware_multi/v1", "model": model,
                  "providers": list(providers), "initial_provider": providers[0],
                  "margin_usd": args.margin_usd, "tokens_per_byte": args.tokens_per_byte,
                  "max_switches": args.max_switches,
                  "prices": manifest_prices(args.feasibility_manifest, model, providers),
                  "boundaries": derive_boundaries(attempts, providers, args.min_attempts)}
        if args.output.exists():
            raise ValueError(f"{args.output} exists; choose a new path")
    except (OSError, KeyError, ValueError, TypeError, statistics.StatisticsError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}: {len(config['boundaries'])} boundaries from {len(attempts)} attempts")


if __name__ == "__main__":
    main()
