"""Write tidy CSV files from Phase 1 and compaction-matrix run outputs.

Phase 1 folder (has summary.json; summary-reconciled.json wins if present):
    phase1_arms.csv       one row per arm per repeat
    phase1_penalties.csv  one row per repeat, pre and post switch penalties side by side

Compaction matrix (a folder with report.json, or the report file itself):
    matrix_reads.csv      one row per case x strategy x cycle x reader
    matrix_errors.csv     one row per case x strategy that failed

Column names avoid R reserved words (hence repeat_index, not repeat).
Conventions, chosen so read.csv() in R and pandas.read_csv() need no options:
unknown values are empty cells (NA), booleans are TRUE/FALSE, and costs keep
their exact decimal text. Exports are derived files and are rewritten each time.
Only the tracked summaries are read, so a teammate without the raw logs can
export too. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ARM_COLUMNS = [
    "repeat_index", "repeat_id", "arm", "stage", "route", "run_position", "requested_provider",
    "actual_provider", "actual_model", "status", "prompt_tokens", "cached_tokens",
    "cache_write_tokens", "uncached_tokens", "completion_tokens", "cached_fraction", "cost_usd",
    "billing_status", "upstream_to_first_delta_s", "response_time_s", "repeat_has_problems",
]
PENALTY_COLUMNS = [
    "repeat_index", "repeat_id", "pre_first_arm", "post_first_arm",
    "pre_penalty_cost_usd", "post_penalty_cost_usd", "post_minus_pre_cost_usd",
    "pre_penalty_uncached_tokens", "post_penalty_uncached_tokens",
    "pre_penalty_cached_tokens", "post_penalty_cached_tokens",
    "pre_stay_cached_tokens", "post_stay_cached_tokens", "post_stay_cached_fraction",
    "compaction_tokens_before", "compaction_estimated_tokens_after", "compaction_requests",
    "compaction_cost_usd", "warm_requests", "warm_cost_usd", "prime_requests", "prime_cost_usd",
    "problems",
]
READ_COLUMNS = [
    "case_id", "family", "difficulty", "strategy", "compactor_model", "summary_model", "cycle",
    "n_turns", "n_probes", "tokens_before", "estimated_tokens_after", "summary_chars",
    "agent_cost_usd", "compaction_cost_usd", "reader_model", "score", "failed_batches",
    "probes_scored", "reader_cost_usd",
]
ERROR_COLUMNS = ["case_id", "strategy", "error"]


def cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return str(value)


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: cell(row.get(c)) for c in columns})
            count += 1
    return count


# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------

def phase1_arm_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for rep in summary.get("repeats", []):
        steps = [s for s in rep.get("order", []) if s != "compact"]
        for arm, data in rep.get("arms", {}).items():
            stage, _, route = arm.partition("_")  # pre_stay_A -> pre, stay_A
            prompt, cached = data.get("prompt_tokens"), data.get("cached_tokens")
            rows.append({
                **{k: data.get(k) for k in ARM_COLUMNS if k in data},
                "repeat_index": rep["repeat"], "repeat_id": rep["repeat_id"], "arm": arm,
                "stage": stage, "route": route.split("_")[0],
                "run_position": steps.index(arm) + 1 if arm in steps else None,
                "uncached_tokens": data.get("uncached_tokens"),
                "cached_fraction": cached / prompt if cached is not None and prompt else None,
                "repeat_has_problems": bool(rep.get("problems")),
            })
    return sorted(rows, key=lambda r: (r["repeat_index"], ARM_ORDER.index(r["arm"]) if r["arm"] in ARM_ORDER else 99))


ARM_ORDER = ["pre_stay_A", "pre_switch_B", "post_stay_A", "post_switch_B"]


def phase1_penalty_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for rep in summary.get("repeats", []):
        order = rep.get("order", [])
        pen = rep.get("switch_penalty", {})
        pre, post = pen.get("pre", {}), pen.get("post", {})
        comp, warm, prime, h1 = (rep.get(k, {}) for k in ("compaction", "warm", "prime", "h1"))
        rows.append({
            "repeat_index": rep["repeat"], "repeat_id": rep["repeat_id"],
            "pre_first_arm": next((s for s in order if s.startswith("pre_")), None),
            "post_first_arm": next((s for s in order if s.startswith("post_")), None),
            "pre_penalty_cost_usd": pre.get("cost_usd"), "post_penalty_cost_usd": post.get("cost_usd"),
            "post_minus_pre_cost_usd": pen.get("post_minus_pre_cost_usd"),
            "pre_penalty_uncached_tokens": pre.get("uncached_tokens"),
            "post_penalty_uncached_tokens": post.get("uncached_tokens"),
            "pre_penalty_cached_tokens": pre.get("cached_tokens"),
            "post_penalty_cached_tokens": post.get("cached_tokens"),
            "pre_stay_cached_tokens": h1.get("pre_stay_cached_tokens"),
            "post_stay_cached_tokens": h1.get("post_stay_cached_tokens"),
            "post_stay_cached_fraction": h1.get("post_stay_cached_fraction"),
            "compaction_tokens_before": comp.get("tokens_before"),
            "compaction_estimated_tokens_after": comp.get("estimated_tokens_after"),
            "compaction_requests": comp.get("requests"), "compaction_cost_usd": comp.get("cost_usd"),
            "warm_requests": warm.get("requests"), "warm_cost_usd": warm.get("cost_usd"),
            "prime_requests": prime.get("requests"), "prime_cost_usd": prime.get("cost_usd"),
            "problems": "; ".join(rep.get("problems", [])) or None,
        })
    return sorted(rows, key=lambda r: r["repeat_index"])


def export_phase1(folder: Path) -> dict[str, int]:
    source = folder / "summary-reconciled.json"
    if not source.is_file():
        source = folder / "summary.json"
    summary = json.loads(source.read_text(encoding="utf-8"))
    return {"source": source.name,  # type: ignore[dict-item]
            "phase1_arms.csv": write_csv(folder / "phase1_arms.csv", ARM_COLUMNS, phase1_arm_rows(summary)),
            "phase1_penalties.csv": write_csv(folder / "phase1_penalties.csv", PENALTY_COLUMNS,
                                              phase1_penalty_rows(summary))}


# ---------------------------------------------------------------------------
# Compaction matrix
# ---------------------------------------------------------------------------

def matrix_rows(report: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reads, errors = [], []
    for result in report.get("results", []):
        if "error" in result:
            errors.append({k: result.get(k) for k in ERROR_COLUMNS})
            continue
        base = {k: result.get(k) for k in ("case_id", "family", "difficulty", "strategy",
                                           "compactor_model", "summary_model")}
        for cycle in result.get("cycles", []):
            per_cycle = {k: cycle.get(k) for k in ("cycle", "n_turns", "n_probes", "tokens_before",
                                                   "estimated_tokens_after", "summary_chars",
                                                   "agent_cost_usd", "compaction_cost_usd")}
            for read in cycle.get("reads", []):
                reads.append({**base, **per_cycle, "reader_model": read.get("reader_model"),
                              "score": read.get("score"), "failed_batches": read.get("failed_batches"),
                              "probes_scored": len(read.get("probe_results") or []),
                              "reader_cost_usd": read.get("reader_cost_usd")})
    return reads, errors


def export_matrix(target: Path) -> dict[str, int]:
    report_path = target / "report.json" if target.is_dir() else target
    folder = report_path.parent
    reads, errors = matrix_rows(json.loads(report_path.read_text(encoding="utf-8")))
    return {"source": report_path.name,  # type: ignore[dict-item]
            "matrix_reads.csv": write_csv(folder / "matrix_reads.csv", READ_COLUMNS, reads),
            "matrix_errors.csv": write_csv(folder / "matrix_errors.csv", ERROR_COLUMNS, errors)}


def export(target: Path) -> dict[str, int]:
    if target.is_file() or (target / "report.json").is_file():
        return export_matrix(target)
    if (target / "summary.json").is_file() and (target / "repeats.jsonl").exists():
        return export_phase1(target)
    if (target / "summary.json").is_file():
        summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
        if "repeats" in summary:  # Phase 1 summary copied without its raw files
            return export_phase1(target)
    raise ValueError(f"{target}: not a Phase 1 run folder or a compaction-matrix report")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", type=Path, nargs="+", help="Phase 1 run folders or matrix report folders/files")
    args = parser.parse_args(argv)
    for target in args.targets:
        try:
            written = export(target)
        except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        source = written.pop("source")
        print(f"{target} (from {source}): " + ", ".join(f"{name} {n} rows" for name, n in written.items()))


if __name__ == "__main__":
    main()
