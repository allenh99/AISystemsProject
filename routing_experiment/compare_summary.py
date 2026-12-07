"""Summarize a policy comparison folder as Markdown tables (read-only, no requests).

Usage: python3 -m routing_experiment.compare_summary results/comparison-01 [more folders]

Per policy: success rate, unchanged-test rate, hidden-test quality (when the
task declares score_tests), cost (median, mean, range),
cost versus fixed A, wall time, compactions, requests, switches, and the share
of cost spent on compaction calls. Then paired differences by repeat for the
compaction-aware policy against each baseline, with an exact two-sided sign
test (the repeats share a task marker and run back to back).
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


def money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.5f}"


def sign_test(diffs: list[float]) -> str:
    n = len(diffs)
    if not n:
        return "n/a"
    neg = sum(d < 0 for d in diffs)
    k = min(neg, n - neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return f"{neg}/{n} lower, p={p:.3f}"


def quality_section(rows: list[dict[str, Any]], policies: list[str]) -> list[str]:
    """Hidden-test scores, for tasks that declare score_tests (absent otherwise)."""
    scored = [a for a in rows if a.get("score_pass_fraction") is not None]
    if not scored:
        return []
    out = ["", "Quality (hidden tests; tasks with score_tests only):", "",
           "| Policy | n | Tests passed: median | Tests passed: mean | Range | Exercises fully solved: median | "
           "Per-exercise mean |", "|---|---|---|---|---|---|---|"]
    for name in policies:
        group = [a for a in scored if a["policy"] == name]
        if not group:
            continue
        frac = [a["score_pass_fraction"] for a in group]
        files = [a["score_files_fully_passing"] for a in group]
        per = [a["score_mean_file_fraction"] for a in group if a.get("score_mean_file_fraction") is not None]
        per_cell = f"{statistics.mean(per):.1%}" if per else "n/a"
        out.append(f"| {name} | {len(group)} | {statistics.median(frac):.1%} | {statistics.mean(frac):.1%} | "
                   f"{min(frac):.1%}–{max(frac):.1%} | {statistics.median(files):g}/{group[0]['score_files_total']} | "
                   f"{per_cell} |")
    by = {(a["policy"], a["repeat"]): a for a in scored}
    for target in ("compaction-aware", "compaction-aware-multi"):
        if target not in policies:
            continue
        lines = []
        for name in policies:
            if name in ("compaction-aware", "compaction-aware-multi"):
                continue
            diffs = [a["score_pass_fraction"] - by[(name, r)]["score_pass_fraction"]
                     for (p, r), a in by.items() if p == target and (name, r) in by]
            if diffs:
                higher = sum(d > 0 for d in diffs)
                lines.append(f"| {name} | {statistics.median(diffs):+.1%} | {higher}/{len(diffs)} higher, "
                             f"{sum(d == 0 for d in diffs)} tied |")
        if lines:
            out += ["", f"Paired by repeat, {target} minus baseline, hidden tests passed (positive = better):", "",
                    "| Baseline | Median diff | Count |", "|---|---|---|", *lines]
    return out


def summarize(folder: Path) -> str:
    manifest = json.loads((folder / "manifest.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    rows = [a for a in summary["attempts"] if "error" not in a]
    errors = [a for a in summary["attempts"] if "error" in a]
    out = [f"## {manifest['task']} ({folder.name})", "",
           f"A = `{manifest['provider_a']}`, B = `{manifest['provider_b']}`; {manifest['repeats']} repeats; "
           f"switch-at-request after {manifest.get('switch_after')} agent requests; "
           f"spend ${float(summary['spent_usd_including_estimates']):.4f}; "
           f"pending charges {summary['pending_charges']}; stop reason {summary['stop_reason']}; "
           f"errored attempts {len(errors)}.", "",
           "| Policy | n | Success | Tests unchanged | Median cost | vs fixed A | Mean cost | Cost range | "
           "Median wall | Compactions | Requests | Runs that switched | Switch at compaction | Compaction share |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    policies = list(dict.fromkeys(a["policy"] for a in rows))
    base = None
    for name in policies:
        group = [a for a in rows if a["policy"] == name]
        costs = [float(a["total_cost_usd"]) for a in group if a["total_cost_usd"] is not None]
        med = statistics.median(costs) if costs else None
        if name == "fixed-a":
            base = med
    for name in policies:
        group = [a for a in rows if a["policy"] == name]
        costs = [float(a["total_cost_usd"]) for a in group if a["total_cost_usd"] is not None]
        med = statistics.median(costs) if costs else None
        comp = [float(a["compaction_cost_usd"]) / float(a["total_cost_usd"]) for a in group
                if a["total_cost_usd"] and float(a["total_cost_usd"]) > 0]
        vs = f"{med / base - 1:+.0%}" if med is not None and base else "n/a"
        comp_share = f"{statistics.median(comp):.0%}" if comp else "n/a"
        out.append(
            f"| {name} | {len(group)} | {sum(bool(a['task_success']) for a in group)}/{len(group)} | "
            f"{sum(bool(a['tests_unchanged']) for a in group)}/{len(group)} | {money(med)} | {vs} | "
            f"{money(statistics.mean(costs) if costs else None)} | "
            f"{money(min(costs)) if costs else 'n/a'}–{money(max(costs)) if costs else 'n/a'} | "
            f"{statistics.median(a['wall_time_s'] for a in group):.0f}s | "
            f"{statistics.median(a['compaction_count'] for a in group):g} | "
            f"{statistics.median(a['request_count'] for a in group):g} | "
            f"{sum(a['requested_switches'] > 0 for a in group)}/{len(group)} | "
            f"{sum(bool(a['first_switch_at_compaction_boundary']) for a in group)}/{len(group)} | "
            f"{comp_share} |")
    by = {(a["policy"], a["repeat"]): a for a in rows}
    for target in ("compaction-aware", "compaction-aware-multi"):
        if target not in policies:
            continue
        out += ["", f"Paired by repeat, {target} minus baseline (negative = {target} cheaper/faster):", "",
                "| Baseline | Cost: median diff | Cost: sign test | Wall: median diff | Wall: sign test |",
                "|---|---|---|---|---|"]
        for name in policies:
            if name in ("compaction-aware", "compaction-aware-multi"):
                continue
            cost_d, wall_d = [], []
            for (policy, repeat), a in by.items():
                other = by.get((name, repeat))
                if policy != target or not other:
                    continue
                if a["total_cost_usd"] is not None and other["total_cost_usd"] is not None:
                    cost_d.append(float(a["total_cost_usd"]) - float(other["total_cost_usd"]))
                wall_d.append(a["wall_time_s"] - other["wall_time_s"])
            if cost_d or wall_d:
                out.append(f"| {name} | {money(statistics.median(cost_d)) if cost_d else 'n/a'} | {sign_test(cost_d)} | "
                           f"{statistics.median(wall_d):+.0f}s | {sign_test(wall_d)} |")
    out += quality_section(rows, policies)
    decisions = [a.get("adaptive_decision") for a in rows if a["policy"] == "compaction-aware"]
    reasons = [d["reason"] for d in decisions if d]
    if reasons:
        out += ["", "Compaction-aware decisions: " + ", ".join(f"{r} x{reasons.count(r)}" for r in dict.fromkeys(reasons))]
        est = [d["estimates"] for d in decisions if d and d.get("estimates", {}).get("stay_cost_usd")]
        if est:
            sav = [float(e["stay_cost_usd"]) - float(e["switch_cost_usd"]) for e in est]
            out.append(f"Forecast savings at the decision: median {money(statistics.median(sav))} "
                       f"(range {money(min(sav))} to {money(max(sav))}); "
                       f"estimated first prompt median {statistics.median(e['estimated_first_prompt_tokens'] for e in est):.0f} tokens.")
    if errors:
        out += ["", "Errors: " + "; ".join(f"{e['policy']} r{e['repeat']}: {e['error']}" for e in errors)]
    return "\n".join(out) + "\n"


def main() -> None:
    for arg in sys.argv[1:]:
        print(summarize(Path(arg)))


if __name__ == "__main__":
    main()
