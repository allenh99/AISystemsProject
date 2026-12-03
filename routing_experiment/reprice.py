"""No-spend counterfactual repricing of recorded request traces.

Replays single-provider runs (fixed arms and calibrations) under hypothetical
A->B switch points and price tables, using each request's recorded prompt,
cached and output token counts. Assumptions (stated in the report):

* The agent's request sequence does not depend on routing (same model).
* Cache behaviour is provider-independent: a request keeps its recorded
  cached-token count unless it is the first request sent to a new provider,
  where cached tokens drop to ``cold_cached`` (the shared system prefix we
  observed after real switches). The request after a switch is warm again.
* No cache-write charges (true for every provider used here).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

PER_M = 1_000_000


@dataclass(frozen=True)
class Req:
    kind: str  # "agent" or "compaction"
    prompt: int
    cached: int
    output: int
    first_post: bool


@dataclass(frozen=True)
class Prices:
    input: float  # USD per million uncached input tokens
    cached: float  # USD per million cached input tokens
    output: float  # USD per million output tokens


def request_cost(r: Req, p: Prices, cached: int) -> float:
    cached = min(cached, r.prompt)
    return ((r.prompt - cached) * p.input + cached * p.cached + r.output * p.output) / PER_M


def trace_cost(trace: list[Req], a: Prices, b: Prices, switch_at: int | None, cold_cached: int) -> float:
    """Cost with requests [0, switch_at) on A and [switch_at, end) on B."""
    total = 0.0
    for i, r in enumerate(trace):
        on_b = switch_at is not None and i >= switch_at
        cached = min(r.cached, cold_cached) if (switch_at is not None and i == switch_at and i > 0) else r.cached
        total += request_cost(r, b if on_b else a, cached)
    return total


def alignment_penalty(r: Req, b: Prices, cold_cached: int) -> float:
    """Extra cost of making ``r`` the first request on B instead of a warm one."""
    lost = max(r.cached - min(r.cached, cold_cached), 0)
    return lost * (b.input - b.cached) / PER_M


def compaction_indices(trace: list[Req]) -> tuple[int | None, int | None]:
    """(first compaction call, first post-compaction agent request)."""
    call = next((i for i, r in enumerate(trace) if r.kind == "compaction"), None)
    post = next((i for i, r in enumerate(trace) if r.first_post), None)
    return call, post


def mid_segment_indices(trace: list[Req]) -> list[int]:
    """Agent requests that are neither the first request nor first-post-compaction."""
    return [i for i, r in enumerate(trace) if i > 0 and r.kind == "agent" and not r.first_post]


def load_trace(journal: Path) -> list[Req]:
    out = []
    for line in journal.read_text().splitlines():
        e = json.loads(line)
        if e.get("event") != "request_finished" or e.get("status") != "completed":
            continue
        out.append(Req(e["kind"], int(e["prompt_tokens"] or 0), int(e["cached_tokens"] or 0),
                       int(e["completion_tokens"] or 0), bool(e.get("first_post_compaction"))))
    return out


def load_traces(grid_dir: Path) -> dict[str, dict]:
    rows = {r["job_id"]: r for r in json.loads((grid_dir / "results.json").read_text())["rows"]}
    traces = {}
    for job, row in sorted(rows.items()):
        if row.get("arm") not in ("fixed-a", "fixed-b") and not job.startswith("cal-"):
            continue
        journal = grid_dir / "jobs" / job / "journals" / "gateway.jsonl"
        if not journal.exists():
            continue
        traces[job] = {"window": row["window"], "trace": load_trace(journal),
                       "cost_limited": bool(row.get("cost_limit_reached")),
                       "observed_cost": float(row["total_cost_usd"])}
    return traces


def analyze_trace(trace: list[Req], a: Prices, b: Prices, cold_cached: int) -> dict | None:
    call, post = compaction_indices(trace)
    if call is None or post is None:
        return None
    stay = trace_cost(trace, a, b, None, cold_cached)
    mids = mid_segment_indices(trace)
    pens = [alignment_penalty(trace[i], b, cold_cached) for i in mids]
    pre = [alignment_penalty(trace[i], b, cold_cached) for i in mids if i < call]
    # Late in the first segment = last quarter of requests before the first compaction.
    late = [alignment_penalty(trace[i], b, cold_cached) for i in mids if call * 0.75 <= i < call]
    curve = [trace_cost(trace, a, b, n, cold_cached) for n in range(len(trace))]
    best_n = min(range(len(curve)), key=curve.__getitem__)
    return {
        "stay_a": stay,
        "all_b": curve[0],
        "at_compaction_call": curve[call],
        "after_compaction": curve[post],
        "hindsight_best": curve[best_n],
        "hindsight_best_index": best_n,
        "compaction_call_index": call,
        "aligned_penalty": alignment_penalty(trace[post], b, cold_cached),
        "call_penalty": alignment_penalty(trace[call], b, cold_cached),
        "mid_penalty_mean": statistics.fmean(pens) if pens else 0.0,
        "mid_penalty_max": max(pens, default=0.0),
        "late_seg1_penalty_mean": statistics.fmean(late) if late else 0.0,
        "mid_cached_mean": statistics.fmean(trace[i].cached for i in mids) if mids else 0.0,
        "pre_compaction_mid_cached_mean": statistics.fmean(trace[i].cached for i in mids if i < call)
        if any(i < call for i in mids) else 0.0,
    }


def synthetic_prices(a_input: float, cached_ratio: float, b_ratio: float = 0.8) -> tuple[Prices, Prices]:
    a = Prices(a_input, a_input * cached_ratio, a_input * 4)
    b = Prices(a.input * b_ratio, a.cached * b_ratio, a.output * b_ratio)
    return a, b


OBSERVED = {
    "crusoe": Prices(0.2117, 0.0051, 0.876),
    "makora": Prices(0.15, 0.006, 0.80),
    "morph": Prices(0.059, 0.005, 0.52),
}


def required_repeats(cv: float, effect: float) -> float:
    """Repeats per arm for a two-sample test at alpha=0.05, power=0.8."""
    if effect <= 0:
        return math.inf
    return 2 * (1.96 + 0.8416) ** 2 * (cv / effect) ** 2


def run_cost_cv(grid_dir: Path) -> float:
    """Pooled coefficient of variation of total cost across repeated identical cells (uncapped only)."""
    rows = json.loads((grid_dir / "results.json").read_text())["rows"]
    cells: dict[tuple, list[float]] = {}
    for r in rows:
        if r["phase"].startswith("eval") and not r.get("cost_limit_reached") and r.get("total_cost_usd"):
            cells.setdefault((r["window"], r.get("pair"), r["arm"]), []).append(float(r["total_cost_usd"]))
    cvs = [statistics.stdev(v) / statistics.fmean(v) for v in cells.values() if len(v) >= 2]
    return math.sqrt(statistics.fmean(c * c for c in cvs)) if cvs else float("nan")


def summarize(traces: dict[str, dict], a: Prices, b: Prices, cold_cached: int) -> dict:
    per = {}
    for job, t in traces.items():
        res = analyze_trace(t["trace"], a, b, cold_cached)
        if res:
            per[job] = res
    def med(key, rel=False):
        vals = [(v[key] / v["stay_a"]) if rel else v[key] for v in per.values()]
        return statistics.median(vals) if vals else float("nan")
    return {
        "n_traces": len(per),
        "median_stay_a_usd": med("stay_a"),
        "median_mid_penalty_usd": med("mid_penalty_mean"),
        "median_mid_penalty_pct": 100 * med("mid_penalty_mean", rel=True),
        "median_late_penalty_pct": 100 * med("late_seg1_penalty_mean", rel=True),
        "median_max_penalty_pct": 100 * med("mid_penalty_max", rel=True),
        "median_aligned_penalty_pct": 100 * med("aligned_penalty", rel=True),
        "median_call_penalty_pct": 100 * med("call_penalty", rel=True),
        "median_call_vs_after_saving_pct": 100 * statistics.median(
            [(v["after_compaction"] - v["at_compaction_call"]) / v["stay_a"] for v in per.values()]) if per else float("nan"),
        "per_trace": per,
    }


def window_extrapolation(traces: dict[str, dict], windows: list[tuple[str, int, int]], b: Prices, cold_cached: int) -> list[dict]:
    """Penalty per mid-segment switch at larger windows, scaling cached tokens linearly.

    Mid-segment context grows from the post-compaction size to (window - reserve);
    a uniformly random mid-segment switch sees the midpoint. The warm-cache ratio
    and post-compaction size are taken from the recorded traces.
    """
    posts, ratios = [], []
    for t in traces.values():
        for i, r in enumerate(t["trace"]):
            if r.first_post:
                posts.append(r.prompt)
            elif i > 0 and r.kind == "agent" and r.prompt > 0:
                ratios.append(r.cached / r.prompt)
    post, ratio = statistics.median(posts), statistics.median(ratios)
    out = []
    for name, window, reserve in windows:
        mid_prompt = (post + (window - reserve)) / 2
        cached = mid_prompt * ratio
        lost = max(cached - cold_cached, 0)
        out.append({"window": name, "mid_prompt_tokens": round(mid_prompt), "mid_cached_tokens": round(cached),
                    "penalty_usd": lost * (b.input - b.cached) / PER_M})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cold-cached", type=int, default=512)
    args = ap.parse_args(argv)

    traces = load_traces(args.grid_dir)
    cv = run_cost_cv(args.grid_dir)
    scenarios = [("observed crusoe->makora (close)", OBSERVED["crusoe"], OBSERVED["makora"]),
                 ("observed crusoe->morph (far)", OBSERVED["crusoe"], OBSERVED["morph"])]
    for a_in in (0.2, 1.0, 3.0):
        for cr in (0.025, 0.1, 0.25, 0.5):
            a, b = synthetic_prices(a_in, cr)
            scenarios.append((f"A ${a_in}/M in, cached {cr:.3g}x, B=0.8xA", a, b))

    results = []
    for name, a, b in scenarios:
        s = summarize(traces, a, b, args.cold_cached)
        s.update({"scenario": name, "a": a.__dict__, "b": b.__dict__,
                  "repeats_needed_mid": required_repeats(cv, s["median_mid_penalty_pct"] / 100),
                  "repeats_needed_late": required_repeats(cv, s["median_late_penalty_pct"] / 100)})
        results.append(s)

    windows = [("24k (obs)", 24576, 7500), ("32k (obs)", 32768, 10000), ("64k", 65536, 16384), ("128k", 131072, 16384)]
    extrap = {name: window_extrapolation(traces, windows, b, args.cold_cached)
              for name, b in [("makora", OBSERVED["makora"]), ("B $0.8/M, cached 0.1x", Prices(0.8, 0.08, 3.2)),
                              ("B $2.4/M, cached 0.1x", Prices(2.4, 0.24, 9.6))]}
    observed_mid = {w: statistics.fmean(analyze_trace(t["trace"], OBSERVED["crusoe"], OBSERVED["makora"], args.cold_cached)
                                         ["mid_cached_mean"] for t in traces.values() if t["window"] == w
                                         and compaction_indices(t["trace"])[0] is not None)
                    for w in sorted({t["window"] for t in traces.values()})}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"assumptions": __doc__, "cold_cached": args.cold_cached, "run_cost_cv": cv,
               "traces": {k: {"window": v["window"], "requests": len(v["trace"]), "cost_limited": v["cost_limited"]}
                          for k, v in traces.items()},
               "scenarios": results, "window_extrapolation": extrap, "observed_mid_cached_by_window": observed_mid}
    (args.output_dir / "reprice.json").write_text(json.dumps(payload, indent=2, default=str))
    (args.output_dir / "report.md").write_text(render(payload))
    print(render(payload))
    return 0


def render(p: dict) -> str:
    lines = ["# Counterfactual repricing (no spend)", "",
             f"Traces: {len(p['traces'])} single-provider runs. Cold cached tokens at a switch: {p['cold_cached']}. "
             f"Run-to-run cost CV (uncapped repeated cells): {p['run_cost_cv']:.0%}.", "",
             "Penalty = extra cost from losing the cache on the first request sent to B, as % of the stay-on-A run cost (median over traces).", "",
             "| Scenario | Stay-A $ | Mid-segment switch | Late in segment | Worst point | At first post-compaction req | At compaction call | Call vs. after saving | Repeats/arm to detect (mid / late) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in p["scenarios"]:
        rn = lambda x: "inf" if x == math.inf else f"{x:,.0f}"
        lines.append(f"| {s['scenario']} | {s['median_stay_a_usd']:.4f} | {s['median_mid_penalty_pct']:.2f}% | "
                     f"{s['median_late_penalty_pct']:.2f}% | {s['median_max_penalty_pct']:.2f}% | "
                     f"{s['median_aligned_penalty_pct']:.2f}% | {s['median_call_penalty_pct']:.2f}% | "
                     f"{s['median_call_vs_after_saving_pct']:.2f}% | {rn(s['repeats_needed_mid'])} / {rn(s['repeats_needed_late'])} |")
    lines += ["", "## Larger windows (extrapolated, absolute $ per mid-segment switch)", "",
              "Observed mean mid-segment cached tokens: " + ", ".join(f"{w}: {v:,.0f}" for w, v in p["observed_mid_cached_by_window"].items()), "",
              "| B prices | " + " | ".join(r["window"] for r in next(iter(p["window_extrapolation"].values()))) + " |",
              "|---|" + "---|" * len(next(iter(p["window_extrapolation"].values())))]
    for name, rows in p["window_extrapolation"].items():
        lines.append(f"| {name} | " + " | ".join(f"${r['penalty_usd']:.4f} ({r['mid_cached_tokens']:,} tok)" for r in rows) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
