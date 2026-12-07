"""Summarize a fixed A vs fixed B calibration run: per-arm stats and paired differences.

Usage: python3 -m routing_experiment.ab_summary results/calibration-04

Reads only summary files; makes no requests. "first-delta" is the gateway's
first_delta_s (request receipt to first streamed delta), which includes the
gateway's dispatch time; it is not the upstream-only TTFT used by
RecentLatencyPolicy. The sign test is exact and two-sided over repeat pairs.
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1])
top = json.loads((root / "summary.json").read_text())
print("stop_reason:", top["stop_reason"], "| same model:", top.get("same_actual_model_across_attempts"),
      "| total:", top["resolved_total_cost_usd"])

rows = []
for a in top["attempts"]:
    s = json.loads((root / a["summary_path"]).read_text())
    calls = s["calls"]
    agent = [c for c in calls if c["kind"] == "agent"]
    comp = [c for c in calls if c["kind"] == "compaction"]
    cost = float(s["total_cost_usd"]) if s["total_cost_usd"] else math.nan
    comp_cost = sum(c["cost_usd"] or 0 for c in comp)
    ttft = [c["first_delta_s"] for c in calls if c["first_delta_s"] is not None]
    prompt = sum(c["prompt_tokens"] or 0 for c in agent)
    cached = sum(c["cached_tokens"] or 0 for c in agent)
    # A cache miss: a non-first, non-post-compaction agent call over 3k tokens with <10% cached.
    misses = sum(1 for i, c in enumerate(agent) if i and not c["first_post_compaction"]
                 and (c["prompt_tokens"] or 0) > 3000 and (c["cached_tokens"] or 0) < 0.1 * c["prompt_tokens"])
    rows.append(dict(rep=a["repeat"], arm=a["arm"], ok=a["task_success"], comp=s["compaction_count"],
                     req=s["request_count"], cost=cost, comp_share=comp_cost / cost if cost else math.nan,
                     wall=s["wall_time_s"], fd_med=st.median(ttft), fd_max=max(ttft),
                     out_med=st.median(c["completion_tokens"] for c in agent),
                     out_total=sum(c["completion_tokens"] for c in calls),
                     cache_frac=cached / prompt if prompt else math.nan, misses=misses,
                     limit=s["request_limit_reached"], pending=s["pending_charge_count"]))

print("\nrep arm ok comp req   cost_usd  comp%  wall_s fd_med   fd_max   out_med out_tot cache% miss")
for r in rows:
    print(f"{r['rep']:>3} {r['arm']:>3} {str(r['ok'])[0]:>2} {r['comp']:>4} {r['req']:>3} {r['cost']:.6f} "
          f"{r['comp_share']:5.0%} {r['wall']:7.1f} {r['fd_med']:8.2f} {r['fd_max']:8.2f} "
          f"{r['out_med']:7.0f} {r['out_total']:7d} {r['cache_frac']:6.0%} {r['misses']:>4}")

def describe(values):
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return "n/a"
    sd = st.stdev(values) if len(values) > 1 else 0.0
    return (f"median {st.median(values):.4g}  mean {st.mean(values):.4g}  sd {sd:.3g}  "
            f"cv {sd / st.mean(values):.0%}  range [{min(values):.4g}, {max(values):.4g}]  n={len(values)}")

for metric in ("cost", "wall", "fd_med", "out_total", "comp", "req", "comp_share", "cache_frac"):
    print(f"\n{metric}")
    for arm in ("A", "B"):
        print(f"  {arm}: {describe([r[metric] for r in rows if r['arm'] == arm])}")

print("\nPaired by repeat (B - A):")
diffs = {"cost": [], "wall": []}
for rep in sorted({r["rep"] for r in rows}):
    pair = {r["arm"]: r for r in rows if r["rep"] == rep}
    if set(pair) == {"A", "B"}:
        for k in diffs:
            diffs[k].append(pair["B"][k] - pair["A"][k])
        print(f"  rep {rep}: cost {pair['B']['cost'] - pair['A']['cost']:+.6f} "
              f"({(pair['B']['cost'] / pair['A']['cost'] - 1):+.0%})  wall {pair['B']['wall'] - pair['A']['wall']:+.1f}s")
for k, d in diffs.items():
    if d:
        neg = sum(x < 0 for x in d)
        # Exact two-sided sign test for "B lower" in neg of n pairs.
        n = len(d)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(neg, n - neg) + 1)) / 2 ** n)
        print(f"  {k}: B lower in {neg}/{n} pairs, median diff {st.median(d):+.4g}, sign-test p={p:.3f}")
