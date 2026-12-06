"""Analyze the compaction-strategy ablation.

SWE-bench (swebench_batch.py output, one arm per strategy, all on one fixed provider):

* Per strategy: resolved, billed cost, model time, requests, compactions (and
  failed attempts), compaction share of cost, summary output tokens, and the
  prompt/cached tokens of the first request after each compaction.
* Paired against a baseline strategy (default pi-default) on the instances where
  both finished: ratio of summed cost and model time, with a bootstrap over
  instances. Strategies change the agent's later trajectory, so these are
  whole-run comparisons with the usual +-30% run-to-run noise.
* Modelled router advantage per strategy. Each strategy's own recorded calls are
  repriced on the fast provider F (the arm's provider; times as measured) and the
  cheap provider S (prices below; times modelled from fixed speed regimes, by
  call kind). For a router that keeps agent requests on F and sends compaction
  calls to S:
      A = (c_F - c_S) / (C_F - C_S) - (t_S - t_F) / (T_S - T_F)
  where lower-case terms are the compaction calls' share and upper-case the
  whole run. These are MODELLED, not measured routing effects. Cached tokens are
  assumed to hit on S as they did on F.

CompactBench (compaction_matrix.py report.json): recall score by strategy and
cycle, by family, and billed cost per strategy.

Usage:
  python -m routing_experiment.strategy_analysis --swebench ../swebench-runs/strategy-16k-01 \
      --compactbench results/compactbench-01/report.json --output results/strategy-ablation-01/report.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

# $ per token (input, cached, output) from the Dec 1-3 2026 snapshot used throughout.
PRICES = {
    "morph/fp8": (0.059e-6, 0.005e-6, 0.52e-6),
    "deepinfra/fp8/flex": (0.0784e-6, 0.00235e-6, 0.235e-6),
}
# Fixed DeepInfra flex speed regimes measured in the fixed-DeepInfra arms: (TTFT s, decode tok/s).
REGIMES = {
    "slow (32k days)": {"agent": (3.26, 81.0), "compaction": (2.77, 88.0)},
    "fast (16k days)": {"agent": (1.21, 168.0), "compaction": (0.94, 202.0)},
}


def price(call: dict, provider: str) -> float:
    inp, cached, out = PRICES[provider]
    c = call.get("cached_tokens") or 0
    return ((call.get("prompt_tokens") or 0) - c) * inp + c * cached + (call.get("completion_tokens") or 0) * out


def load_runs(root: Path) -> list[dict]:
    runs = []
    for summary in sorted(root.glob("**/summary.json")):
        folder = summary.parent
        s = json.loads(summary.read_text())
        journal = folder / "journals" / "gateway.jsonl"
        rows = [json.loads(line) for line in journal.open()] if journal.exists() else []
        fin = [r for r in rows if r.get("event") == "request_finished"]
        ok = [r for r in fin if r.get("status") == "completed"]
        comp = [r for r in ok if r.get("kind") == "compaction"]
        firsts = [r for r in ok if r.get("first_post_compaction")]
        rel = folder.parent.relative_to(root)
        runs.append({
            "instance": rel.name, "repeat": str(rel.parent) if str(rel.parent) != "." else "r1",
            "arm": folder.name, "strategy": (s.get("compaction_strategy") or {}).get("name", "pi-default"),
            "provider": (s.get("config") or {}).get("gateway_provider"),
            "error": s.get("error"), "resolved": bool((s.get("grade") or {}).get("resolved")),
            "cost": sum(float(r.get("inline_cost_usd") or 0) for r in fin),
            "compaction_cost": sum(float(r.get("inline_cost_usd") or 0) for r in comp),
            "model_s": sum(r.get("response_time_s") or 0 for r in fin),
            "requests": len(ok), "compactions": len(comp),
            "compactions_failed": (s.get("agent") or {}).get("compactions_failed"),
            "summary_tokens": [r.get("completion_tokens") or 0 for r in comp],
            "post_prompt_tokens": [r.get("prompt_tokens") or 0 for r in firsts],
            "post_cached_tokens": [r.get("cached_tokens") or 0 for r in firsts],
            "calls": ok,
        })
    return runs


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _p90(xs: list[float]) -> float | None:
    return sorted(xs)[int(0.9 * (len(xs) - 1))] if xs else None


def per_strategy(runs: list[dict]) -> dict[str, dict]:
    out = {}
    for name in sorted({r["strategy"] for r in runs}):
        rs = [r for r in runs if r["strategy"] == name]
        cost = sum(r["cost"] for r in rs)
        summ = [t for r in rs for t in r["summary_tokens"]]
        post_p = [t for r in rs for t in r["post_prompt_tokens"]]
        post_c = [t for r in rs for t in r["post_cached_tokens"]]
        errors: dict[str, int] = defaultdict(int)
        for r in rs:
            errors[r["error"] or "none"] += 1
        out[name] = {
            "runs": len(rs), "resolved": sum(r["resolved"] for r in rs), "cost_usd": round(cost, 4),
            "model_min": round(sum(r["model_s"] for r in rs) / 60, 1),
            "requests": sum(r["requests"] for r in rs), "compaction_calls": sum(r["compactions"] for r in rs),
            "compactions_failed": sum(r["compactions_failed"] or 0 for r in rs),
            "compaction_share_of_cost": round(sum(r["compaction_cost"] for r in rs) / cost, 3) if cost else None,
            "summary_tokens_median": _median(summ), "summary_tokens_p90": _p90(summ),
            "post_compaction_prompt_median": _median(post_p),
            "post_compaction_cached_frac_median": _median([c / p for c, p in zip(post_c, post_p) if p]),
            "errors": dict(errors),
        }
    return out


def _bootstrap(units: list, stat, n: int = 4000, seed: int = 0) -> tuple[float | None, float | None]:
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        v = stat([rng.choice(units) for _ in units])
        if v is not None:
            vals.append(v)
    if len(vals) < n // 2:
        return None, None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def paired(runs: list[dict], baseline: str) -> dict[str, dict]:
    by = {(r["repeat"], r["instance"], r["strategy"]): r for r in runs}
    out = {}
    for name in sorted({r["strategy"] for r in runs} - {baseline}):
        units = [(by[(rep, iid, baseline)], by[(rep, iid, name)]) for (rep, iid, s) in by
                 if s == name and (rep, iid, baseline) in by]
        if not units:
            continue

        def ratio(key):
            return lambda us: (sum(b[key] for _, b in us) / den) if (den := sum(a[key] for a, _ in us)) else None

        out[name] = {
            "pairs": len(units),
            "resolved": f"{sum(b['resolved'] for _, b in units)} vs {sum(a['resolved'] for a, _ in units)} ({baseline})",
            "cost_ratio": ratio("cost")(units), "cost_ratio_ci": _bootstrap(units, ratio("cost")),
            "model_time_ratio": ratio("model_s")(units), "model_time_ratio_ci": _bootstrap(units, ratio("model_s")),
        }
    return out


def advantage(runs: list[dict], fast: str, slow: str, regime: dict) -> float | None:
    C_F = C_S = c_F = c_S = T_F = T_S = t_F = t_S = 0.0
    for r in runs:
        for call in r["calls"]:
            kind = "compaction" if call.get("kind") == "compaction" else "agent"
            ttft, tps = regime[kind]
            cf, cs = price(call, fast), price(call, slow)
            tf = call.get("response_time_s") or 0
            ts = ttft + (call.get("completion_tokens") or 0) / tps
            C_F += cf; C_S += cs; T_F += tf; T_S += ts
            if kind == "compaction":
                c_F += cf; c_S += cs; t_F += tf; t_S += ts
    if C_F - C_S <= 0 or T_S - T_F <= 0:
        return None
    return (c_F - c_S) / (C_F - C_S) - (t_S - t_F) / (T_S - T_F)


def modelled_advantage(runs: list[dict], slow: str = "deepinfra/fp8/flex") -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name in sorted({r["strategy"] for r in runs}):
        rs = [r for r in runs if r["strategy"] == name and r["provider"] in PRICES]
        if not rs:
            continue
        fast = rs[0]["provider"]
        out[name] = {}
        for label, regime in REGIMES.items():
            a = advantage(rs, fast, slow, regime)
            lo, hi = _bootstrap(rs, lambda us: advantage(us, fast, slow, regime), n=2000)
            out[name][label] = {"advantage": a, "ci95": [lo, hi]}
    return out


def compactbench_summary(report: dict) -> dict[str, Any]:
    rows = [r for r in report.get("results", []) if not r.get("error")]
    errors = [{"case_id": r.get("case_id"), "strategy": r.get("strategy"), "error": r.get("error")}
              for r in report.get("results", []) if r.get("error")]
    by_cycle: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_family: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    billed: dict[str, float] = defaultdict(float)
    summary_chars: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        billed[r["strategy"]] += float((r.get("billed") or {}).get("total_usd") or 0)
        for c in r.get("cycles", []):
            summary_chars[r["strategy"]].append(c.get("summary_chars") or 0)
            for read in c.get("reads", []):
                if read.get("score") is not None:
                    by_cycle[r["strategy"]][c["cycle"]].append(read["score"])
                    by_family[r["strategy"]][r.get("family")].append(read["score"])
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    return {
        "strategies": {s: {"mean_score": mean([x for v in cyc.values() for x in v]),
                           "score_by_cycle": {k: mean(v) for k, v in sorted(cyc.items())},
                           "score_by_family": {k: mean(v) for k, v in sorted(by_family[s].items())},
                           "summary_chars_median": _median(summary_chars[s]),
                           "billed_usd": round(billed[s], 4)}
                       for s, cyc in sorted(by_cycle.items())},
        "errors": errors, "billed_total_usd": report.get("billed_total_usd"),
        "not_run_budget": report.get("not_run_budget"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--swebench", type=Path, nargs="*", default=[], help="swebench_batch output folders")
    ap.add_argument("--compactbench", type=Path, help="compaction_matrix report.json")
    ap.add_argument("--baseline", default="pi-default")
    ap.add_argument("--arms", nargs="*", help="only these arm folder names")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    report: dict[str, Any] = {}
    runs = [r for root in args.swebench for r in load_runs(root) if not args.arms or r["arm"] in args.arms]
    if runs:
        report["swebench"] = {"per_strategy": per_strategy(runs), "paired_vs_baseline": paired(runs, args.baseline),
                              "modelled_router_advantage": modelled_advantage(runs),
                              "note": "advantage is modelled from each strategy's own calls (see module docstring)"}
    if args.compactbench:
        report["compactbench"] = compactbench_summary(json.loads(args.compactbench.read_text()))
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
