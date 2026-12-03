"""Analyze paired SWE-bench batches (swebench_batch.py output): fixed A, fixed B, router.

Two estimators:

* Whole-run: totals and per-request ratios by arm, with a bootstrap over
  instances. Run-to-run trajectory variance (about +-30% per run) dominates.
* Within-run counterfactual (the precise one): the router's agent requests are
  treated exactly like fixed A's, so its only causal effect is where its
  compaction calls went. Each compaction call routed to B is compared with the
  same call on A: cost from A's prices (compaction calls are cold on both), time
  from A's measured compaction TTFT and decode rate in the fixed-A arm. Failed
  attempts on B count as added time.

Usage: python -m routing_experiment.paired_analysis ../swebench-runs/paired-01 ../swebench-runs/paired-02
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def journal_rows(folder: Path) -> list[dict]:
    path = folder / "journals" / "gateway.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def load_units(roots: list[Path], arms: tuple[str, ...]) -> dict[str, dict[str, dict]]:
    """unit (batch/[repeat/]instance) -> arm -> metrics, for units where every arm finished."""
    units: dict[str, dict[str, dict]] = defaultdict(dict)
    for root in roots:
        for summary in root.glob("**/summary.json"):
            folder = summary.parent
            arm = folder.name
            if arm not in arms:
                continue
            unit = f"{root.name}/{folder.parent.relative_to(root)}"
            s = json.loads(summary.read_text())
            fin = [r for r in journal_rows(folder) if r["event"] == "request_finished"]
            ok = [r for r in fin if r.get("status") == "completed"]
            comp = [r for r in ok if r["kind"] == "compaction"]
            units[unit][arm] = {
                "error": s.get("error"), "resolved": bool((s.get("grade") or {}).get("resolved")),
                "cost": sum(float(r.get("inline_cost_usd") or 0) for r in fin),
                "model_s": sum(r.get("response_time_s") or 0 for r in fin),
                "requests": len(ok), "compactions": len(comp),
                "compaction_cost": sum(float(r.get("inline_cost_usd") or 0) for r in comp),
                "compaction_s": sum(r.get("response_time_s") or 0 for r in comp),
                "summary_tokens": [r["completion_tokens"] for r in comp],
            }
    return {u: a for u, a in units.items() if all(arm in a for arm in arms)}


def instance(unit: str) -> str:
    return unit.rsplit("/", 1)[-1]


def per_request_point(units: dict, keys: list[str], a: str, b: str, r: str) -> dict:
    tot = lambda arm, k: sum(units[u][arm][k] for u in keys)
    base = (tot(a, "cost") / tot(a, "requests"), tot(a, "model_s") / tot(a, "requests"))
    pts = {arm: (tot(arm, "cost") / tot(arm, "requests") / base[0], tot(arm, "model_s") / tot(arm, "requests") / base[1])
           for arm in (a, b, r)}
    return pts


def counterfactual(roots: list[Path], a: str, b_tag: str, router_arm: str, prices_a: dict) -> dict:
    """Effect of the router's compaction routing versus the same runs with every call on A."""
    ttfts, decode_s, outs = [], 0.0, 0
    for root in roots:
        for folder in root.glob(f"**/{a}"):
            for r in journal_rows(folder):
                if (r["event"] == "request_finished" and r.get("status") == "completed" and r["kind"] == "compaction"
                        and r["completion_tokens"] > 200):
                    ttfts.append(r["first_delta_s"])
                    decode_s += r["last_delta_s"] - r["first_delta_s"]
                    outs += r["completion_tokens"]
    ttft, tps = sum(ttfts) / len(ttfts), outs / decode_s
    runs = []
    for root in roots:
        for folder in root.glob(f"**/{router_arm}"):
            if not (folder / "summary.json").exists():
                continue
            fin = [r for r in journal_rows(folder) if r["event"] == "request_finished"]
            d_cost = d_time = 0.0
            routed = kept = failed = 0
            for r in fin:
                if r["kind"] != "compaction":
                    continue
                if r["requested_provider"] != b_tag:
                    kept += 1
                    continue
                if r.get("status") != "completed":
                    failed += 1
                    d_time += r.get("response_time_s") or 0
                    continue
                routed += 1
                on_a = (r["prompt_tokens"] * prices_a["input"] + r["completion_tokens"] * prices_a["output"]) / 1e6
                d_cost += float(r["inline_cost_usd"]) - on_a
                d_time += r["response_time_s"] - (ttft + r["completion_tokens"] / tps)
            runs.append({"cost": sum(float(r.get("inline_cost_usd") or 0) for r in fin),
                         "time": sum(r.get("response_time_s") or 0 for r in fin),
                         "d_cost": d_cost, "d_time": d_time, "routed": routed, "kept": kept, "failed": failed})

    def effect(sample: list[dict]) -> tuple[float, float]:
        c, t = sum(x["cost"] for x in sample), sum(x["time"] for x in sample)
        dc, dt = sum(x["d_cost"] for x in sample), sum(x["d_time"] for x in sample)
        return dc / (c - dc), dt / (t - dt)

    point = effect(runs)
    rng = random.Random(1)
    boots = [effect([rng.choice(runs) for _ in runs]) for _ in range(4000)]
    ci = lambda i: (sorted(b[i] for b in boots)[100], sorted(b[i] for b in boots)[3899])
    return {"runs": len(runs), "a_compaction_ttft_s": ttft, "a_compaction_tok_s": tps,
            "routed_to_b": sum(x["routed"] for x in runs), "failed_on_b": sum(x["failed"] for x in runs),
            "kept_on_a": sum(x["kept"] for x in runs),
            "cost_effect": point[0], "cost_ci": ci(0), "time_effect": point[1], "time_ci": ci(1),
            "saved_usd": -sum(x["d_cost"] for x in runs), "added_s": sum(x["d_time"] for x in runs)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--arms", nargs=3, default=["morph", "deepinfra", "router"], help="fixed A, fixed B, router")
    ap.add_argument("--router-config", type=Path,
                    default=Path(__file__).parent / "router_configs" / "morph-deepinfra-32k.json")
    args = ap.parse_args(argv)
    a, b, r = args.arms
    cfg = json.loads(args.router_config.read_text())
    a_tag, b_tag = cfg["start_provider"], next(p for p in cfg["providers"] if p != cfg["start_provider"])
    out: dict = {"batches": {}}
    for roots, name in [([x], x.name) for x in args.roots] + [(args.roots, "all")]:
        units = load_units(roots, (a, b, r))
        keys = sorted(units)
        tot = lambda arm, k: sum(units[u][arm][k] for u in keys)
        arms = {arm: {"resolved": sum(units[u][arm]["resolved"] for u in keys), "cost_usd": tot(arm, "cost"),
                      "model_min": tot(arm, "model_s") / 60, "requests": tot(arm, "requests"),
                      "compactions": tot(arm, "compactions"),
                      "compaction_cost_share": tot(arm, "compaction_cost") / tot(arm, "cost"),
                      "truncated_runs": sum(units[u][arm]["error"] == "agent_output_truncated" for u in keys)}
                for arm in (a, b, r)}
        summaries = sorted(t for u in keys for arm in (a, b, r) for t in units[u][arm]["summary_tokens"])
        out["batches"][name] = {"pairs": len(keys), "arms": arms,
                                "per_request_vs_a": per_request_point(units, keys, a, b, r),
                                "summary_tokens_median": summaries[len(summaries) // 2],
                                "summary_tokens_p90": summaries[int(0.9 * len(summaries))]}
    out["counterfactual"] = counterfactual(args.roots, a, b_tag, r, cfg["prices"][a_tag])
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
