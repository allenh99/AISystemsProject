"""Which provider pairs could let compaction-aware routing beat the static cost/speed line?

Additive model over a recorded workload. A workload is the token totals of its
agent requests (uncached input, cached input, output, count) and of its
compaction calls (input, which is always uncached, output, count). For provider p:

    cost = (uncached * input_p + cached * cache_read_p + output * output_p) / 1e6
    time = count * ttft_p + output / tok_s_p

For a pair (A, B) there are four assignments of (agent requests, compaction
calls): all-A and all-B are static; the two mixes are what compaction-aware
routing adds (agent requests on one provider, compaction calls on the other;
switching only at compactions keeps agent requests warm). Static policies can mix
whole runs, so the static frontier is the segment between all-A and all-B (or
the dominating point). Since mix1 + mix2 = all-A + all-B, one mix is never
worse than the line; the question is by how much it is better.

A mix's gain: cost gain = 1 - cost / (cheapest static mixture at no more time);
time gain = 1 - time / (fastest static mixture at no more cost). "beats_all" marks
a mix that is cheaper and faster than every static mixture.

Assumptions: cache hit rate is the workload's recorded one on every provider;
latency per request is TTFT + output / throughput (no prefill term for large
uncached prompts); compaction calls are cold on both providers. Latency comes
from OpenRouter's 30-minute endpoint statistics (p50) unless measured values are
given, and those statistics are rough (see docs/swebench-paired-results.md).

Usage: python -m routing_experiment.pair_frontier --snapshot results/endpoint-survey-2026-12-03/endpoint-snapshot.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

PER_M = 1e6


@dataclass(frozen=True)
class Workload:
    name: str
    agent_n: int
    agent_uncached: int
    agent_cached: int
    agent_out: int
    comp_n: int
    comp_in: int
    comp_out: int


@dataclass(frozen=True)
class Endpoint:
    tag: str
    quantization: str
    input: float  # $/M
    cached: float
    output: float
    ttft_s: float
    tok_s: float


def part_cost(e: Endpoint, uncached: int, cached: int, out: int) -> float:
    return (uncached * e.input + cached * e.cached + out * e.output) / PER_M


def part_time(e: Endpoint, n: int, out: int) -> float:
    return n * e.ttft_s + out / e.tok_s


def assignment(w: Workload, agent: Endpoint, comp: Endpoint) -> tuple[float, float]:
    cost = part_cost(agent, w.agent_uncached, w.agent_cached, w.agent_out) + part_cost(comp, w.comp_in, 0, w.comp_out)
    time = part_time(agent, w.agent_n, w.agent_out) + part_time(comp, w.comp_n, w.comp_out)
    return cost, time


def static_mixtures(a: tuple[float, float], b: tuple[float, float], steps: int = 2001) -> list[tuple[float, float]]:
    return [(a[0] + (b[0] - a[0]) * i / (steps - 1), a[1] + (b[1] - a[1]) * i / (steps - 1)) for i in range(steps)]


def gains(point: tuple[float, float], statics: list[tuple[float, float]]) -> dict:
    c, t = point
    at_time = [sc for sc, st in statics if st <= t * (1 + 1e-9)]
    at_cost = [st for sc, st in statics if sc <= c * (1 + 1e-9)]
    return {"cost_gain": 1 - c / min(at_time) if at_time else None,
            "time_gain": 1 - t / min(at_cost) if at_cost else None,
            "beats_all": not at_time and not at_cost}


def evaluate_pair(w: Workload, a: Endpoint, b: Endpoint) -> dict:
    """Best mix of a real trade-off pair (one provider cheaper, the other faster).

    advantage = share of the fast provider's time saving the mix captures minus
    the share of its extra cost the mix pays: 0 on the static line, 1 for all
    of the speed at none of the extra cost. Dominated pairs get advantage None.
    """
    sa, sb = assignment(w, a, a), assignment(w, b, b)
    cheap, fast = (sa, sb) if sa[0] <= sb[0] else (sb, sa)
    trade_off = fast[1] < cheap[1] and fast[0] > cheap[0]
    statics = static_mixtures(sa, sb)
    best = None
    for agent, comp in ((a, b), (b, a)):
        mix = assignment(w, agent, comp)
        g = gains(mix, statics)
        adv = None
        if trade_off:
            adv = (cheap[1] - mix[1]) / (cheap[1] - fast[1]) - (mix[0] - cheap[0]) / (fast[0] - cheap[0])
        if best is None or (adv or -9) > (best["advantage"] or -9):
            best = {"agent": agent.tag, "compaction": comp.tag, "advantage": adv, **g, "mix": mix}
    return {"a": a.tag, "b": b.tag, "all_a": sa, "all_b": sb, "trade_off": trade_off,
            "cost_ratio": fast[0] / cheap[0], "time_ratio": cheap[1] / fast[1], **best}


def endpoints_from_snapshot(path: Path, quantizations: set[str] | None, min_uptime: float,
                            measured: dict[str, tuple[float, float]]) -> list[Endpoint]:
    out = []
    for e in json.loads(path.read_text())["data"]["endpoints"]:
        lat, thr, p = e.get("latency_last_30m") or {}, e.get("throughput_last_30m") or {}, e["pricing"]
        if quantizations and (e.get("quantization") or "unknown") not in quantizations:
            continue
        if (e.get("uptime_last_1d") or 0) < min_uptime or "tools" not in e.get("supported_parameters", []):
            continue
        ttft, tps = measured.get(e["tag"], (lat.get("p50", 0) / 1000, thr.get("p50", 0)))
        if not ttft or not tps:
            continue
        out.append(Endpoint(e["tag"], e.get("quantization") or "unknown", float(p["prompt"]) * PER_M,
                            float(p.get("input_cache_read") or p["prompt"]) * PER_M,
                            float(p["completion"]) * PER_M, ttft, tps))
    return out


def workload_from_journals(name: str, roots: list[Path]) -> Workload:
    t = dict(agent_n=0, agent_uncached=0, agent_cached=0, agent_out=0, comp_n=0, comp_in=0, comp_out=0)
    for root in roots:
        for j in root.glob("**/journals/gateway.jsonl"):
            for line in j.open():
                r = json.loads(line)
                if r["event"] != "request_finished" or r.get("status") != "completed":
                    continue
                cached = r.get("cached_tokens") or 0
                if r["kind"] == "compaction":
                    t["comp_n"] += 1
                    t["comp_in"] += r["prompt_tokens"]
                    t["comp_out"] += r["completion_tokens"]
                else:
                    t["agent_n"] += 1
                    t["agent_uncached"] += r["prompt_tokens"] - cached
                    t["agent_cached"] += cached
                    t["agent_out"] += r["completion_tokens"]
    return Workload(name, **t)


def workload_from_traces(name: str, roots: list[Path], threshold: int) -> Workload:
    from routing_experiment.simulate import build_traces, load_runs
    t = dict(agent_n=0, agent_uncached=0, agent_cached=0, agent_out=0, comp_n=0, comp_in=0, comp_out=0)
    for tr in build_traces(load_runs(roots)):
        if tr.threshold != threshold:
            continue
        for r in tr.reqs:
            if r.kind == "compaction":
                t["comp_n"] += 1
                t["comp_in"] += r.prompt
                t["comp_out"] += r.output
            else:
                t["agent_n"] += 1
                t["agent_uncached"] += r.prompt - r.cached
                t["agent_cached"] += r.cached
                t["agent_out"] += r.output
    return Workload(name, **t)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--swebench-roots", type=Path, nargs="*",
                    default=[Path("../swebench-runs/paired-01"), Path("../swebench-runs/paired-02")])
    ap.add_argument("--trace-roots", type=Path, nargs="*", default=[Path("results")])
    ap.add_argument("--quantizations", nargs="*", default=["fp8"], help="empty: all")
    ap.add_argument("--min-uptime", type=float, default=99.0)
    ap.add_argument("--measured", nargs="*", default=[], help="TAG=TTFT_S,TOK_S overrides")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-span", type=float, default=1.25,
                    help="rank only pairs where the fast side is this much faster and the cheap side this much cheaper")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    measured = {m.split("=")[0]: tuple(map(float, m.split("=")[1].split(","))) for m in args.measured}
    eps = endpoints_from_snapshot(args.snapshot, set(args.quantizations) or None, args.min_uptime, measured)
    workloads = [workload_from_journals("swebench-32k", args.swebench_roots),
                 workload_from_traces("exercism-6k", args.trace_roots, 6384)]
    report = {"endpoints": [e.__dict__ for e in eps], "workloads": [w.__dict__ for w in workloads], "pairs": {}}
    for w in workloads:
        rows = [evaluate_pair(w, a, b) for a, b in itertools.combinations(eps, 2)]
        rows.sort(key=lambda r: -(r["advantage"] if r["advantage"] is not None else -9))
        report["pairs"][w.name] = rows
        comp_share = {e.tag: part_cost(e, w.comp_in, 0, w.comp_out) /
                      assignment(w, e, e)[0] for e in eps}
        print(f"\n== {w.name}: {w.agent_n} agent requests, {w.comp_n} compactions; "
              f"compaction share of cost {min(comp_share.values()):.0%}-{max(comp_share.values()):.0%}")
        ranked = [r for r in rows if r["trade_off"] and r["cost_ratio"] >= args.min_span
                  and r["time_ratio"] >= args.min_span]
        print(f"{len(ranked)} pairs with a real trade-off (>= {args.min_span}x on both axes)")
        print(f"{'agent on':22} {'compaction on':22} {'advantage':>9} {'cost gain':>9} {'time gain':>9} "
              f"{'cost x':>6} {'time x':>6}")
        for r in ranked[:args.top]:
            fmt = lambda x: "-" if x is None else f"{x:+.1%}"
            print(f"{r['agent']:22} {r['compaction']:22} {fmt(r['advantage']):>9} {fmt(r['cost_gain']):>9} "
                  f"{fmt(r['time_gain']):>9} {r['cost_ratio']:6.2f} {r['time_ratio']:6.2f}")
        report["ranked"] = report.get("ranked", {}) | {w.name: ranked}
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
