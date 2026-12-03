"""Offline cost-and-latency simulator for routing policies (no spend).

Replays recorded request traces (token counts per request, in order) under a
routing policy, charging each request at the chosen provider's prices and
drawing its latency from that provider's recorded latency history. Results are
model-based estimates, not measurements.

Model and assumptions (also written into the report):

* Workload: the agent's request sequence does not depend on routing (same model
  on every provider), so a trace recorded on one provider replays on another.
* Cache: an agent request keeps its recorded cached-token count if the previous
  agent request went to the same provider; otherwise it is cold (``cold_cached``
  tokens). Returning to a provider is also cold (conservative). Compaction calls
  and first-post-compaction requests keep their recorded (already cold) counts.
* Latency: request latency = TTFT + output_tokens * seconds_per_token. Each
  provider follows one recorded run's latency history, entered at a random
  offset and advanced by *simulated wall time* (tools included), whether or not
  the policy is using that provider. Congestion therefore persists for as long
  as it did live, and an idle provider can recover. Providers are independent
  (no contemporaneous logs exist for the pairs studied). TTFT of a sample taken
  on the other cache class (warm vs uncached-heavy) is scaled by the provider's
  measured heavy/warm ratio. Scenario ``iid`` draws samples independently
  instead; reactive gains should vanish there.
* Wall time = request latencies (Pi is serial) + the trace's recorded tool time.

Policies see only what the gateway sees at dispatch: request kind, prompt size,
whether it starts a segment, elapsed time, and the latencies of their own past
requests. They never see future requests.

Evaluation: static policies (fixed providers, switch-at-request-k in both
directions, compaction-boundary switch) define a lower convex hull in
(normalized cost, normalized time); run-level randomized mixes reach any point
on it. An adaptive policy is reported by its gain against that hull at matched
time (cost) and matched cost (time). Workload traces are split by collection
block into train / validation / test; latency runs are split in two halves by a
run-name hash: one half fits the policy priors and serves validation, the other
is the test environment. Lambda and hyperparameters are chosen on validation.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

from routing_experiment.policy import CompactionAwareRouter as RouterCore

PER_M = 1_000_000
COLD_CACHED = 512


# ---------------------------------------------------------------- data model

@dataclass(frozen=True)
class Req:
    kind: str  # "agent" or "compaction"
    prompt: int
    cached: int
    output: int
    first_post: bool


@dataclass(frozen=True)
class Trace:
    name: str
    source: str  # results folder it came from
    provider: str  # provider it was recorded on
    reqs: tuple[Req, ...]
    tool_time_s: float
    threshold: int  # configured compaction trigger: context window - reserve tokens

    @property
    def compactions(self) -> int:
        return sum(r.kind == "compaction" for r in self.reqs)


@dataclass(frozen=True)
class Prices:
    input: float  # USD per million uncached input tokens
    cached: float  # USD per million cached input tokens
    output: float  # USD per million output tokens


# Per-million prices from the endpoint snapshot (results/feasibility-12).
PRICES = {
    "crusoe": Prices(0.2117, 0.00511, 0.876),
    "deepinfra": Prices(0.0784, 0.002352, 0.2352),
    "morph": Prices(0.059, 0.005, 0.52),
    "makora": Prices(0.15, 0.006, 0.8),
}
PROVIDER_NAMES = {"Crusoe": "crusoe", "DeepInfra": "deepinfra", "Morph": "morph", "Makora": "makora"}


def request_cost(r: Req, p: Prices, cached: int) -> float:
    cached = max(0, min(cached, r.prompt))
    return ((r.prompt - cached) * p.input + cached * p.cached + r.output * p.output) / PER_M


# ---------------------------------------------------------------- loading

def _req(c: dict) -> Req:
    return Req(c.get("kind") or "agent", int(c.get("prompt_tokens") or 0), int(c.get("cached_tokens") or 0),
               int(c.get("completion_tokens") or 0), bool(c.get("first_post_compaction")))


def _rate(c: dict) -> float | None:
    out, rt, ft = c.get("completion_tokens") or 0, c.get("response_time_s"), c.get("first_delta_s")
    if rt is None or ft is None or out < 50 or rt - ft <= 0.2:
        return None
    return out / (rt - ft)


def _calls_from_journal(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "request_finished":
            rows.append({**e, "actual_provider": e.get("inline_provider")})
    return rows


def _threshold(manifest: Path, summary: dict) -> int | None:
    """Window - reserve from the run's own settings (task-harness manifest or SWE-bench runner config)."""
    try:
        c = json.loads(manifest.read_text()).get("compaction") or {}
        if c.get("effectiveContextWindow") is not None and c.get("reserveTokens") is not None:
            return int(c["effectiveContextWindow"]) - int(c["reserveTokens"])
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    cfg = summary.get("config") or {}
    try:
        return int(cfg["context_window"]) - int(cfg["reserve_tokens"])
    except (KeyError, TypeError, ValueError):
        return None


def load_runs(roots: Iterable[Path]) -> list[dict]:
    """Every recorded run with per-request calls: {name, source, calls, wall_s}."""
    runs, seen = [], set()
    for root in roots:
        for summary in sorted(root.rglob("summary.json")):
            name = str(summary.parent.relative_to(root.parent))
            if name in seen:  # the same committed run in the main checkout and a worktree
                continue
            seen.add(name)
            try:
                s = json.loads(summary.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            journal = summary.parent / "journals" / "gateway.jsonl"
            calls = s.get("calls")
            if (not calls or calls[0].get("response_time_s") is None) and journal.exists():
                calls = _calls_from_journal(journal)
            if not calls:
                continue
            wall = s.get("wall_time_s", s.get("agent_wall_s"))
            runs.append({"name": name, "source": root.name, "calls": calls, "wall_s": wall,
                         "threshold": _threshold(summary.parent / "manifest.json", s)})
    return runs


def build_traces(runs: list[dict], min_compactions: int = 1) -> list[Trace]:
    traces = []
    for run in runs:
        calls = [c for c in run["calls"] if c.get("status") == "completed"]
        provs = {PROVIDER_NAMES.get(c.get("actual_provider")) for c in calls}
        if len(provs) != 1 or None in provs or not calls:
            continue  # single-provider runs only, so recorded cache counts are self-consistent
        reqs = tuple(_req(c) for c in calls)
        if sum(r.kind == "compaction" for r in reqs) < min_compactions:
            continue
        req_time = sum(c.get("response_time_s") or 0 for c in calls)
        if run["wall_s"] is None or run.get("threshold") is None or any(
                c.get("response_time_s") is None for c in calls):
            continue
        traces.append(Trace(run["name"], run["source"], provs.pop(), reqs, max(0.0, run["wall_s"] - req_time),
                            run["threshold"]))
    return traces




HEAVY_UNCACHED = 3000  # uncached prompt tokens above which prefill is "heavy"


def is_heavy(r: Req, cached: int) -> bool:
    return r.kind == "compaction" or r.prompt - cached > HEAVY_UNCACHED


# ---------------------------------------------------------------- latency environment

@dataclass(frozen=True)
class LatencySample:
    ttft: float
    spt: float  # decode seconds per output token
    heavy: bool  # recorded on an uncached-heavy request


@dataclass(frozen=True)
class LatencySeq:
    """One recorded run's latency history for one provider, on its own clock."""
    name: str
    samples: tuple[LatencySample, ...]
    starts: tuple[float, ...]  # when each request started within the run (s)
    duration: float

    def at(self, t: float) -> LatencySample:
        i = bisect.bisect_right(self.starts, t % self.duration) - 1
        return self.samples[max(i, 0)]


def build_latency(runs: list[dict]) -> dict[str, list[LatencySeq]]:
    out: dict[str, list[LatencySeq]] = {}
    for run in runs:
        calls = [c for c in run["calls"] if c.get("status") == "completed"
                 and c.get("first_delta_s") is not None and c.get("response_time_s") is not None]
        if not calls:
            continue
        # Tool time is spread evenly between requests to rebuild the run's clock.
        req_time = sum(c["response_time_s"] for c in calls)
        gap = max(0.0, (run["wall_s"] or req_time) - req_time) / len(calls)
        clock, by = 0.0, {}
        for c in calls:
            prov = PROVIDER_NAMES.get(c.get("actual_provider"))
            if prov:
                by.setdefault(prov, []).append((clock, c))
            clock += c["response_time_s"] + gap
        for prov, rows in by.items():
            rates = [r for r in (_rate(c) for _, c in rows) if r]
            if len(rows) < 5 or not rates:
                continue
            fill = 1 / statistics.median(rates)  # this run's typical decode speed for short outputs
            samples = tuple(LatencySample(c["first_delta_s"], 1 / _rate(c) if _rate(c) else fill,
                                          c.get("kind") == "compaction" or
                                          (c.get("prompt_tokens") or 0) - (c.get("cached_tokens") or 0) > HEAVY_UNCACHED)
                            for _, c in rows)
            starts = tuple(t - rows[0][0] for t, _ in rows)
            out.setdefault(prov, []).append(LatencySeq(run["name"], samples, starts, max(clock - rows[0][0], 1.0)))
    return out


def heavy_ratios(latency: dict[str, list[LatencySeq]]) -> dict[str, float]:
    """Per provider: mean TTFT on uncached-heavy requests / on warm requests."""
    out = {}
    for p, seqs in latency.items():
        hv = [s.ttft for q in seqs for s in q.samples if s.heavy]
        wm = [s.ttft for q in seqs for s in q.samples if not s.heavy]
        out[p] = statistics.fmean(hv) / statistics.fmean(wm) if len(hv) >= 10 and wm else 1.0
    return out


class LatencyEnv:
    def __init__(self, seqs: dict[str, list[LatencySeq]], mode: str = "block", regime_speed: float = 1.0) -> None:
        if mode not in ("block", "iid"):
            raise ValueError("mode must be block or iid")
        self.seqs, self.mode, self.speed = seqs, mode, regime_speed
        self.ratios = heavy_ratios(seqs)
        self.pool = {p: [s for q in v for s in q.samples] for p, v in seqs.items()}

    def draw(self, rng: random.Random) -> Callable[[str, float], LatencySample]:
        if self.mode == "iid":
            return lambda p, t: rng.choice(self.pool[p])
        pick = {p: rng.choice(v) for p, v in self.seqs.items()}
        off = {p: rng.uniform(0, q.duration) for p, q in pick.items()}
        return lambda p, t: pick[p].at(off[p] + t * self.speed)

    def latency(self, p: str, s: LatencySample, r: Req, heavy: bool) -> tuple[float, float]:
        ratio = self.ratios[p]
        ttft = s.ttft * (ratio if heavy and not s.heavy else 1 / ratio if s.heavy and not heavy else 1.0)
        return ttft, r.output * s.spt


def latency_split(latency: dict[str, list[LatencySeq]], salt: str = "lat1") -> tuple[dict, dict]:
    """(prior half, eval half), split by run-name hash within each provider."""
    prior, ev = {}, {}
    for p, seqs in latency.items():
        for q in seqs:
            h = int(hashlib.sha256((salt + p + q.name).encode()).hexdigest()[:8], 16)
            (ev if h % 2 else prior).setdefault(p, []).append(q)
    return prior, ev


# ---------------------------------------------------------------- workload split

TEST_BLOCKS = frozenset({"grid-01", "comparison-03", "profile-01"})
VAL_BLOCKS = frozenset({"comparison-02", "comparison-04", "comparison-05",
                        "pilot-hidden-16k", "pilot-hidden-32k", "pilot-long-32k"})


def block(name: str) -> str:
    parts = name.split("/")
    return parts[1] if len(parts) > 1 else parts[0]


def split_traces(traces: Sequence[Trace]) -> tuple[list[Trace], list[Trace], list[Trace]]:
    train = [t for t in traces if block(t.name) not in TEST_BLOCKS | VAL_BLOCKS]
    val = [t for t in traces if block(t.name) in VAL_BLOCKS]
    test = [t for t in traces if block(t.name) in TEST_BLOCKS]
    return train, val, test


# ---------------------------------------------------------------- policies

@dataclass
class View:
    """What a policy may see when choosing the provider for request i."""
    i: int
    kind: str
    prompt: int
    segment_start: bool  # first request, or first request after a compaction
    current: str | None  # provider of the previous agent request
    now: float  # elapsed simulated wall time (s)


class Policy(Protocol):
    name: str
    def reset(self) -> None: ...
    def choose(self, v: View) -> str: ...
    def observe(self, provider: str, ttft: float, spt: float | None, heavy: bool, now: float) -> None: ...


class _Static:
    static = True
    def reset(self): pass
    def observe(self, provider, ttft, spt, heavy, now): pass


class Fixed(_Static):
    def __init__(self, p: str) -> None:
        self.p, self.name = p, f"fixed-{p}"
    def choose(self, v): return self.p


class SwitchAt(_Static):
    """A for the first round(frac * n) requests of the trace, then B."""
    def __init__(self, a: str, b: str, frac: float, n: int) -> None:
        self.a, self.b, self.k = a, b, round(frac * n)
        self.name = f"switch-{a}>{b}@{frac:.2f}"
    def choose(self, v): return self.b if v.i >= self.k else self.a


class SwitchAtFirstCompaction(_Static):
    """Static schedule: A until the first compaction, then B (the earlier naive policy's behaviour).

    Kept only as one point of the static frontier, not as a policy under study.
    """
    def __init__(self, a: str, b: str) -> None:
        self.a, self.b, self.name = a, b, f"switch-{a}>{b}@first-compaction"
    def reset(self): self.switched = False
    def choose(self, v):
        if v.segment_start and v.i > 0:
            self.switched = True
        return self.b if self.switched else self.a


class RecentLatency:
    """Baseline: each segment/turn on the provider with the lowest recent mean TTFT; cost-blind."""
    static = False

    def __init__(self, providers: Sequence[str], prior: dict[str, Prior], alpha: float = 0.2) -> None:
        self.providers, self.prior, self.alpha, self.name = list(providers), prior, alpha, "recent-latency"

    def reset(self):
        self.est = {p: self.prior[p].ttft for p in self.providers}
        self.cur: str | None = None

    def choose(self, v):
        if v.kind == "compaction" and self.cur:
            return self.cur
        self.cur = min(self.providers, key=self.est.__getitem__)
        return self.cur

    def observe(self, provider, ttft, spt, heavy, now):
        if not heavy:
            self.est[provider] += self.alpha * (ttft - self.est[provider])


@dataclass(frozen=True)
class Forecast:
    """Workload statistics learned from training traces only (means: the objective is an expectation)."""
    agent_output: float
    compaction_output: float
    warm_cached_frac: float
    growth: float  # prompt tokens added per agent turn within a segment

    @staticmethod
    def fit(traces: Sequence[Trace]) -> Forecast:
        agent = [r for t in traces for r in t.reqs if r.kind == "agent"]
        comp = [r for t in traces for r in t.reqs if r.kind == "compaction"]
        warm = [r.cached / r.prompt for t in traces for i, r in enumerate(t.reqs)
                if r.kind == "agent" and not r.first_post and i > 0 and r.prompt]
        growth = []
        for t in traces:
            ag = [r for r in t.reqs if r.kind == "agent"]
            growth += [b.prompt - a.prompt for a, b in zip(ag, ag[1:]) if not b.first_post and b.prompt > a.prompt]
        return Forecast(statistics.fmean(r.output for r in agent), statistics.fmean(r.output for r in comp),
                        statistics.fmean(warm), statistics.fmean(growth))


@dataclass(frozen=True)
class Prior:
    ttft: float  # mean TTFT on warm requests
    heavy_ttft: float  # mean TTFT on uncached-heavy requests
    spt: float  # mean decode seconds per token

    @staticmethod
    def fit(latency: dict[str, list[LatencySeq]]) -> dict[str, Prior]:
        out = {}
        for p, seqs in latency.items():
            flat = [s for q in seqs for s in q.samples]
            warm = [s.ttft for s in flat if not s.heavy] or [s.ttft for s in flat]
            heavy = [s.ttft for s in flat if s.heavy] or warm
            out[p] = Prior(statistics.fmean(warm), statistics.fmean(heavy), statistics.fmean(s.spt for s in flat))
        return out


class CompactionAwareRouter:
    """The compaction-aware policy, run offline.

    A thin adapter around routing_experiment.policy.CompactionAwareRouter, the
    same decision core the live gateway uses (see its docstring): decisions
    happen only at compactions; the compaction call is routed on its own, and
    the agent's provider is re-decided on the first request after it.
    """
    static = False

    def __init__(self, providers: Sequence[str], prices: dict[str, Prices], prior: dict[str, Prior],
                 fc: Forecast, threshold: int, lam: float, start: str, alpha: float = 0.2,
                 tau: float = 120.0, cold_cached: int = COLD_CACHED) -> None:
        self.core = RouterCore(providers, prices, prior, fc, threshold, lam, start, alpha=alpha, tau=tau,
                               cold_cached=cold_cached, heavy_uncached=HEAVY_UNCACHED)
        self.name = f"compaction-aware@{lam:g}"

    @property
    def lam(self) -> float:
        return self.core.lam

    @lam.setter
    def lam(self, value: float) -> None:
        self.core.lam = value

    def reset(self):
        self.core.reset()

    def observe(self, provider, ttft, spt, heavy, now):
        self.core.observe(provider, ttft, spt, heavy, now)

    def _resid(self, p, horizon_s):
        return self.core._resid(p, horizon_s)

    @property
    def now(self) -> float:
        return self.core.now

    @now.setter
    def now(self, value: float) -> None:
        self.core.now = value

    def choose(self, v: View) -> str:
        if v.kind == "compaction":
            return self.core.compaction_provider(v.prompt, v.now)[0]
        if v.segment_start and v.i > 0:  # first agent request after a compaction
            return self.core.segment_provider(v.prompt, v.now)[0]
        return self.core.seg


# ---------------------------------------------------------------- simulation

@dataclass(frozen=True)
class Result:
    cost: float
    time_s: float
    switches: int


def simulate(trace: Trace, policy: Policy, env: LatencyEnv, prices: dict[str, Prices], rng: random.Random,
             cold_cached: int = COLD_CACHED) -> Result:
    sample = env.draw(rng)
    policy.reset()
    cost = now = 0.0
    tool_gap = trace.tool_time_s / max(len(trace.reqs), 1)
    last_agent: str | None = None
    switches = 0
    for i, r in enumerate(trace.reqs):
        p = policy.choose(View(i, r.kind, r.prompt, i == 0 or r.first_post, last_agent, now))
        cached = r.cached
        if r.kind == "agent" and not r.first_post and i > 0 and p != last_agent:
            cached = min(r.cached, cold_cached)
        heavy = is_heavy(r, cached)
        ttft, decode = env.latency(p, sample(p, now), r, heavy)
        cost += request_cost(r, prices[p], cached)
        now += ttft + decode
        policy.observe(p, ttft, decode / r.output if r.output >= 50 else None, heavy, now)
        now += tool_gap
        if r.kind == "agent":
            switches += last_agent is not None and p != last_agent
            last_agent = p
    return Result(cost, now, switches)


# ---------------------------------------------------------------- evaluation

def lower_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Pareto part of the lower-left convex hull of (cost, time) points, by increasing cost."""
    pts = sorted(set(points))
    hull: list[tuple[float, float]] = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    out = [hull[0]]
    for p in hull[1:]:
        if p[1] < out[-1][1]:
            out.append(p)
    return out


def hull_time_at(hull: list[tuple[float, float]], cost: float) -> float | None:
    """Best static-mix time at this cost; None outside the hull's cost range."""
    if not hull[0][0] <= cost <= hull[-1][0]:
        return None
    for (x1, y1), (x2, y2) in zip(hull, hull[1:]):
        if x1 <= cost <= x2:
            return y1 + (y2 - y1) * (cost - x1) / (x2 - x1)
    return hull[0][1]


def hull_cost_at(hull: list[tuple[float, float]], time: float) -> float | None:
    """Cheapest static-mix cost reaching this time; None outside the hull's time range."""
    if not hull[-1][1] <= time <= hull[0][1]:
        return None
    for (x1, y1), (x2, y2) in zip(hull, hull[1:]):
        if y2 <= time <= y1:
            return x1 + (x2 - x1) * (y1 - time) / (y1 - y2)
    return hull[0][0]


def gains(hull, point: tuple[float, float]) -> dict:
    c, t = point
    hc, ht = hull_cost_at(hull, t), hull_time_at(hull, c)
    return {"cost_gain": None if hc is None else (hc - c) / hc,
            "time_gain": None if ht is None else (ht - t) / ht}


@dataclass
class Setup:
    providers: tuple[str, str]
    prices: dict[str, Prices]
    prior: dict[str, Prior]
    fc: Forecast
    env: LatencyEnv


def policies_for(trace: Trace, s: Setup, lams: Sequence[float], params: dict | None = None) -> list[Policy]:
    a, b = s.providers
    n = len(trace.reqs)
    fracs = [k / 20 for k in range(1, 20)]
    out: list[Policy] = [Fixed(a), Fixed(b), SwitchAtFirstCompaction(a, b), SwitchAtFirstCompaction(b, a)]
    out += [SwitchAt(a, b, f, n) for f in fracs] + [SwitchAt(b, a, f, n) for f in fracs]
    out.append(RecentLatency(s.providers, s.prior))
    # Start on the faster provider (lower prior latency for a typical agent turn).
    start = min(s.providers, key=lambda p: s.prior[p].ttft + s.fc.agent_output * s.prior[p].spt)
    out += [CompactionAwareRouter(s.providers, s.prices, s.prior, s.fc, trace.threshold, lam, start, **(params or {}))
            for lam in lams]
    return out


def run_eval(traces: Sequence[Trace], s: Setup, lams, replays: int, seed: str = "0",
             params: dict | None = None) -> dict[str, dict[str, tuple[float, float]]]:
    """Per trace: policy name -> (mean cost, mean time) over replays (common random numbers)."""
    out = {}
    for t in traces:
        pols = policies_for(t, s, lams, params)
        acc = {p.name: [0.0, 0.0] for p in pols}
        for j in range(replays):
            for p in pols:
                res = simulate(t, p, s.env, s.prices, random.Random(f"{seed}:{t.name}:{j}"))
                acc[p.name][0] += res.cost
                acc[p.name][1] += res.time_s
        out[t.name] = {k: (c / replays, tm / replays) for k, (c, tm) in acc.items()}
    return out


def aggregate(per_trace: dict[str, dict[str, tuple[float, float]]], ref: str,
              names: Sequence[str] | None = None) -> dict[str, tuple[float, float]]:
    """Mean over traces of cost and time normalized by the trace's `ref` policy (so long traces don't dominate)."""
    keys = names or next(iter(per_trace.values())).keys()
    out = {}
    for k in keys:
        cs = [v[k][0] / v[ref][0] for v in per_trace.values()]
        ts = [v[k][1] / v[ref][1] for v in per_trace.values()]
        out[k] = (statistics.fmean(cs), statistics.fmean(ts))
    return out


def is_static(name: str) -> bool:
    return name.startswith(("fixed-", "switch-"))


def frontier_report(per_trace, ref: str) -> dict:
    agg = aggregate(per_trace, ref)
    hull = lower_hull([v for k, v in agg.items() if is_static(k)])
    rows = {k: {"cost": v[0], "time": v[1], **gains(hull, v)} for k, v in agg.items()}
    return {"hull": hull, "rows": rows}


def bootstrap_gain(per_trace, ref: str, name: str, n: int = 1000, seed: int = 7) -> dict:
    """95% interval of the cost and time gains of `name`, resampling traces (tasks)."""
    rng = random.Random(seed)
    keys = list(per_trace)
    statics = [k for k in next(iter(per_trace.values())) if is_static(k)]
    cg, tg = [], []
    for _ in range(n):
        sample = {f"{i}": per_trace[rng.choice(keys)] for i in range(len(keys))}
        agg = aggregate(sample, ref, statics + [name])
        g = gains(lower_hull([agg[k] for k in statics]), agg[name])
        if g["cost_gain"] is not None:
            cg.append(g["cost_gain"])
        if g["time_gain"] is not None:
            tg.append(g["time_gain"])
    q = lambda xs: (sorted(xs)[int(0.025 * len(xs))], sorted(xs)[int(0.975 * len(xs)) - 1]) if len(xs) >= 40 else None
    return {"cost_gain_ci": q(cg), "time_gain_ci": q(tg), "defined_share": {"cost": len(cg) / n, "time": len(tg) / n}}


# ---------------------------------------------------------------- experiment

LAMS = [0.0] + [10 ** (-6 + 4 * k / 16) for k in range(17)]  # $/s, 1e-6 .. 1e-2
TAUS = (30.0, 120.0, 600.0)  # residual decay time constants tried on validation (s)
POLICY = "compaction-aware@"


def mean_gain(row: dict) -> float | None:
    g = [x for x in (row["cost_gain"], row["time_gain"]) if x is not None]
    return statistics.fmean(g) if g else None


def select_on_validation(report: dict) -> str | None:
    """The router's lambda with the best mean of its defined gains on validation."""
    scored = [(mean_gain(r), n) for n, r in report["rows"].items() if n.startswith(POLICY) and mean_gain(r) is not None]
    return max(scored)[1] if scored else None


def experiment(traces: Sequence[Trace], latency: dict[str, list[LatencySeq]], pair: tuple[str, str],
               replays: int, mode: str = "block", log=print) -> dict:
    train, val, test = split_traces(traces)
    prior_half, eval_half = latency_split({p: latency[p] for p in pair})
    for p in pair:
        if p not in prior_half or p not in eval_half:
            raise ValueError(f"not enough latency runs for {p} to split")
    fc = Forecast.fit(train)
    prior = Prior.fit(prior_half)
    val_setup = Setup(pair, PRICES, prior, fc, LatencyEnv(prior_half, mode))
    test_setup = Setup(pair, PRICES, prior, fc, LatencyEnv(eval_half, mode))
    ref = f"fixed-{pair[0]}"
    log(f"{pair}: train {len(train)} val {len(val)} test {len(test)} traces; {mode}")
    tuning = {}
    for tau in TAUS:
        rep = frontier_report(run_eval(val, val_setup, LAMS, replays, "val", {"tau": tau}), ref)
        name = select_on_validation(rep)
        tuning[tau] = (mean_gain(rep["rows"][name]) if name else -1.0, name, rep)
    tau = max(tuning, key=lambda k: tuning[k][0])
    _, chosen, val_rep = tuning[tau]
    log(f"  tuned tau={tau}, chose {chosen}")
    test_pt = run_eval(test, test_setup, LAMS, replays, "test", {"tau": tau})
    test_rep = frontier_report(test_pt, ref)
    boots = {name: bootstrap_gain(test_pt, ref, name) for name in (chosen, "recent-latency") if name}
    start = min(pair, key=lambda p: prior[p].ttft + fc.agent_output * prior[p].spt)
    return {"pair": pair, "mode": mode, "ref": ref, "tau": tau, "start": start, "chosen": chosen,
            "tuning": {str(k): v[0] for k, v in tuning.items()},
            "forecast": fc.__dict__, "prior": {p: v.__dict__ for p, v in prior.items()},
            "counts": {"train": len(train), "val": len(val), "test": len(test)},
            "validation": val_rep, "test": test_rep, "bootstrap": boots, "test_traces": [t.name for t in test]}


def render(results: list[dict], replays: int) -> str:
    pct = lambda x: "—" if x is None else f"{100 * x:+.1f}%"
    ci = lambda c: "—" if not c else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
    lines = ["# Offline simulation: compaction-aware routing vs the static frontier", "",
             f"Model-based estimates from recorded traces; {replays} replays per trace with common random numbers.",
             "The compaction-aware policy decides only at compactions: where to run the compaction call, and "
             "where the agent runs until the next compaction (cost + lambda x latency, using live latency).",
             "Cost and time are normalized per trace by the first provider of the pair (fixed) and averaged.",
             "Gains are against the lower convex hull of static policies (fixed, switch-at-k both ways, switch at "
             "the first compaction, and run-level mixes of them): cost gain at matched time, time gain at matched "
             "cost. Positive = better than any static mix; — = outside the hull's range.", ""]
    for r in results:
        a, b = r["pair"]
        rows = r["test"]["rows"]
        lines += [f"## {a} vs {b} ({r['mode']} latency)", "",
                  f"Traces train/val/test: {r['counts']['train']}/{r['counts']['val']}/{r['counts']['test']}. "
                  f"Starts on {r['start']}. Chosen on validation: tau={r['tau']:g} s, {r['chosen']}.", "",
                  "| policy | test cost | test time | cost gain | time gain | cost gain 95% CI | time gain 95% CI |",
                  "|---|---|---|---|---|---|---|"]
        for key in (f"fixed-{a}", f"fixed-{b}"):
            lines.append(f"| {key} | {rows[key]['cost']:.3f} | {rows[key]['time']:.3f} | static | static | | |")
        for name, bt in r["bootstrap"].items():
            row = rows[name]
            lines.append(f"| {name} | {row['cost']:.3f} | {row['time']:.3f} | {pct(row['cost_gain'])} | "
                         f"{pct(row['time_gain'])} | {ci(bt['cost_gain_ci'])} | {ci(bt['time_gain_ci'])} |")
        sweep = [(float(k.split("@")[1]), x) for k, x in rows.items() if k.startswith(POLICY)]
        lines += ["", "Lambda sweep on test (descriptive; the row above was chosen on validation):", "",
                  "| lambda ($/s) | cost | time | cost gain | time gain |", "|---|---|---|---|---|"]
        for lam, x in sorted(sweep):
            lines.append(f"| {lam:g} | {x['cost']:.3f} | {x['time']:.3f} | {pct(x['cost_gain'])} | {pct(x['time_gain'])} |")
        lines.append("")
    lines += ["## Assumptions", "", "See the module docstring of routing_experiment/simulate.py. Key ones: the "
              "request sequence does not depend on routing; returning to a provider is cold; providers' latency "
              "histories are independent (no contemporaneous logs); prices from the feasibility-12 snapshot; the "
              "compaction trigger is each run's configured window minus reserve.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- live config export

ENDPOINT_TAGS = {"morph": "morph/fp8", "deepinfra": "deepinfra/fp8/flex", "crusoe": "crusoe/fp8",
                 "makora": "makora/fp8"}


def tokens_per_byte(roots: Iterable[Path]) -> float:
    """Pooled billed prompt tokens / serialized prompt bytes over every journal (gateway's estimator)."""
    tokens = size = 0
    for root in roots:
        for journal in root.rglob("journals/gateway.jsonl"):
            started = {}
            for line in journal.read_text().splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("event") == "request_started" and e.get("prompt_bytes"):
                    started[e["request_id"]] = e["prompt_bytes"]
                elif e.get("event") == "request_finished" and e.get("prompt_tokens") and e.get("request_id") in started:
                    tokens += e["prompt_tokens"]
                    size += started[e["request_id"]]
    if not size:
        raise ValueError("no journals with prompt_bytes and prompt_tokens")
    return tokens / size


def router_config(traces: Sequence[Trace], latency: dict[str, list[LatencySeq]], pair: tuple[str, str],
                  model: str, lam: float, tau: float, threshold: int, tpb: float, source: str) -> dict:
    """A compaction_aware_router/v1 config for the live gateway.

    Forecast from the training traces (as in the simulation); latency priors
    from all recorded runs of the two providers (live use, nothing held out).
    """
    train, _, _ = split_traces(traces)
    fc = Forecast.fit(train)
    prior = Prior.fit({p: latency[p] for p in pair})
    start = min(pair, key=lambda p: prior[p].ttft + fc.agent_output * prior[p].spt)
    tag = ENDPOINT_TAGS.__getitem__
    return {
        "schema": "compaction_aware_router/v1", "model": model, "source": source,
        "providers": [tag(p) for p in pair], "start_provider": tag(start),
        "lambda_usd_per_s": lam, "tau_s": tau, "alpha": 0.2, "threshold_tokens": threshold,
        "cold_cached_tokens": COLD_CACHED, "heavy_uncached_tokens": HEAVY_UNCACHED, "tokens_per_byte": tpb,
        "forecast": fc.__dict__,
        "prices": {tag(p): PRICES[p].__dict__ for p in pair},
        "priors": {tag(p): prior[p].__dict__ for p in pair},
    }


def chosen_settings(sim_json: Path, pair: tuple[str, str], mode: str = "block") -> tuple[float, float]:
    """(lambda, tau) chosen on validation for this pair in a simulate.json."""
    for r in json.loads(sim_json.read_text()):
        if tuple(r["pair"]) == pair and r["mode"] == mode and r["chosen"]:
            return float(r["chosen"].split("@")[1]), float(r["tau"])
    raise ValueError(f"no validated choice for {pair} ({mode}) in {sim_json}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--roots", type=Path, nargs="+", required=True, help="results folders to load runs from")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--pairs", nargs="+", default=["morph,deepinfra", "crusoe,deepinfra"])
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--modes", nargs="+", default=["block", "iid"])
    ap.add_argument("--export-config", type=Path, help="write a live gateway router config instead of simulating")
    ap.add_argument("--from-simulation", type=Path, help="simulate.json whose validated lambda/tau to export")
    ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017")
    ap.add_argument("--threshold", type=int, default=32768 - 4500, help="context window - reserve tokens")
    args = ap.parse_args(argv)
    runs = load_runs(args.roots)
    traces, latency = build_traces(runs), build_latency(runs)
    if args.export_config:
        if not args.from_simulation or len(args.pairs) != 1:
            ap.error("--export-config needs --from-simulation and exactly one --pairs entry")
        pair = tuple(args.pairs[0].split(","))
        lam, tau = chosen_settings(args.from_simulation, pair)
        cfg = router_config(traces, latency, pair, args.model, lam, tau, args.threshold,
                            tokens_per_byte(args.roots), str(args.from_simulation))
        args.export_config.parent.mkdir(parents=True, exist_ok=True)
        args.export_config.write_text(json.dumps(cfg, indent=2) + "\n")
        print(json.dumps(cfg, indent=2))
        return 0
    results = [experiment(traces, latency, tuple(pair.split(",")), args.replays, mode)
               for pair in args.pairs for mode in args.modes]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "simulate.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    (args.output_dir / "report.md").write_text(render(results, args.replays))
    print(render(results, args.replays))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
