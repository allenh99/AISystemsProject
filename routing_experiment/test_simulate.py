import random
import unittest

from routing_experiment.simulate import (PRICES, CompactionAwareRouter, Fixed, Forecast, LatencyEnv, LatencySample, LatencySeq,
                                         Prior, Req, SwitchAt, Trace, View, gains, hull_cost_at, hull_time_at, latency_split,
                                         lower_hull, request_cost, simulate, split_traces)


def seq(name, ttft, spt, n=50, step=1.0):
    return LatencySeq(name, tuple(LatencySample(ttft, spt, False) for _ in range(n)),
                      tuple(i * step for i in range(n)), n * step)


def trace(n_seg=3, per_seg=10, name="results/x/a"):
    reqs = []
    for s in range(n_seg):
        for k in range(per_seg):
            reqs.append(Req("agent", 3000 + 1000 * k, 0 if k == 0 else 2500 + 900 * k, 100, s > 0 and k == 0))
        if s < n_seg - 1:
            reqs.append(Req("compaction", 9000, 0, 1500, False))
    return Trace(name, "results", "morph", tuple(reqs), 10.0, 12000)


ENV = {"morph": [seq("m1", 0.5, 0.003), seq("m2", 0.7, 0.003)],
       "deepinfra": [seq("d1", 4.0, 0.008), seq("d2", 6.0, 0.008)]}


def setup_policy(lam, start="morph", **kw):
    t = trace()
    fc = Forecast(100, 1500, 0.85, 1000)
    return t, CompactionAwareRouter(("morph", "deepinfra"), PRICES, Prior.fit(ENV), fc, t.threshold, lam, start, **kw)


class CostModelTest(unittest.TestCase):
    def test_fixed_policy_charges_recorded_cache(self):
        t = trace()
        res = simulate(t, Fixed("morph"), LatencyEnv(ENV), PRICES, random.Random(1))
        expect = sum(request_cost(r, PRICES["morph"], r.cached) for r in t.reqs)
        self.assertAlmostEqual(res.cost, expect)
        self.assertEqual(res.switches, 0)

    def test_mid_segment_switch_is_cold_but_boundary_switch_is_not(self):
        t = trace()
        env = LatencyEnv(ENV)
        mid = simulate(t, SwitchAt("morph", "deepinfra", 5 / len(t.reqs), len(t.reqs)), env, PRICES, random.Random(1))
        k = 5
        warm = sum(request_cost(r, PRICES["morph" if i < k else "deepinfra"], r.cached) for i, r in enumerate(t.reqs))
        r = t.reqs[k]
        penalty = (r.cached - 512) * (PRICES["deepinfra"].input - PRICES["deepinfra"].cached) / 1e6
        self.assertAlmostEqual(mid.cost, warm + penalty)
        b = next(i for i, r in enumerate(t.reqs) if r.first_post)
        at_boundary = simulate(t, SwitchAt("morph", "deepinfra", b / len(t.reqs), len(t.reqs)), env, PRICES,
                               random.Random(1))
        self.assertAlmostEqual(at_boundary.cost, sum(
            request_cost(r, PRICES["morph" if i < b else "deepinfra"], r.cached) for i, r in enumerate(t.reqs)))


class LatencyEnvTest(unittest.TestCase):
    def test_block_env_follows_wall_clock_for_idle_providers(self):
        s = LatencySeq("x", (LatencySample(1, 0, False), LatencySample(9, 0, False)), (0.0, 10.0), 20.0)
        self.assertEqual(s.at(5).ttft, 1)
        self.assertEqual(s.at(15).ttft, 9)
        self.assertEqual(s.at(25).ttft, 1)  # wraps

    def test_latency_split_is_disjoint_and_complete(self):
        prior, ev = latency_split(ENV)
        for p in ENV:
            names = [q.name for q in prior.get(p, [])] + [q.name for q in ev.get(p, [])]
            self.assertEqual(sorted(names), sorted(q.name for q in ENV[p]))


class CompactionAwareRouterTest(unittest.TestCase):
    def agent_providers(self, t, pol, env):
        """(index, provider) of every agent request, recorded via a wrapper."""
        seen = []
        class Spy:
            name = pol.name
            def reset(self): pol.reset()
            def observe(self, *a): pol.observe(*a)
            def choose(self, v):
                p = pol.choose(v)
                if v.kind == "agent":
                    seen.append((v.i, p))
                return p
        simulate(t, Spy(), env, PRICES, random.Random(3))
        return seen

    def test_switches_only_right_after_compactions(self):
        t, pol = setup_policy(0.0)  # cost only: leaves the (expensive-to-wait-on) start at the first chance
        seen = self.agent_providers(t, pol, LatencyEnv(ENV))
        boundaries = {i for i, r in enumerate(t.reqs) if r.first_post}
        changes = [i for (i, p), (_, q) in zip(seen[1:], seen) if p != q]
        self.assertTrue(changes)
        self.assertTrue(set(changes) <= boundaries)
        self.assertEqual(seen[0][1], "morph")  # always starts on the start provider

    def test_congestion_mid_segment_does_not_trigger_a_switch(self):
        slow = {"morph": [seq("m", 60.0, 0.003)], "deepinfra": [seq("d", 0.5, 0.003)]}
        t, pol = setup_policy(1.0)
        seen = self.agent_providers(t, pol, LatencyEnv(slow))
        first_post = min(i for i, r in enumerate(t.reqs) if r.first_post)
        self.assertTrue(all(p == "morph" for i, p in seen if i < first_post))
        self.assertTrue(all(p == "deepinfra" for i, p in seen if i >= first_post))  # moves at the compaction

    def test_lambda_extremes(self):
        t, cheap = setup_policy(0.0)
        t, fast = setup_policy(1.0)
        env = LatencyEnv(ENV)
        rf = simulate(t, fast, env, PRICES, random.Random(3))
        self.assertAlmostEqual(rf.time_s, simulate(t, Fixed("morph"), env, PRICES, random.Random(3)).time_s)
        r0 = simulate(t, cheap, env, PRICES, random.Random(3))
        self.assertLess(r0.cost, rf.cost)

    def test_compaction_call_routed_without_moving_agent(self):
        t, pol = setup_policy(1.0)
        pol.reset()
        self.assertEqual(pol.choose(View(0, "agent", 3000, True, None, 0.0)), "morph")
        pol.lam = 0.0
        self.assertEqual(pol.choose(View(10, "compaction", 9000, False, "morph", 50.0)), "deepinfra")
        pol.lam = 1.0
        self.assertEqual(pol.choose(View(9, "agent", 11000, False, "morph", 45.0)), "morph")

    def test_residual_decays_toward_prior(self):
        t, pol = setup_policy(1e-4, tau=10.0)
        pol.reset()
        pol.observe("morph", 10.0, None, False, now=0.0)
        pol.now = 0.0
        early = pol._resid("morph", 0)[0]
        pol.now = 100.0
        self.assertGreater(early, 1.0)
        self.assertLess(pol._resid("morph", 0)[0], early * 0.01)


class HullTest(unittest.TestCase):
    def test_gains_against_hull(self):
        hull = lower_hull([(1.0, 1.0), (0.5, 3.0), (0.8, 2.5), (0.75, 1.5)])
        self.assertNotIn((0.8, 2.5), hull)  # dominated
        self.assertAlmostEqual(hull_time_at(hull, 0.75), 1.5)
        self.assertAlmostEqual(hull_cost_at(hull, 1.5), 0.75)
        self.assertAlmostEqual(gains(hull, (0.75, 1.5))["time_gain"], 0.0)
        g = gains(hull, (0.7, 1.5))
        self.assertGreater(g["cost_gain"], 0)
        self.assertGreater(g["time_gain"], 0)
        self.assertIsNone(gains(hull, (0.4, 4.0))["time_gain"])


class SplitTest(unittest.TestCase):
    def test_blocks_do_not_overlap(self):
        names = ["results/grid-01/jobs/x", "results/comparison-02/a/b", "results/calibration-04/a"]
        tr, va, te = split_traces([trace(name=n) for n in names])
        self.assertEqual([t.name for t in te], [names[0]])
        self.assertEqual([t.name for t in va], [names[1]])
        self.assertEqual([t.name for t in tr], [names[2]])


if __name__ == "__main__":
    unittest.main()
