import unittest

from routing_experiment.pair_frontier import Endpoint, Workload, assignment, evaluate_pair

W = Workload("w", agent_n=100, agent_uncached=100_000, agent_cached=900_000, agent_out=20_000,
             comp_n=5, comp_in=50_000, comp_out=10_000)


class PairFrontierTest(unittest.TestCase):
    def test_mixes_sum_to_the_statics(self):
        a = Endpoint("a", "fp8", 0.06, 0.005, 0.5, 0.5, 200)
        b = Endpoint("b", "fp8", 0.08, 0.002, 0.2, 3.0, 80)
        m1, m2 = assignment(W, a, b), assignment(W, b, a)
        sa, sb = assignment(W, a, a), assignment(W, b, b)
        self.assertAlmostEqual(m1[0] + m2[0], sa[0] + sb[0])
        self.assertAlmostEqual(m1[1] + m2[1], sa[1] + sb[1])

    def test_advantage_is_compaction_share_of_time_saving_minus_share_of_extra_cost(self):
        # Moving only the compaction calls captures their share of each difference, so the
        # mix sits on the line exactly when those two shares are equal.
        from routing_experiment.pair_frontier import part_cost, part_time
        a = Endpoint("a", "fp8", 0.1, 0.01, 0.5, 2.0, 50)
        b = Endpoint("b", "fp8", 0.2, 0.02, 1.0, 1.0, 100)
        dc = part_cost(b, W.comp_in, 0, W.comp_out) - part_cost(a, W.comp_in, 0, W.comp_out)
        dt = part_time(a, W.comp_n, W.comp_out) - part_time(b, W.comp_n, W.comp_out)
        sa, sb = assignment(W, a, a), assignment(W, b, b)
        share = dt / (sa[1] - sb[1]) - dc / (sb[0] - sa[0])
        self.assertAlmostEqual(evaluate_pair(W, a, b)["advantage"], abs(share))

    def test_compaction_specialist_gets_positive_advantage(self):
        # b is cheap on output (what compaction calls buy) and slow only on TTFT (what agent requests pay).
        a = Endpoint("a", "fp8", 0.1, 0.005, 1.0, 0.3, 100)
        b = Endpoint("b", "fp8", 0.1, 0.005, 0.2, 4.0, 100)
        r = evaluate_pair(W, a, b)
        self.assertEqual((r["agent"], r["compaction"]), ("a", "b"))
        self.assertGreater(r["advantage"], 0.25)

    def test_dominated_pair_has_no_trade_off(self):
        a = Endpoint("a", "fp8", 0.1, 0.005, 0.5, 0.5, 200)
        b = Endpoint("b", "fp8", 0.2, 0.01, 1.0, 1.0, 100)
        self.assertIsNone(evaluate_pair(W, a, b)["advantage"])


if __name__ == "__main__":
    unittest.main()
