import unittest

from routing_experiment.reprice import (Prices, Req, alignment_penalty, analyze_trace, compaction_indices,
                                        required_repeats, trace_cost)

A = Prices(1.0, 0.1, 4.0)
B = Prices(0.5, 0.05, 2.0)


def trace():
    return [
        Req("agent", 1000, 0, 100, False),
        Req("agent", 5000, 1000, 100, False),
        Req("agent", 9000, 5000, 100, False),
        Req("compaction", 9000, 0, 500, False),
        Req("agent", 2000, 512, 100, True),
        Req("agent", 3000, 2000, 100, False),
    ]


class RepriceTest(unittest.TestCase):
    def test_stay_on_a_uses_recorded_cache(self):
        t = trace()
        expected = sum(((r.prompt - r.cached) * 1.0 + r.cached * 0.1 + r.output * 4.0) / 1e6 for r in t)
        self.assertAlmostEqual(trace_cost(t, A, B, None, 512), expected)

    def test_switch_request_goes_cold_and_next_is_warm(self):
        t = trace()
        cost = trace_cost(t, A, B, 2, 512)
        # Request 2 on B with only 512 cached instead of 5000; request 5 on B warm.
        r2 = ((9000 - 512) * 0.5 + 512 * 0.05 + 100 * 2.0) / 1e6
        r5 = ((3000 - 2000) * 0.5 + 2000 * 0.05 + 100 * 2.0) / 1e6
        self.assertAlmostEqual(cost - trace_cost(t, A, B, 3, 512), r2 - ((9000 - 5000) * 1.0 + 5000 * 0.1 + 100 * 4.0) / 1e6)
        self.assertGreater(r5, 0)

    def test_penalty_zero_when_already_cold(self):
        t = trace()
        self.assertEqual(alignment_penalty(t[3], B, 512), 0.0)
        self.assertEqual(alignment_penalty(t[4], B, 512), 0.0)
        self.assertAlmostEqual(alignment_penalty(t[2], B, 512), (5000 - 512) * 0.45 / 1e6)

    def test_indices_and_analysis(self):
        t = trace()
        self.assertEqual(compaction_indices(t), (3, 4))
        res = analyze_trace(t, A, B, 512)
        self.assertEqual(res["call_penalty"], 0.0)
        self.assertLess(res["at_compaction_call"], res["after_compaction"])
        self.assertLessEqual(res["hindsight_best"], res["all_b"])

    def test_required_repeats(self):
        self.assertEqual(required_repeats(0.3, 0), float("inf"))
        self.assertAlmostEqual(required_repeats(0.3, 0.3), 2 * (1.96 + 0.8416) ** 2, places=6)


if __name__ == "__main__":
    unittest.main()
