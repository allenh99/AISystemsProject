import json
import tempfile
import unittest
from pathlib import Path

from routing_experiment import strategy_analysis as sa


def call(kind, prompt, cached, out, t):
    return {"kind": kind, "prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": out,
            "response_time_s": t, "status": "completed"}


class AdvantageTest(unittest.TestCase):
    def test_advantage_matches_formula_and_is_zero_without_compaction_calls(self):
        regime = {"agent": (3.0, 100.0), "compaction": (1.0, 200.0)}
        agent = call("agent", 10_000, 9_000, 200, 1.0)
        comp = call("compaction", 8_000, 0, 3_000, 15.0)
        run = {"calls": [agent, agent, comp]}
        C_F = 2 * sa.price(agent, "morph/fp8") + sa.price(comp, "morph/fp8")
        C_S = 2 * sa.price(agent, "deepinfra/fp8/flex") + sa.price(comp, "deepinfra/fp8/flex")
        c_F, c_S = sa.price(comp, "morph/fp8"), sa.price(comp, "deepinfra/fp8/flex")
        t_agent_S, t_comp_S = 3.0 + 200 / 100, 1.0 + 3000 / 200
        T_F, T_S = 17.0, 2 * t_agent_S + t_comp_S
        expected = (c_F - c_S) / (C_F - C_S) - (t_comp_S - 15.0) / (T_S - T_F)
        self.assertAlmostEqual(sa.advantage([run], "morph/fp8", "deepinfra/fp8/flex", regime), expected)
        self.assertEqual(sa.advantage([{"calls": [agent, agent]}], "morph/fp8", "deepinfra/fp8/flex", regime), 0.0)

    def test_load_runs_reads_strategy_and_post_compaction_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "r1" / "django__django-1" / "ledger"
            (folder / "journals").mkdir(parents=True)
            (folder / "summary.json").write_text(json.dumps({
                "error": None, "grade": {"resolved": True}, "agent": {"compactions_failed": 1},
                "compaction_strategy": {"name": "ledger-code"}, "config": {"gateway_provider": "morph/fp8"}}))
            rows = [{"event": "request_finished", **call("agent", 100, 0, 10, 1.0), "inline_cost_usd": 0.002},
                    {"event": "request_finished", **call("compaction", 90, 0, 50, 2.0), "inline_cost_usd": 0.001},
                    {"event": "request_finished", **call("agent", 60, 30, 10, 1.0), "inline_cost_usd": 0.001,
                     "first_post_compaction": True}]
            (folder / "journals" / "gateway.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            runs = sa.load_runs(Path(tmp))
            stats = sa.per_strategy(runs)["ledger-code"]
        self.assertEqual(runs[0]["repeat"], "r1")
        self.assertEqual(stats["compaction_share_of_cost"], 0.25)
        self.assertEqual(stats["summary_tokens_median"], 50)
        self.assertEqual(stats["post_compaction_cached_frac_median"], 0.5)
        self.assertEqual(stats["compactions_failed"], 1)


if __name__ == "__main__":
    unittest.main()
