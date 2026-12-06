"""Offline checks for the strategy x model compaction matrix.

Unit tests need only the standard library. Tests marked "compactbench" need the
optional compactbench==0.3.0 package. The end-to-end test also needs a real Pi
binary: set PI_BIN_FOR_TESTS=/path/to/pi. It drives real Pi compaction against
routing_experiment.mock_llm_server, so it makes no network or billable calls.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from routing_experiment.compaction_matrix import (
    DEFAULT_CASES_DIR,
    STRATEGIES,
    ModelRef,
    Price,
    chunk_turns,
    cycle_prompt,
)

HAS_COMPACTBENCH = importlib.util.find_spec("compactbench") is not None
PI_BIN = os.environ.get("PI_BIN_FOR_TESTS")


class Turn:
    def __init__(self, i: int, content: str, role: str = "user") -> None:
        self.id, self.content, self.role, self.name, self.tags = i, content, role, None, ["critical"]


class UnitTests(unittest.TestCase):
    def test_model_ref_keeps_slashes_in_model_id(self) -> None:
        ref = ModelRef.parse("openrouter/anthropic/claude-haiku-5.5")
        self.assertEqual((ref.provider, ref.model_id), ("openrouter", "anthropic/claude-haiku-5.5"))
        with self.assertRaises(ValueError):
            ModelRef.parse("no-provider")

    def test_every_extension_strategy_file_exists(self) -> None:
        for strategy in STRATEGIES.values():
            path = strategy.extension_path()
            if path is not None:
                self.assertTrue(path.is_file(), path)
        self.assertFalse(STRATEGIES["extractive"].llm_summary)
        self.assertTrue(STRATEGIES["cross-model"].needs_compactor_env)

    def test_chunking_splits_at_turn_boundaries(self) -> None:
        turns = [Turn(i, "x" * 400) for i in range(10)]  # ~104 tokens each
        chunks = chunk_turns(turns, 250)
        self.assertEqual([t.id for c in chunks for t in c], list(range(10)))
        self.assertTrue(all(1 <= len(c) <= 3 for c in chunks))

    def test_prompt_quotes_turns_without_tags(self) -> None:
        prompt = cycle_prompt([Turn(3, "Never skip review.")], first=True)
        self.assertIn("[USER 3] Never skip review.", prompt)
        self.assertNotIn("critical", prompt)
        self.assertIn("continues", cycle_prompt([Turn(4, "x")], first=False))

    def test_price_lookup(self) -> None:
        snap = {"data": [{"id": "a/b", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}
        self.assertEqual(str(Price.from_snapshot(snap, "a/b").completion), "0.000002")
        with self.assertRaises(KeyError):
            Price.from_snapshot(snap, "missing")


@unittest.skipUnless(HAS_COMPACTBENCH, "needs compactbench==0.3.0")
class CompactBenchTests(unittest.TestCase):
    def test_bundled_cases_load_and_estimate(self) -> None:
        from routing_experiment.compaction_matrix import estimate_case, load_cases

        cases = load_cases(DEFAULT_CASES_DIR, 100)
        self.assertEqual(len(cases), 8)
        self.assertEqual({len(c.cycles) for c in cases}, {4})
        zero = Price(prompt=0, completion=0)  # type: ignore[arg-type]
        default = estimate_case(cases[0], STRATEGIES["pi-default"], zero, zero, [zero, zero], 900, 1.0, None)
        ledger = estimate_case(cases[0], STRATEGIES["ledger"], zero, zero, [zero, zero], 900, 1.0, None)
        self.assertEqual(default.calls - ledger.calls, 4)  # built-in makes 2 summary calls per cycle


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(HAS_COMPACTBENCH and PI_BIN, "needs compactbench and PI_BIN_FOR_TESTS")
class EndToEndMockTests(unittest.TestCase):
    def test_every_strategy_compacts_and_both_readers_score(self) -> None:
        from routing_experiment.compaction_matrix import load_cases, run_case_strategy
        from routing_experiment.mock_llm_server import serve

        with tempfile.TemporaryDirectory() as tmp:
            port = _free_port()
            log = Path(tmp) / "mock.log"
            server = serve(port, log)
            agent_dir = Path(tmp) / "agent"
            agent_dir.mkdir()
            (agent_dir / "models.json").write_text(json.dumps({"providers": {"mock": {
                "baseUrl": f"http://127.0.0.1:{port}/v1", "api": "openai-completions", "apiKey": "mock",
                "models": [{"id": m, "contextWindow": 128000, "maxTokens": 8192,
                            "cost": {"input": 1, "output": 2, "cacheRead": 0.1, "cacheWrite": 1}}
                           for m in ("mock-a", "mock-b")]}}}))
            case = load_cases(DEFAULT_CASES_DIR, 1)[0]
            readers = [ModelRef("mock", "mock-a"), ModelRef("mock", "mock-b")]
            try:
                with mock.patch.dict(os.environ, {"PI_CODING_AGENT_DIR": str(agent_dir)}):
                    for name, strategy in STRATEGIES.items():
                        before = log.read_text().count("\n") if log.exists() else 0
                        row = run_case_strategy(case, strategy, ModelRef("mock", "mock-a"), readers,
                                                PI_BIN, 120, 2, "mock/mock-b")
                        self.assertEqual(len(row["cycles"]), 2, name)
                        for cycle in row["cycles"]:
                            self.assertEqual([r["reader_model"] for r in cycle["reads"]], ["mock/mock-a", "mock/mock-b"])
                            self.assertTrue(all(r["failed_batches"] == 0 for r in cycle["reads"]), name)
                        calls = [json.loads(l) for l in log.read_text().splitlines()[before:]]
                        summarizers = {c["model"] for c in calls if c["kind"] == "summary"}
                        expected = set() if not strategy.llm_summary else (
                            {"mock-b"} if strategy.needs_compactor_env else {"mock-a"})
                        self.assertEqual(summarizers, expected, name)
                        self.assertEqual({c["model"] for c in calls if c["kind"] == "probe"}, {"mock-a", "mock-b"})
            finally:
                server.shutdown()
                server.server_close()


@unittest.skipUnless(HAS_COMPACTBENCH and PI_BIN, "needs compactbench and PI_BIN_FOR_TESTS")
class GatewayModeTests(unittest.TestCase):
    """Billable mode offline: every Pi process behind its own gateway, forwarding to the mock."""

    def _launcher(self, tmp: Path, port: int, cap: str, bound: str = "0.01"):
        from decimal import Decimal
        from routing_experiment.compaction_matrix import GatewayLauncher
        return GatewayLauncher(tmp / "raw", PI_BIN, ModelRef("openrouter", "mock-a"), "morph/fp8", Decimal(cap),
                               "mock-openrouter-key", bound=Decimal(bound),
                               openrouter_base_url=f"http://127.0.0.1:{port}/v1")

    def test_strategies_run_through_gateway_with_tagged_summaries_and_billed_costs(self) -> None:
        from decimal import Decimal
        from routing_experiment.compaction_matrix import load_cases, run_case_strategy
        from routing_experiment.mock_llm_server import MOCK_COST_PER_REQUEST, serve

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            port = _free_port()
            log = tmp / "mock.log"
            server = serve(port, log)
            case = load_cases(DEFAULT_CASES_DIR, 1)[0]
            launcher = self._launcher(tmp, port, "1.00")
            try:
                rows = {}
                for name in ("pi-default", "ledger-code", "extractive"):
                    before = log.read_text().count("\n") if log.exists() else 0
                    rows[name] = run_case_strategy(case, STRATEGIES[name], ModelRef("openrouter", "mock-a"),
                                                   [ModelRef("openrouter", "mock-a")], PI_BIN, 120, 2, None,
                                                   launcher=launcher)
                    calls = [json.loads(l) for l in log.read_text().splitlines()[before:]]
                    billed = rows[name]["billed"]
                    self.assertEqual({c["provider"] for c in calls}, {"morph/fp8"}, name)  # every call pinned
                    self.assertEqual(Decimal(billed["total_usd"]), Decimal(str(MOCK_COST_PER_REQUEST)) * len(calls))
                    self.assertEqual(billed["failed_requests"], 0, name)
                    summaries = sum(c["kind"] == "summary" for c in calls)
                    # Summary calls (Pi's own or the strategy's) reached the gateway tagged as compactions.
                    self.assertEqual(billed["compaction_calls"], summaries, name)
                    self.assertGreater(Decimal(billed["reader_usd"]), 0)
                    for cycle in rows[name]["cycles"]:
                        self.assertTrue(all(r["failed_batches"] == 0 for r in cycle["reads"]), name)
                        self.assertIsNone(cycle["compaction_cost_usd"])  # Pi's zero-price estimate is not reported
                self.assertGreaterEqual(rows["ledger-code"]["billed"]["compaction_calls"], 2)
                self.assertEqual(rows["extractive"]["billed"]["compaction_calls"], 0)
                self.assertEqual(Decimal(rows["extractive"]["billed"]["compactor_compaction_usd"]), 0)
                self.assertIsNotNone(rows["ledger-code"]["extension_sha256"])
            finally:
                server.shutdown()
                server.server_close()

    def test_total_cap_stops_the_matrix_and_is_never_exceeded(self) -> None:
        from decimal import Decimal
        from routing_experiment.compaction_matrix import BudgetExhausted, load_cases, run_case_strategy
        from routing_experiment.mock_llm_server import serve

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            port = _free_port()
            server = serve(port, tmp / "mock.log")
            case = load_cases(DEFAULT_CASES_DIR, 1)[0]
            # $0.0001 per mock request, bound $0.0001: the cap funds only a handful of requests.
            launcher = self._launcher(tmp, port, "0.0008", bound="0.0001")
            try:
                for _ in range(3):
                    try:
                        run_case_strategy(case, STRATEGIES["pi-default"], ModelRef("openrouter", "mock-a"),
                                          [ModelRef("openrouter", "mock-a")], PI_BIN, 60, 2, None, launcher=launcher)
                    except BudgetExhausted:
                        break
                    except Exception:
                        pass  # a process refused mid-run by the cap
                self.assertTrue(launcher.exhausted)
                self.assertLessEqual(launcher.spent(), Decimal("0.0008"))
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
