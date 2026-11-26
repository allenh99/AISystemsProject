"""Focused offline checks for the experiment skeleton."""

from __future__ import annotations

import unittest
from decimal import Decimal
from typing import Any, Mapping, Sequence
from unittest.mock import Mock, patch

from routing_experiment import (
    Candidate,
    ExperimentRunner,
    Generation,
    RemainingTokens,
    RequestStep,
    Scenario,
    TokenPrices,
    calculate_baseline,
    calculate_cache_boundary,
    choose_after_compaction,
)
from routing_experiment.__main__ import _run_dict
from routing_experiment.openrouter import OpenRouterClient, OpenRouterTransport


class FakeTransport:
    def __init__(self, missing_cost: bool = False) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.missing_cost = missing_cost

    def generate(
        self,
        candidate: Candidate,
        messages: Sequence[Mapping[str, Any]],
        session_id: str,
        options: Mapping[str, Any],
    ) -> Generation:
        self.calls.append((candidate.label, messages[0]["content"], session_id))
        cost = None if self.missing_cost else Decimal("0.02" if candidate.label == "A" else "0.01")
        return Generation(
            generation_id=f"g{len(self.calls)}",
            actual_model=candidate.model_id,
            actual_provider=candidate.provider_slug,
            cost_usd=cost,
            prompt_tokens=100,
            completion_tokens=10,
            cached_tokens=40,
            cache_write_tokens=0,
            response_time_s=1.0,
            response_text="private answer",
        )


def scenario() -> Scenario:
    return Scenario(
        "task",
        (
            RequestStep("pre_compaction", ({"role": "system", "content": "stable"},)),
            RequestStep("post_compaction", ({"role": "system", "content": "stable"},)),
        ),
    )


class ExperimentTests(unittest.TestCase):
    def test_metadata_lookup_retries_then_returns_reported_charge(self) -> None:
        client = OpenRouterClient("test-key", metadata_attempts=3, metadata_delay_s=0.25)
        metadata = {"total_cost": 0, "provider_name": "Provider A"}
        client._json_request = Mock(side_effect=[RuntimeError("not ready"), {"data": None}, {"data": metadata}])
        with patch("routing_experiment.openrouter.time.sleep") as sleep:
            self.assertEqual(client.generation_metadata("gen-one"), metadata)
        self.assertEqual(client._json_request.call_count, 3)
        self.assertEqual([call.args for call in sleep.call_args_list], [(0.25,), (0.25,)])
        self.assertTrue(all(call.args == ("https://openrouter.ai/api/v1/generation?id=gen-one",)
                            for call in client._json_request.call_args_list))

    def test_exhausted_metadata_lookup_preserves_unknown_cost(self) -> None:
        client = OpenRouterClient("test-key", metadata_attempts=2)
        client._json_request = Mock(side_effect=RuntimeError("unavailable"))
        with patch("routing_experiment.openrouter.time.sleep") as sleep:
            self.assertEqual(client.generation_metadata("gen-one"), {})
        self.assertEqual(client._json_request.call_count, 2)
        sleep.assert_called_once_with(0.5)

    def test_baseline_counts_every_step_and_keeps_unknown_cost_unknown(self) -> None:
        candidate = Candidate("A", "vendor/model-a")
        runs = ExperimentRunner(FakeTransport()).run_baseline(candidate, [scenario()], 2)
        baseline = calculate_baseline(runs)
        self.assertEqual(baseline.mean_cost_usd, Decimal("0.04"))
        self.assertEqual(baseline.cache_read_fraction, 0.4)
        self.assertEqual(baseline.success_unknown_count, 2)
        boundary = calculate_cache_boundary(runs[0])
        self.assertEqual(boundary.post_cache_fraction, 0.4)
        self.assertEqual(boundary.relative_cached_volume, 1.0)
        self.assertIsNone(ExperimentRunner(FakeTransport(True)).run_baseline(candidate, [scenario()])[0].cost_usd)

    def test_comparison_is_paired_and_order_alternates(self) -> None:
        transport = FakeTransport()
        left = Candidate("A", "vendor/model-a")
        right = Candidate("B", "vendor/model-b")
        result = ExperimentRunner(transport).compare_two_models(left, right, [scenario()], 2)
        self.assertEqual(result.left.mean_cost_usd, Decimal("0.04"))
        self.assertEqual(result.right.mean_cost_usd, Decimal("0.02"))
        self.assertEqual(result.cost_change_percent, Decimal("-50.0"))
        self.assertEqual(result.runs[0].pair_id, result.runs[1].pair_id)
        self.assertNotEqual(result.runs[0].run_id, result.runs[1].run_id)
        self.assertEqual([call[0] for call in transport.calls[::2]], ["A", "B", "B", "A"])
        self.assertEqual(transport.calls[0][1], transport.calls[2][1])
        self.assertNotEqual(transport.calls[0][1], transport.calls[4][1])
        self.assertNotIn("private answer", str(_run_dict(result.runs[0])))

    def test_switch_requires_savings_above_margin(self) -> None:
        a = Candidate("A", "same/model", "provider-a")
        b = Candidate("B", "same/model", "provider-b")
        prices = TokenPrices(Decimal("0.01"), Decimal("0.001"), Decimal("0.01"), Decimal("0.01"))
        stay_tokens = RemainingTokens(10, 90, 0, 10)
        switch_tokens = RemainingTokens(20, 80, 0, 10)
        decision = choose_after_compaction(a, b, stay_tokens, switch_tokens, prices, prices)
        self.assertFalse(decision.switched)  # cold rebuild makes B dearer
        cheaper = TokenPrices(Decimal("0.001"), Decimal("0.0001"), Decimal("0.001"), Decimal("0.001"))
        decision = choose_after_compaction(a, b, stay_tokens, switch_tokens, prices, cheaper)
        self.assertTrue(decision.switched)
        self.assertEqual(decision.chosen, b)

    def test_openrouter_request_pins_provider_and_uses_metadata_cost(self) -> None:
        client = OpenRouterTransport("test-key", metadata_attempts=1)
        captured: list[dict[str, Any]] = []

        def fake_request(url: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
            if body is not None:
                captured.append(dict(body))
                return {
                    "id": "gen-1",
                    "model": "same/model",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 5,
                              "prompt_tokens_details": {"cached_tokens": 80}},
                }
            return {"data": {"total_cost": 0.012, "provider_name": "Provider A"}}

        client._json_request = fake_request  # type: ignore[method-assign]
        candidate = Candidate("A", "same/model", "provider-a")
        result = client.generate(candidate, [{"role": "user", "content": "hello"}], "session-1", {})
        self.assertEqual(captured[0]["provider"], {"order": ["provider-a"], "allow_fallbacks": False})
        self.assertEqual(result.cost_usd, Decimal("0.012"))
        self.assertEqual(result.cached_tokens, 80)
        self.assertEqual(result.actual_provider, "Provider A")


if __name__ == "__main__":
    unittest.main()
