"""Routing decisions use forecasts, not observed future usage."""

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from .policy import (CompactionAwarePlaceholder, FixedPolicy, NativeStickyPolicy, RequestInfo,
                     RequestPricePolicy, RequestPrices, RoutingState, load_request_prices)


class PolicyTests(unittest.TestCase):
    def test_fixed_sticky_and_placeholder_at_every_phase(self):
        state = RoutingState("alpha")
        for info in (RequestInfo({}), RequestInfo({}, kind="compaction", compaction_id="c1"),
                     RequestInfo({}, first_post_compaction=True, compaction_id="c1")):
            self.assertEqual(FixedPolicy("beta").choose(info, state).provider, "beta")
            self.assertIsNone(NativeStickyPolicy().choose(info, state).provider)
            decision = CompactionAwarePlaceholder().choose(info, state)
            self.assertEqual(decision.provider, "alpha")
            self.assertFalse(decision.implemented)
            self.assertEqual(decision.reason, "adaptive_policy_not_implemented" if info.first_post_compaction else "stay_on_current_provider")
        with self.assertRaises(ValueError):
            CompactionAwarePlaceholder().choose(RequestInfo({}), RoutingState(None))

    def test_request_price_changes_with_context_and_honors_output_cap(self):
        policy = RequestPricePolicy({
            "alpha": RequestPrices(Decimal("0.001"), Decimal("0.1")),
            "beta": RequestPrices(Decimal("0.01"), Decimal("0.001")),
        }, expected_output_tokens=100)
        short = RequestInfo({"messages": [{"role": "user", "content": "hi"}]})
        long = RequestInfo({"messages": [{"role": "user", "content": "x" * 20000}]})
        self.assertEqual(policy.choose(short, RoutingState("alpha")).provider, "beta")
        self.assertEqual(policy.choose(long, RoutingState("beta")).provider, "alpha")
        capped = policy.choose(RequestInfo({**short.body, "max_tokens": 0}), RoutingState(None))
        self.assertEqual(capped.provider, "alpha")
        self.assertEqual(capped.estimates["expected_output_tokens"], 0)
        self.assertEqual(capped.estimates["input_token_estimator"], "ceil_serialized_context_utf8_bytes_div_4")

    def test_request_price_ties_are_deterministic_and_tools_affect_forecast(self):
        prices = RequestPrices(Decimal("0.001"), Decimal("0.002"), Decimal("0.01"))
        policy = RequestPricePolicy({"beta": prices, "alpha": prices})
        first = policy.choose(RequestInfo({"messages": []}), RoutingState("beta"))
        tools = policy.choose(RequestInfo({"messages": [], "tools": [{"description": "x" * 1000}]}), RoutingState(None))
        self.assertEqual(first.provider, "alpha")
        self.assertGreater(tools.estimates["estimated_input_tokens"], first.estimates["estimated_input_tokens"])
        with self.assertRaises(ValueError):
            policy.choose(RequestInfo({"max_tokens": "bad"}), RoutingState(None))

    def test_manifest_model_missing_prices_and_nonfinite_prices_are_rejected(self):
        manifest = {"model": "same/model", "endpoints": [
            {"tag": tag, "pricing": {"prompt": "0.001", "completion": "0.002", "request": "0"}}
            for tag in ("alpha", "beta")]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(set(load_request_prices(path, "same/model")), {"alpha", "beta"})
            with self.assertRaises(ValueError):
                load_request_prices(path, "other/model")
            del manifest["endpoints"][0]["pricing"]["prompt"]
            path.write_text(json.dumps(manifest))
            with self.assertRaises(KeyError):
                load_request_prices(path, "same/model")
        for price in ("NaN", "Infinity", "-0.01"):
            with self.assertRaises(ValueError):
                RequestPrices(Decimal(price), Decimal(0))


if __name__ == "__main__":
    unittest.main()
