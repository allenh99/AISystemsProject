"""Routing decisions use forecasts, not observed future usage."""

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from .policy import (AdaptiveForecast, CompactionAwarePlaceholder, CompactionAwarePolicy,
                     FixedPolicy, MultiBoundaryCompactionAwarePolicy, MultiBoundaryForecast,
                     MultiBoundaryTurnForecast, NativeStickyPolicy, RecentLatencyPolicy, RemainingTokens,
                     RequestInfo, RequestPricePolicy, RequestPrices, RoutingState, TokenPrices,
                     TurnForecast, load_compaction_aware_policy, load_multi_boundary_policy, load_request_prices,
                     serialized_context_bytes, upstream_ttft_s)


class PolicyTests(unittest.TestCase):
    def multi_policy(self, *, max_switches=None):
        fractions = lambda a, b: {"alpha": Decimal(a), "beta": Decimal(b)}
        first = MultiBoundaryForecast((MultiBoundaryTurnForecast(
            "agent", 0, 0, fractions("0", "0"), fractions("0", "0")),), 4)
        second = MultiBoundaryForecast((MultiBoundaryTurnForecast(
            "agent", 0, 2000, fractions("0", "0"), fractions("0", "0")),), 3)
        return MultiBoundaryCompactionAwarePolicy(
            ("alpha", "beta"), "alpha", Decimal(1), (first, second),
            {"alpha": TokenPrices(Decimal("0.01"), Decimal(0), Decimal(0), Decimal(0)),
             "beta": TokenPrices(Decimal("0.001"), Decimal(0), Decimal(0), Decimal("0.01"))},
            Decimal(0), max_switches)

    def test_multi_boundary_switches_both_directions_and_reuses_last_forecast(self):
        policy = self.multi_policy()
        body = {"messages": [{"role": "user", "content": "x" * 1000}]}
        boundary = RequestInfo(body, first_post_compaction=True)
        first = policy.choose(boundary, RoutingState("alpha"))
        second = policy.choose(boundary, RoutingState("beta"))
        third = policy.choose(boundary, RoutingState("alpha"))
        self.assertEqual((first.provider, second.provider, third.provider), ("beta", "alpha", "alpha"))
        self.assertEqual([first.estimates["boundary_index"], second.estimates["boundary_index"],
                          third.estimates["boundary_index"]], [1, 2, 3])
        self.assertEqual(second.reason, "switch_after_compaction")
        self.assertEqual(third.estimates["remaining_turns"], 1)

    def test_multi_boundary_stays_between_boundaries_honors_cap_and_max_switches(self):
        policy = self.multi_policy(max_switches=1)
        body = {"messages": [{"content": "x" * 1000}], "max_tokens": 0,
                "max_completion_tokens": 20}
        self.assertEqual(policy.choose(RequestInfo(body), RoutingState("alpha")).reason,
                         "stay_between_compactions")
        self.assertEqual(policy.choose(RequestInfo(body, kind="compaction", first_post_compaction=True),
                                       RoutingState("alpha")).reason, "stay_between_compactions")
        switched = policy.choose(RequestInfo(body, first_post_compaction=True), RoutingState("alpha"))
        capped = policy.choose(RequestInfo(body, first_post_compaction=True), RoutingState("beta"))
        self.assertEqual(switched.provider, "beta")
        self.assertEqual((capped.provider, capped.reason), ("beta", "max_switches_reached"))
        self.assertEqual(switched.estimates["switch_tokens"]["output"], 0)
        uncapped_policy = self.multi_policy()
        uncapped_policy.choose(RequestInfo(body, first_post_compaction=True), RoutingState("alpha"))
        output_capped = uncapped_policy.choose(RequestInfo(body, first_post_compaction=True),
                                               RoutingState("beta"))
        self.assertEqual(output_capped.estimates["stay_tokens"]["output"], 0)

    def test_multi_boundary_loader_validates_schema_and_fractions(self):
        turn = {"kind": "agent", "input_delta_tokens": 0, "output_tokens": 1,
                "cached_fraction": {"alpha": "0.5", "beta": "0"},
                "cache_write_fraction": {"alpha": "0.5", "beta": "0"}}
        config = {"schema": "compaction_aware_multi/v1", "model": "same/model",
                  "providers": ["alpha", "beta"], "initial_provider": "alpha",
                  "margin_usd": "0", "tokens_per_byte": "0.25", "max_switches": None,
                  "prices": {tag: {field: "0" for field in
                                    ("uncached_input", "cached_read", "cache_write", "output", "request")}
                             for tag in ("alpha", "beta")},
                  "boundaries": [{"turns": [turn], "attempts": 2}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multi.json"
            path.write_text(json.dumps(config))
            self.assertEqual(load_multi_boundary_policy(path, "same/model").initial_provider, "alpha")
            for mutate in (
                lambda c: c.update(schema="wrong"),
                lambda c: c.update(initial_provider="other"),
                lambda c: c["boundaries"][0]["turns"][0]["cached_fraction"].update(alpha="0.6"),
                lambda c: c.update(max_switches=-1),
            ):
                bad = json.loads(json.dumps(config))
                mutate(bad)
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_multi_boundary_policy(path, "same/model")

    def test_compaction_aware_switches_only_when_boundary_savings_exceed_margin(self):
        policy = CompactionAwarePolicy(
            "alpha", "beta",
            AdaptiveForecast(Decimal("1"), (TurnForecast(0, 0, Decimal("0.5"), Decimal(0),
                                                        Decimal(0), Decimal(0)),)),
            {"alpha": TokenPrices(Decimal("0.01"), Decimal("0.001"), Decimal(0), Decimal(0)),
             "beta": TokenPrices(Decimal("0.005"), Decimal("0.001"), Decimal(0), Decimal(0))},
            Decimal("0.5"))
        state = RoutingState("alpha")
        self.assertEqual(policy.choose(RequestInfo({}), state).provider, "alpha")
        self.assertEqual(policy.choose(RequestInfo({}, kind="compaction"), state).provider, "alpha")
        short = RequestInfo({"messages": [{"role": "user", "content": "hi"}]}, first_post_compaction=True)
        self.assertEqual(policy.choose(short, state).provider, "alpha")
        long = RequestInfo({"messages": [{"role": "user", "content": "x" * 2000}]}, first_post_compaction=True)
        decision = policy.choose(long, state)
        self.assertEqual(decision.provider, "beta")
        self.assertEqual(decision.reason, "switch_after_compaction")
        self.assertEqual(decision.estimates["prompt_size_bytes"], serialized_context_bytes(long.body))
        self.assertEqual(decision.estimates["estimated_first_prompt_tokens"],
                         serialized_context_bytes(long.body))
        self.assertEqual(decision.estimates["remaining_turns"], 1)
        self.assertTrue(decision.implemented)
        self.assertEqual(policy.choose(long, RoutingState("beta")).provider, "beta")
        self.assertEqual(policy.choose(long, RoutingState("alpha", adaptive_decision_made=True)).reason,
                         "adaptive_decision_already_made")
        unavailable = policy.choose(RequestInfo({"messages": [{"content": "\ud800"}]},
                                                first_post_compaction=True), state)
        self.assertEqual((unavailable.provider, unavailable.reason),
                         ("alpha", "prompt_size_unavailable"))
        out_of_range = CompactionAwarePolicy(
            "alpha", "beta", AdaptiveForecast(Decimal("1"), (
                policy.forecast.turns[0], TurnForecast(-1000, 0, Decimal(0), Decimal(0),
                                                      Decimal(0), Decimal(0)))),
            policy.prices, policy.margin_usd).choose(short, state)
        self.assertEqual((out_of_range.provider, out_of_range.reason),
                         ("alpha", "forecast_out_of_range"))
        with self.assertRaises(ValueError):
            policy.choose(RequestInfo({}), RoutingState(None))

    def test_forecast_partitions_cache_and_honors_output_cap(self):
        forecast = AdaptiveForecast(Decimal("0.5"), (
            TurnForecast(0, 10, Decimal("0.25"), Decimal(0), Decimal(0), Decimal("0.5")),
            TurnForecast(20, 15, Decimal("0.5"), Decimal("0.25"), Decimal("0.5"), Decimal(0)),
        ))
        self.assertEqual(forecast.estimate_first_prompt_tokens(201), 101)
        self.assertEqual(forecast.remaining_tokens(100, switch=False, output_cap=12),
                         RemainingTokens(105, 85, 30, 22, 2))
        self.assertEqual(forecast.remaining_tokens(100, switch=True, output_cap=12),
                         RemainingTokens(110, 60, 50, 22, 2))
        with self.assertRaises(ValueError):
            TurnForecast(0, 1, Decimal("0.6"), Decimal("0.5"), Decimal(0), Decimal(0))

    def test_compaction_aware_config_rejects_missing_or_invalid_forecasts(self):
        config = {"model": "same/model", "from_provider": "alpha", "to_provider": "beta",
                  "margin_usd": "0.01",
                  "tokens_per_byte": "0.25",
                  "turns": [{"input_delta_tokens": 0, "output_tokens": 10,
                             "stay_cached_fraction": "0.25", "stay_cache_write_fraction": "0",
                             "switch_cached_fraction": "0", "switch_cache_write_fraction": "0.5"}],
                  "prices": {tag: {"uncached_input": "0.01", "cached_read": "0.001",
                                   "cache_write": "0.01", "output": "0.01", "request": "0"}
                             for tag in ("alpha", "beta")}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adaptive.json"
            path.write_text(json.dumps(config))
            self.assertEqual(load_compaction_aware_policy(path, "same/model").from_provider, "alpha")
            with self.assertRaises(ValueError):
                load_compaction_aware_policy(path, "wrong/model")
            config["turns"][0]["switch_cached_fraction"] = "-0.1"
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load_compaction_aware_policy(path, "same/model")
            config["turns"][0]["switch_cached_fraction"] = "0"
            config["prices"]["beta"]["output"] = "NaN"
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load_compaction_aware_policy(path, "same/model")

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



def done(first, dispatch=0.0, status="completed"):
    return {"status": status, "dispatch_s": dispatch, "first_delta_s": first}


class BaselinePolicyTests(unittest.TestCase):
    def test_native_sticky_restriction_is_validated_and_returned(self):
        decision = NativeStickyPolicy(("alpha", "beta")).choose(RequestInfo({}), RoutingState(None))
        self.assertIsNone(decision.provider)
        self.assertEqual(decision.allowed_providers, ("alpha", "beta"))
        self.assertEqual(NativeStickyPolicy().choose(RequestInfo({}), RoutingState(None)).allowed_providers, ())
        for bad in (("alpha",), ("alpha", "alpha"), ("alpha", "")):
            with self.assertRaises(ValueError):
                NativeStickyPolicy(bad)

    def test_ttft_uses_completed_requests_only(self):
        self.assertAlmostEqual(upstream_ttft_s(done(1.5, 0.25)), 1.25)
        self.assertIsNone(upstream_ttft_s(done(1.5, status="upstream_error")))
        self.assertIsNone(upstream_ttft_s(done(None)))
        self.assertIsNone(upstream_ttft_s(done(0.1, 0.5)))  # negative: clock problem, not a sample
        self.assertIsNone(upstream_ttft_s(done(float("nan"))))

    def test_latency_explores_in_order_then_picks_lowest_median_in_window(self):
        policy = RecentLatencyPolicy(("alpha", "beta"), window=3)
        state = RoutingState("alpha")
        self.assertEqual(policy.choose(RequestInfo({}), state).provider, "alpha")
        policy.observe("alpha", done(1.0))
        decision = policy.choose(RequestInfo({}), state)
        self.assertEqual((decision.provider, decision.reason), ("beta", "explore_unmeasured_endpoint"))
        policy.observe("beta", done(2.0))
        self.assertEqual(policy.choose(RequestInfo({}), state).provider, "alpha")
        for value in (5.0, 5.0, 5.0):  # window 3 drops alpha's old 1.0 sample
            policy.observe("alpha", done(value))
        decision = policy.choose(RequestInfo({}, kind="compaction"), state)
        self.assertEqual((decision.provider, decision.reason), ("beta", "lowest_recent_median_ttft"))
        self.assertEqual(decision.estimates["median_ttft_s"], {"alpha": 5.0, "beta": 2.0})
        policy.observe("gamma", done(0.1))  # unknown endpoint ignored
        policy.observe(None, done(0.1))
        self.assertEqual(set(policy.samples), {"alpha", "beta"})

    def test_latency_ties_go_to_configured_order_and_priors_skip_exploration(self):
        policy = RecentLatencyPolicy(("beta", "alpha"), priors={"beta": 1.0, "alpha": 1.0})
        decision = policy.choose(RequestInfo({}), RoutingState(None))
        self.assertEqual((decision.provider, decision.reason), ("beta", "lowest_recent_median_ttft"))
        self.assertEqual(policy.choose(RequestInfo({}), RoutingState(None)).provider, "beta")

    def test_latency_rejects_bad_configuration(self):
        cases = [(("alpha",), {}), (("a", "a"), {}), (("a", "b"), {"window": 0}),
                 (("a", "b"), {"priors": {"c": 1.0}}), (("a", "b"), {"priors": {"a": -1}}),
                 (("a", "b"), {"priors": {"a": float("inf")}})]
        for providers, kwargs in cases:
            with self.assertRaises(ValueError):
                RecentLatencyPolicy(providers, **kwargs)


# ---- compaction-aware router -------------------------------------------------

from .policy import (CompactionAwareRouter, CompactionAwareRouterPolicy, RouterForecast, RouterPrices,  # noqa: E402
                     RouterPrior, load_router_policy)

# alpha: cheap cached reads, expensive output; beta: the reverse. With lam = 0 a warm
# agent segment belongs on alpha, but an uncached, output-heavy compaction call on beta.
ROUTER_PRICES = {"alpha": RouterPrices(1.0, 0.01, 10.0), "beta": RouterPrices(1.0, 1.0, 1.0)}
ROUTER_PRIORS = {"alpha": RouterPrior(0.5, 0.6, 0.003), "beta": RouterPrior(3.0, 4.0, 0.008)}
ROUTER_FC = RouterForecast(150, 1500, 0.9, 600)


def router(lam=0.0, **kw):
    return CompactionAwareRouter(("alpha", "beta"), ROUTER_PRICES, ROUTER_PRIORS, ROUTER_FC, 28000, lam, "alpha", **kw)


def body(chars):
    return {"model": "m", "messages": [{"role": "user", "content": "x" * chars}]}


class CompactionAwareRouterTests(unittest.TestCase):
    def test_compaction_call_routed_without_moving_agent(self):
        r = router()
        provider, scores = r.compaction_provider(10000, 0.0)
        self.assertEqual(provider, "beta")
        self.assertLess(scores["beta"], scores["alpha"])
        self.assertEqual(r.seg, "alpha")
        self.assertEqual(r.segment_provider(4000, 1.0)[0], "alpha")

    def test_live_congestion_moves_agent_only_at_next_compaction(self):
        pol = CompactionAwareRouterPolicy(router(lam=1e-3), 1.0, clock=lambda: 0.0)
        state = RoutingState("alpha")
        agent = RequestInfo(body(1000))
        for _ in range(5):  # alpha is suddenly very slow
            pol.observe("alpha", {"status": "completed", "dispatch_s": 0.0, "first_delta_s": 60.0,
                                  "last_delta_s": 61.0, "completion_tokens": 100, "prompt_tokens": 9000,
                                  "cached_tokens": 8500, "kind": "agent"})
            self.assertEqual(pol.choose(agent, state).provider, "alpha")
            self.assertEqual(pol.choose(agent, state).reason, "stay_between_compactions")
        decision = pol.choose(RequestInfo(body(4000), first_post_compaction=True), state)
        self.assertEqual((decision.provider, decision.reason), ("beta", "switch_after_compaction"))
        self.assertEqual(pol.choose(agent, RoutingState("beta")).provider, "beta")

    def test_observe_derives_ttft_decode_and_heavy(self):
        pol = CompactionAwareRouterPolicy(router(), 1.0, clock=lambda: 10.0)
        seen = []
        pol.router.observe = lambda *a: seen.append(a)
        pol.observe("beta", {"status": "completed", "dispatch_s": 0.5, "first_delta_s": 2.5, "last_delta_s": 4.5,
                             "completion_tokens": 200, "prompt_tokens": 12000, "cached_tokens": 0,
                             "kind": "compaction"})
        provider, ttft, spt, heavy, now = seen[0]
        self.assertEqual((provider, heavy), ("beta", True))
        self.assertAlmostEqual(ttft, 2.0)
        self.assertAlmostEqual(spt, 0.01)
        pol.observe("beta", {"status": "transport_error"})
        self.assertEqual(len(seen), 1)

    def test_prompt_tokens_use_calibrated_bytes(self):
        pol = CompactionAwareRouterPolicy(router(), 0.25)
        d = pol.choose(RequestInfo(body(4000), kind="compaction"), RoutingState("alpha"))
        self.assertEqual(d.estimates["prompt_tokens"], -(-serialized_context_bytes(body(4000)) // 4))
        self.assertEqual(d.estimates["agent_provider"], "alpha")

    def config(self, **over):
        cfg = {"schema": "compaction_aware_router/v1", "model": "m", "providers": ["alpha", "beta"],
               "start_provider": "alpha", "lambda_usd_per_s": 1e-5, "tau_s": 600, "alpha": 0.2,
               "threshold_tokens": 28268, "cold_cached_tokens": 512, "heavy_uncached_tokens": 3000,
               "tokens_per_byte": 0.264,
               "forecast": {"agent_output": 150, "compaction_output": 1200, "warm_cached_frac": 0.8, "growth": 600},
               "prices": {p: v.__dict__ for p, v in ROUTER_PRICES.items()},
               "priors": {p: v.__dict__ for p, v in ROUTER_PRIORS.items()}}
        cfg.update(over)
        return cfg

    def load(self, cfg, model="m"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "router.json"
            path.write_text(json.dumps(cfg))
            return load_router_policy(path, model)

    def test_loader_accepts_valid_and_rejects_bad_configs(self):
        pol = self.load(self.config())
        self.assertEqual((pol.start, pol.router.lam, pol.router.tau), ("alpha", 1e-5, 600.0))
        for bad in ({"schema": "x"}, {"start_provider": "gamma"}, {"tau_s": 0}, {"lambda_usd_per_s": -1},
                    {"forecast": {"agent_output": 1, "compaction_output": 1, "warm_cached_frac": 2, "growth": 1}}):
            with self.assertRaises((ValueError, KeyError)):
                self.load(self.config(**bad))
        with self.assertRaisesRegex(ValueError, "model"):
            self.load(self.config(), model="other")

    def test_exported_config_loads(self):
        path = Path(__file__).with_name("router_configs") / "morph-deepinfra-32k.json"
        if path.exists():
            pol = load_router_policy(path, json.loads(path.read_text())["model"])
            self.assertEqual(pol.start, "morph/fp8")


if __name__ == "__main__":
    unittest.main()
