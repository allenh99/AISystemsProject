"""Live routing baselines and compaction-aware provider selection."""

from __future__ import annotations

import json
import math
import statistics
import threading
from collections import deque
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .core import Candidate


@dataclass(frozen=True)
class RoutingState:
    # Selected endpoint, not a claim about the actual serving provider.
    current_provider: str | None
    active_compaction_id: str | None = None
    pending_boundary_id: str | None = None
    adaptive_decision_made: bool = False
    pi_estimated_tokens_after: int | None = None
    # current_provider is the agent's provider (changed only by agent requests);
    # a compaction call may be dispatched elsewhere without moving it.
    last_dispatched_provider: str | None = None


@dataclass(frozen=True)
class RequestInfo:
    body: Mapping[str, Any]
    kind: str = "agent"
    compaction_id: str | None = None
    first_post_compaction: bool = False


@dataclass(frozen=True)
class RoutingDecision:
    provider: str | None
    policy: str
    reason: str
    implemented: bool = True
    estimates: Mapping[str, Any] = field(default_factory=dict)
    # Used only when provider is None: OpenRouter routes within these endpoints.
    allowed_providers: tuple[str, ...] = ()


class RoutingPolicy(Protocol):
    name: str

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision: ...

    # Optional: policies that learn from completed requests also define
    # observe(provider, outcome); the gateway calls it after each request.


@dataclass(frozen=True)
class FixedPolicy:
    provider: str
    name: str = field(default="fixed", init=False)

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        return RoutingDecision(self.provider, self.name, "fixed_provider")


class SwitchAtRequestPolicy:
    """Timing control: switch A -> B after a fixed number of agent requests.

    It makes the same one-way switch as the compaction-aware policy but at a
    preset request count, ignoring compaction. Comparing the two isolates the
    claim that a compaction boundary is the cheapest moment to switch.
    """

    name = "switch_at_request"

    def __init__(self, from_provider: str, to_provider: str, switch_after: int) -> None:
        if not from_provider or not to_provider or from_provider == to_provider:
            raise ValueError("switch-at-request needs two different providers")
        if type(switch_after) is not int or switch_after < 1:
            raise ValueError("switch_after must be a positive integer")
        self.from_provider, self.to_provider, self.switch_after = from_provider, to_provider, switch_after
        self.agent_requests = 0
        self._lock = threading.Lock()

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        with self._lock:
            switched = self.agent_requests >= self.switch_after
            if request.kind == "agent":
                self.agent_requests += 1
            seen = self.agent_requests
        provider = self.to_provider if switched else self.from_provider
        return RoutingDecision(provider, self.name,
                               "after_switch_point" if switched else "before_switch_point",
                               estimates={"agent_requests_seen": seen, "switch_after": self.switch_after})


@dataclass(frozen=True)
class NativeStickyPolicy:
    """Delegate to OpenRouter's own routing and sticky sessions.

    With allowed_providers, OpenRouter chooses only among those endpoints
    (provider.only, no provider.order, so sticky routing is not disabled).
    """

    allowed_providers: tuple[str, ...] = ()
    name: str = field(default="native_sticky", init=False)

    def __post_init__(self) -> None:
        allowed = self.allowed_providers
        if allowed and (len(allowed) < 2 or len(set(allowed)) != len(allowed) or
                        not all(isinstance(tag, str) and tag for tag in allowed)):
            raise ValueError("allowed providers must be two or more distinct endpoint tags")

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        if self.allowed_providers:
            return RoutingDecision(None, self.name, "delegate_to_openrouter_within_allowed",
                                   allowed_providers=self.allowed_providers)
        return RoutingDecision(None, self.name, "delegate_to_openrouter")


def upstream_ttft_s(outcome: Mapping[str, Any]) -> float | None:
    """Time from dispatch to the first streamed delta for a completed request."""
    if outcome.get("status") != "completed":
        return None
    first, dispatch = outcome.get("first_delta_s"), outcome.get("dispatch_s")
    if not isinstance(first, (int, float)) or not isinstance(dispatch, (int, float)):
        return None
    value = float(first) - float(dispatch)
    return value if math.isfinite(value) and value >= 0 else None


class RecentLatencyPolicy:
    """Naive baseline: route every request to the lowest recent median TTFT.

    Uses only this run's completed requests (plus optional frozen priors).
    Endpoints without a sample are tried first, in configured order. It ignores
    cache state, prompt size, and price by design, so it may switch often.
    """

    name = "recent_latency"

    def __init__(self, providers: Sequence[str], window: int = 5,
                 priors: Mapping[str, float] | None = None) -> None:
        providers = tuple(providers)
        if (len(providers) < 2 or len(set(providers)) != len(providers) or
                not all(isinstance(tag, str) and tag for tag in providers)):
            raise ValueError("latency routing needs two or more distinct endpoint tags")
        if type(window) is not int or window < 1:
            raise ValueError("latency window must be a positive integer")
        priors = dict(priors or {})
        if not priors.keys() <= set(providers):
            raise ValueError("latency priors must name configured endpoints")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in priors.values()):
            raise ValueError("latency priors must be finite, nonnegative seconds")
        self.providers, self.window = providers, window
        self.priors = {tag: float(v) for tag, v in priors.items()}
        self.samples: dict[str, deque[float]] = {tag: deque(maxlen=window) for tag in providers}
        for tag, value in self.priors.items():
            self.samples[tag].append(value)
        self._lock = threading.Lock()

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        with self._lock:
            counts = {tag: len(self.samples[tag]) for tag in self.providers}
            medians = {tag: statistics.median(self.samples[tag]) if self.samples[tag] else None
                       for tag in self.providers}
        unmeasured = [tag for tag in self.providers if not counts[tag]]
        if unmeasured:
            provider, reason = unmeasured[0], "explore_unmeasured_endpoint"
        else:
            order = {tag: i for i, tag in enumerate(self.providers)}
            provider = min(self.providers, key=lambda tag: (medians[tag], order[tag]))
            reason = "lowest_recent_median_ttft"
        return RoutingDecision(provider, self.name, reason, estimates={
            "median_ttft_s": medians, "samples": counts, "window": self.window})

    def observe(self, provider: str | None, outcome: Mapping[str, Any]) -> None:
        value = upstream_ttft_s(outcome)
        if provider in self.samples and value is not None:
            with self._lock:
                self.samples[provider].append(value)


@dataclass(frozen=True)
class CompactionAwarePlaceholder:
    name: str = field(default="compaction_aware_placeholder", init=False)

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        if not state.current_provider:
            raise ValueError("the adaptive placeholder requires an initial provider")
        # Replace this boundary decision with the adaptive algorithm later.
        # Do not call choose_after_compaction until its forecasts are implemented.
        reason = "adaptive_policy_not_implemented" if request.first_post_compaction else "stay_on_current_provider"
        return RoutingDecision(state.current_provider, self.name, reason, implemented=False)


@dataclass(frozen=True)
class RequestPrices:
    input: Decimal
    output: Decimal
    request: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if any(not p.is_finite() or p < 0 for p in (self.input, self.output, self.request)):
            raise ValueError("prices must be finite and nonnegative")


@dataclass(frozen=True)
class RequestPricePolicy:
    prices: Mapping[str, RequestPrices]
    expected_output_tokens: int = 256
    name: str = field(default="request_price", init=False)

    def __post_init__(self) -> None:
        if len(self.prices) < 2 or self.expected_output_tokens < 0:
            raise ValueError("request-price routing needs two endpoints and a nonnegative output forecast")

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        # Same forecast for every endpoint of the same model; no future usage.
        # Byte proxy includes tool schemas. It is not a tokenizer measurement.
        size = serialized_context_bytes(request.body)
        input_tokens = (size + 3) // 4
        output_tokens = self.expected_output_tokens
        for key in ("max_tokens", "max_completion_tokens"):
            if key in request.body:
                cap = request.body[key]
                if type(cap) is not int or cap < 0:
                    raise ValueError("output cap must be a nonnegative integer")
                output_tokens = min(output_tokens, cap)
        costs = {slug: input_tokens * p.input + output_tokens * p.output + p.request
                 for slug, p in self.prices.items()}
        provider = min(costs, key=lambda slug: (costs[slug], slug))
        return RoutingDecision(provider, self.name, "lowest_estimated_request_cost", estimates={
            "input_token_estimator": "ceil_serialized_context_utf8_bytes_div_4",
            "estimated_input_tokens": input_tokens, "expected_output_tokens": output_tokens,
            "estimated_costs_usd": {slug: str(cost) for slug, cost in costs.items()},
        })


def serialized_context_bytes(body: Mapping[str, Any]) -> int:
    """Exact UTF-8 size of prompt-bearing request fields, not provider tokens."""
    context = {key: body[key] for key in ("messages", "tools", "response_format") if key in body}
    return len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def load_request_prices(path: Path, model: str) -> dict[str, RequestPrices]:
    """Read the selected endpoints from a feasibility manifest, never live prices."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("model") != model:
        raise ValueError("pricing manifest model differs from the gateway model")
    result = {}
    endpoints = manifest.get("endpoints", [])
    for endpoint in endpoints:
        slug, prices = endpoint["tag"], endpoint["pricing"]
        if not isinstance(slug, str) or not slug or slug in result:
            raise ValueError("endpoint tags must be nonempty and unique")
        if any(other["tag"].startswith(slug + "/") for other in endpoints):
            raise ValueError("choose exact endpoint tags, not a base tag matching variants")
        if prices.get("tiers"):
            raise ValueError("tiered prices are not supported by the flat-price baseline")
        result[slug] = RequestPrices(Decimal(str(prices["prompt"])), Decimal(str(prices["completion"])),
                                     Decimal(str(prices.get("request", "0"))))
    if len(result) < 2:
        raise ValueError("pricing manifest must select at least two endpoints")
    return result


@dataclass(frozen=True)
class TokenPrices:
    """USD per token, captured from an endpoint price snapshot."""

    uncached_input: Decimal
    cached_read: Decimal
    cache_write: Decimal
    output: Decimal
    request: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if any(not value.is_finite() or value < 0 for value in vars(self).values()):
            raise ValueError("token prices must be finite and nonnegative")


@dataclass(frozen=True)
class RemainingTokens:
    """Forecast over all remaining calls, including the first cold call."""

    uncached_input: int
    cached_read: int
    cache_write: int
    output: int
    requests: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in vars(self).values()):
            raise ValueError("forecast token counts must be nonnegative integers")


def estimate_remaining_cost(tokens: RemainingTokens, prices: TokenPrices) -> Decimal:
    """Estimate future spend; measured total_cost remains the final authority."""

    return (
        tokens.uncached_input * prices.uncached_input
        + tokens.cached_read * prices.cached_read
        + tokens.cache_write * prices.cache_write
        + tokens.output * prices.output
        + tokens.requests * prices.request
    )


@dataclass(frozen=True)
class TurnForecast:
    """Frozen forecast for one remaining call relative to the live first prompt."""

    input_delta_tokens: int
    output_tokens: int
    stay_cached_fraction: Decimal
    stay_cache_write_fraction: Decimal
    switch_cached_fraction: Decimal
    switch_cache_write_fraction: Decimal

    def __post_init__(self) -> None:
        if type(self.input_delta_tokens) is not int or type(self.output_tokens) is not int or self.output_tokens < 0:
            raise ValueError("turn token forecasts must be integers; output must be nonnegative")
        for cached, written in ((self.stay_cached_fraction, self.stay_cache_write_fraction),
                                (self.switch_cached_fraction, self.switch_cache_write_fraction)):
            if any(not value.is_finite() or value < 0 or value > 1 for value in (cached, written)) or cached + written > 1:
                raise ValueError("cache fractions must be finite, nonnegative, and sum to at most one")


@dataclass(frozen=True)
class AdaptiveForecast:
    """Calibrated before a run; only the first prompt size is observed live."""

    tokens_per_byte: Decimal
    turns: tuple[TurnForecast, ...]

    def __post_init__(self) -> None:
        if not self.tokens_per_byte.is_finite() or self.tokens_per_byte <= 0:
            raise ValueError("tokens_per_byte must be finite and positive")
        if not self.turns or self.turns[0].input_delta_tokens != 0:
            raise ValueError("forecast needs a first turn with zero input delta")

    def estimate_first_prompt_tokens(self, size_bytes: int) -> int:
        return int((size_bytes * self.tokens_per_byte).to_integral_value(rounding=ROUND_CEILING))

    def remaining_tokens(self, first_prompt_tokens: int, *, switch: bool,
                         output_cap: int | None = None) -> RemainingTokens:
        uncached = cached = written = output = 0
        for turn in self.turns:
            prompt = first_prompt_tokens + turn.input_delta_tokens
            if prompt < 0:
                raise ValueError("forecasted prompt size is negative")
            read_fraction = turn.switch_cached_fraction if switch else turn.stay_cached_fraction
            write_fraction = turn.switch_cache_write_fraction if switch else turn.stay_cache_write_fraction
            read = int(prompt * read_fraction)
            write = int(prompt * write_fraction)
            cached += read
            written += write
            uncached += prompt - read - write
            output += min(turn.output_tokens, output_cap) if output_cap is not None else turn.output_tokens
        return RemainingTokens(uncached, cached, written, output, len(self.turns))


@dataclass(frozen=True)
class CompactionAwarePolicy:
    """Anchor frozen per-turn forecasts to the live post-compaction request.

    The switch forecast must include the alternative's first cold request and
    any cache-write premium. No live usage or future task outcome enters choose().
    """

    from_provider: str
    to_provider: str
    forecast: AdaptiveForecast
    prices: Mapping[str, TokenPrices]
    margin_usd: Decimal
    name: str = field(default="compaction_aware", init=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.from_provider, str) or not isinstance(self.to_provider, str) or
                not self.from_provider or not self.to_provider or
                self.from_provider == self.to_provider):
            raise ValueError("adaptive policy needs two distinct provider tags")
        if not {self.from_provider, self.to_provider} <= self.prices.keys():
            raise ValueError("adaptive policy needs prices for both providers")
        if not self.margin_usd.is_finite() or self.margin_usd < 0:
            raise ValueError("adaptive margin must be finite and nonnegative")

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        current = state.current_provider
        if current not in (self.from_provider, self.to_provider):
            raise ValueError("adaptive policy requires its configured initial provider")
        if state.adaptive_decision_made:
            return RoutingDecision(current, self.name, "adaptive_decision_already_made")
        if request.kind != "agent" or not request.first_post_compaction:
            return RoutingDecision(current, self.name, "stay_between_compactions")
        if current == self.to_provider:
            return RoutingDecision(current, self.name, "already_on_alternative")

        try:
            size_bytes = serialized_context_bytes(request.body)
        except (TypeError, ValueError, UnicodeEncodeError):
            return RoutingDecision(current, self.name, "prompt_size_unavailable", estimates={
                "input_token_estimator": "ceil_serialized_context_bytes_times_calibrated_ratio"})
        first_tokens = self.forecast.estimate_first_prompt_tokens(size_bytes)
        output_cap = None
        for key in ("max_tokens", "max_completion_tokens"):
            if key in request.body:
                cap = request.body[key]
                if type(cap) is not int or cap < 0:
                    raise ValueError("output cap must be a nonnegative integer")
                output_cap = cap if output_cap is None else min(output_cap, cap)
        try:
            stay_tokens = self.forecast.remaining_tokens(first_tokens, switch=False, output_cap=output_cap)
            switch_tokens = self.forecast.remaining_tokens(first_tokens, switch=True, output_cap=output_cap)
        except ValueError:
            return RoutingDecision(current, self.name, "forecast_out_of_range", estimates={
                "prompt_size_bytes": size_bytes, "estimated_first_prompt_tokens": first_tokens})
        stay = estimate_remaining_cost(stay_tokens, self.prices[self.from_provider])
        switch = estimate_remaining_cost(switch_tokens, self.prices[self.to_provider])
        chosen = self.to_provider if stay - switch > self.margin_usd else current
        return RoutingDecision(chosen, self.name,
                               "switch_after_compaction" if chosen != current else "savings_below_margin",
                               estimates={"prompt_size_bytes": size_bytes,
                                          "input_token_estimator": "ceil_serialized_context_bytes_times_calibrated_ratio",
                                          "tokens_per_byte": str(self.forecast.tokens_per_byte),
                                          "estimated_first_prompt_tokens": first_tokens,
                                          "pi_estimated_tokens_after": state.pi_estimated_tokens_after,
                                          "remaining_turns": len(self.forecast.turns),
                                          "stay_tokens": vars(stay_tokens),
                                          "switch_tokens": vars(switch_tokens),
                                          "stay_cost_usd": str(stay),
                                          "switch_cost_usd": str(switch),
                                          "margin_usd": str(self.margin_usd)})


def load_compaction_aware_policy(path: Path, model: str) -> CompactionAwarePolicy:
    """Load a pre-registered forecast; never infer one from the live task run."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("adaptive config must be an object")
    if config.get("model") != model:
        raise ValueError("adaptive config model differs from the gateway model")

    turns = config["turns"]
    if not isinstance(turns, list):
        raise ValueError("turns must be an array")
    forecast = AdaptiveForecast(Decimal(str(config["tokens_per_byte"])), tuple(
        TurnForecast(turn["input_delta_tokens"], turn["output_tokens"],
                     *(Decimal(str(turn[field])) for field in
                       ("stay_cached_fraction", "stay_cache_write_fraction",
                        "switch_cached_fraction", "switch_cache_write_fraction")))
        for turn in turns))

    def prices(tag: str) -> TokenPrices:
        values = config["prices"][tag]
        if not isinstance(values, dict):
            raise ValueError(f"prices for {tag} must be an object")
        return TokenPrices(*(Decimal(str(values[field])) for field in
                             ("uncached_input", "cached_read", "cache_write", "output", "request")))

    from_provider, to_provider = config["from_provider"], config["to_provider"]
    return CompactionAwarePolicy(from_provider, to_provider, forecast,
                                 {tag: prices(tag) for tag in (from_provider, to_provider)},
                                 Decimal(str(config["margin_usd"])))


@dataclass(frozen=True)
class MultiBoundaryTurnForecast:
    """One call in a boundary-to-boundary segment, with endpoint-specific warmth."""

    kind: str
    input_delta_tokens: int
    output_tokens: int
    cached_fraction: Mapping[str, Decimal]
    cache_write_fraction: Mapping[str, Decimal]

    def __post_init__(self) -> None:
        if self.kind not in ("agent", "compaction"):
            raise ValueError("forecast turn kind must be agent or compaction")
        if type(self.input_delta_tokens) is not int or type(self.output_tokens) is not int or self.output_tokens < 0:
            raise ValueError("turn token forecasts must be integers; output must be nonnegative")
        if set(self.cached_fraction) != set(self.cache_write_fraction) or not self.cached_fraction:
            raise ValueError("cache fractions must name the configured providers")
        for tag in self.cached_fraction:
            cached, written = self.cached_fraction[tag], self.cache_write_fraction[tag]
            if any(not value.is_finite() or value < 0 or value > 1 for value in (cached, written)) or cached + written > 1:
                raise ValueError("cache fractions must be finite, nonnegative, and sum to at most one")


@dataclass(frozen=True)
class MultiBoundaryForecast:
    turns: tuple[MultiBoundaryTurnForecast, ...]
    attempts: int

    def __post_init__(self) -> None:
        if type(self.attempts) is not int or self.attempts < 1:
            raise ValueError("boundary attempts must be a positive integer")
        if not self.turns or self.turns[0].kind != "agent" or self.turns[0].input_delta_tokens != 0:
            raise ValueError("boundary forecast needs a first agent turn with zero input delta")

    def remaining_tokens(self, first_prompt_tokens: int, provider: str, *, cold_first: bool,
                         output_cap: int | None = None) -> RemainingTokens:
        uncached = cached = written = output = 0
        for index, turn in enumerate(self.turns):
            prompt = first_prompt_tokens + turn.input_delta_tokens
            if prompt < 0:
                raise ValueError("forecasted prompt size is negative")
            read_fraction = Decimal(0) if cold_first and index == 0 else turn.cached_fraction[provider]
            write_fraction = turn.cache_write_fraction[provider]
            read, write = int(prompt * read_fraction), int(prompt * write_fraction)
            cached += read
            written += write
            uncached += prompt - read - write
            output += min(turn.output_tokens, output_cap) if output_cap is not None else turn.output_tokens
        return RemainingTokens(uncached, cached, written, output, len(self.turns))


class MultiBoundaryCompactionAwarePolicy:
    """Reconsider either routing direction at every post-compaction boundary."""

    name = "compaction_aware_multi"

    def __init__(self, providers: Sequence[str], initial_provider: str, tokens_per_byte: Decimal,
                 boundaries: Sequence[MultiBoundaryForecast], prices: Mapping[str, TokenPrices],
                 margin_usd: Decimal, max_switches: int | None = None) -> None:
        providers = tuple(providers)
        if (len(providers) != 2 or len(set(providers)) != 2 or
                not all(isinstance(tag, str) and tag for tag in providers)):
            raise ValueError("multi-boundary policy needs two distinct provider tags")
        if initial_provider not in providers:
            raise ValueError("initial_provider must be one of the configured providers")
        if set(prices) != set(providers):
            raise ValueError("multi-boundary policy needs prices for exactly both providers")
        if not isinstance(tokens_per_byte, Decimal) or not tokens_per_byte.is_finite() or tokens_per_byte <= 0:
            raise ValueError("tokens_per_byte must be finite and positive")
        if not boundaries:
            raise ValueError("multi-boundary policy needs at least one boundary")
        for boundary in boundaries:
            for turn in boundary.turns:
                if set(turn.cached_fraction) != set(providers):
                    raise ValueError("cache fractions must name exactly both providers")
        if not margin_usd.is_finite() or margin_usd < 0:
            raise ValueError("adaptive margin must be finite and nonnegative")
        if max_switches is not None and (type(max_switches) is not int or max_switches < 0):
            raise ValueError("max_switches must be null or a nonnegative integer")
        self.providers, self.initial_provider = providers, initial_provider
        self.tokens_per_byte, self.boundaries = tokens_per_byte, tuple(boundaries)
        self.prices, self.margin_usd, self.max_switches = dict(prices), margin_usd, max_switches
        self.boundaries_evaluated = 0
        self.switches = 0
        self._lock = threading.Lock()

    def _base_estimates(self, boundary_index: int, current: str, other: str,
                        switches: int, forecast: MultiBoundaryForecast) -> dict[str, Any]:
        return {"boundary_index": boundary_index, "current_provider": current,
                "other_provider": other, "stay_tokens": None, "switch_tokens": None,
                "stay_cost_usd": None, "switch_cost_usd": None,
                "margin_usd": str(self.margin_usd), "remaining_turns": len(forecast.turns),
                "switches_so_far": switches, "max_switches": self.max_switches}

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        current = state.current_provider
        if current not in self.providers:
            raise ValueError("multi-boundary policy requires a configured current provider")
        if request.kind != "agent" or not request.first_post_compaction:
            return RoutingDecision(current, self.name, "stay_between_compactions")
        with self._lock:
            self.boundaries_evaluated += 1
            boundary_index = self.boundaries_evaluated
            switches = self.switches
            forecast = self.boundaries[min(boundary_index - 1, len(self.boundaries) - 1)]
            other = self.providers[1] if current == self.providers[0] else self.providers[0]
            estimates = self._base_estimates(boundary_index, current, other, switches, forecast)
            if self.max_switches is not None and switches >= self.max_switches:
                return RoutingDecision(current, self.name, "max_switches_reached", estimates=estimates)
            try:
                size_bytes = serialized_context_bytes(request.body)
            except (TypeError, ValueError, UnicodeEncodeError):
                estimates["input_token_estimator"] = "ceil_serialized_context_bytes_times_calibrated_ratio"
                return RoutingDecision(current, self.name, "prompt_size_unavailable", estimates=estimates)
            first_tokens = int((size_bytes * self.tokens_per_byte).to_integral_value(rounding=ROUND_CEILING))
            output_cap = None
            for key in ("max_tokens", "max_completion_tokens"):
                if key in request.body:
                    cap = request.body[key]
                    if type(cap) is not int or cap < 0:
                        raise ValueError("output cap must be a nonnegative integer")
                    output_cap = cap if output_cap is None else min(output_cap, cap)
            estimates.update({"prompt_size_bytes": size_bytes,
                              "input_token_estimator": "ceil_serialized_context_bytes_times_calibrated_ratio",
                              "tokens_per_byte": str(self.tokens_per_byte),
                              "estimated_first_prompt_tokens": first_tokens,
                              "pi_estimated_tokens_after": state.pi_estimated_tokens_after})
            try:
                stay_tokens = forecast.remaining_tokens(first_tokens, current, cold_first=False,
                                                        output_cap=output_cap)
                switch_tokens = forecast.remaining_tokens(first_tokens, other, cold_first=True,
                                                          output_cap=output_cap)
            except (KeyError, ValueError):
                return RoutingDecision(current, self.name, "forecast_out_of_range", estimates=estimates)
            stay = estimate_remaining_cost(stay_tokens, self.prices[current])
            switch = estimate_remaining_cost(switch_tokens, self.prices[other])
            estimates.update({"stay_tokens": vars(stay_tokens), "switch_tokens": vars(switch_tokens),
                              "stay_cost_usd": str(stay), "switch_cost_usd": str(switch)})
            if stay - switch > self.margin_usd:
                self.switches += 1
                return RoutingDecision(other, self.name, "switch_after_compaction", estimates=estimates)
            return RoutingDecision(current, self.name, "savings_below_margin", estimates=estimates)


def load_multi_boundary_policy(path: Path, model: str) -> MultiBoundaryCompactionAwarePolicy:
    """Load and strictly validate a compaction_aware_multi/v1 config."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema") != "compaction_aware_multi/v1":
        raise ValueError("multi-boundary config must use schema compaction_aware_multi/v1")
    expected = {"schema", "model", "providers", "initial_provider", "margin_usd",
                "tokens_per_byte", "max_switches", "prices", "boundaries"}
    if set(config) != expected:
        raise ValueError("multi-boundary config has missing or unknown fields")
    if config.get("model") != model:
        raise ValueError("multi-boundary config model differs from the gateway model")
    providers = config.get("providers")
    if (not isinstance(providers, list) or len(providers) != 2 or
            not all(isinstance(tag, str) and tag for tag in providers) or providers[0] == providers[1]):
        raise ValueError("providers must contain two distinct nonempty strings")
    providers_tuple = tuple(providers)

    def decimal(value: Any, label: str) -> Decimal:
        if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
            raise ValueError(f"{label} must be a decimal")
        try:
            return Decimal(str(value))
        except ArithmeticError as exc:
            raise ValueError(f"{label} must be a decimal") from exc

    raw_prices = config.get("prices")
    if not isinstance(raw_prices, dict) or set(raw_prices) != set(providers_tuple):
        raise ValueError("prices must name exactly both providers")
    prices = {}
    price_fields = ("uncached_input", "cached_read", "cache_write", "output", "request")
    for tag in providers_tuple:
        values = raw_prices[tag]
        if not isinstance(values, dict) or set(values) != set(price_fields):
            raise ValueError("each price object must contain the five token price fields")
        prices[tag] = TokenPrices(*(decimal(values[field], field) for field in price_fields))
    raw_boundaries = config.get("boundaries")
    if not isinstance(raw_boundaries, list) or not raw_boundaries:
        raise ValueError("boundaries must be a nonempty array")
    boundaries = []
    for raw_boundary in raw_boundaries:
        if not isinstance(raw_boundary, dict) or set(raw_boundary) != {"turns", "attempts"}:
            raise ValueError("each boundary must contain turns and attempts")
        raw_turns = raw_boundary["turns"]
        if not isinstance(raw_turns, list):
            raise ValueError("boundary turns must be an array")
        turns = []
        for turn in raw_turns:
            required = {"kind", "input_delta_tokens", "output_tokens", "cached_fraction", "cache_write_fraction"}
            if not isinstance(turn, dict) or set(turn) != required:
                raise ValueError("each turn must contain kind, token counts, and provider fractions")
            cached, written = turn["cached_fraction"], turn["cache_write_fraction"]
            if not isinstance(cached, dict) or not isinstance(written, dict) or set(cached) != set(providers_tuple) or set(written) != set(providers_tuple):
                raise ValueError("turn fractions must name exactly both providers")
            turns.append(MultiBoundaryTurnForecast(
                turn["kind"], turn["input_delta_tokens"], turn["output_tokens"],
                {tag: decimal(cached[tag], "cached_fraction") for tag in providers_tuple},
                {tag: decimal(written[tag], "cache_write_fraction") for tag in providers_tuple}))
        boundaries.append(MultiBoundaryForecast(tuple(turns), raw_boundary["attempts"]))
    return MultiBoundaryCompactionAwarePolicy(
        providers_tuple, config.get("initial_provider"), decimal(config.get("tokens_per_byte"), "tokens_per_byte"),
        boundaries, prices, decimal(config.get("margin_usd"), "margin_usd"), config.get("max_switches"))


@dataclass(frozen=True)
class SwitchDecision:
    chosen: Candidate
    stay_cost_usd: Decimal
    switch_cost_usd: Decimal
    margin_usd: Decimal

    @property
    def switched(self) -> bool:
        return self.stay_cost_usd - self.switch_cost_usd > self.margin_usd


def choose_after_compaction(
    current: Candidate,
    alternative: Candidate,
    current_tokens: RemainingTokens,
    alternative_tokens: RemainingTokens,
    current_prices: TokenPrices,
    alternative_prices: TokenPrices,
    margin_usd: Decimal = Decimal("0"),
) -> SwitchDecision:
    """Switch only if projected savings exceed a pre-registered margin.

    The caller must include the alternative's cache rebuild in its forecast.
    This method performs no API call and never uses future observed usage.
    """

    if current == alternative:
        raise ValueError("current and alternative must differ")
    if margin_usd < 0:
        raise ValueError("margin cannot be negative")
    stay = estimate_remaining_cost(current_tokens, current_prices)
    switch = estimate_remaining_cost(alternative_tokens, alternative_prices)
    chosen = alternative if stay - switch > margin_usd else current
    return SwitchDecision(chosen, stay, switch, margin_usd)


# --------------------------------------------------------------------------
# Compaction-aware router: provider decisions happen only at compactions.
# One implementation serves both the live gateway (CompactionAwareRouterPolicy)
# and the offline simulator (routing_experiment.simulate), so what is evaluated
# offline is exactly what runs live.

@dataclass(frozen=True)
class RouterPrices:
    """USD per million tokens."""
    input: float
    cached: float
    output: float


@dataclass(frozen=True)
class RouterPrior:
    ttft: float  # mean TTFT (s) on warm requests
    heavy_ttft: float  # mean TTFT (s) on uncached-heavy requests (compaction, cold starts)
    spt: float  # mean decode seconds per output token


@dataclass(frozen=True)
class RouterForecast:
    agent_output: float  # mean output tokens of an agent turn
    compaction_output: float  # mean output tokens of a compaction call
    warm_cached_frac: float  # mean cached share of a warm agent prompt
    growth: float  # mean prompt tokens added per agent turn within a segment


class CompactionAwareRouter:
    """Decision core of the compaction-aware policy (no gateway types).

    Starts the agent on `start`. At each compaction it makes two decisions,
    both minimizing forecast cost + lam * latency:
      * compaction_provider(): where to run the compaction call itself (one
        uncached request; it does not move the agent's provider);
      * segment_provider(): where the agent runs until the next compaction,
        decided on the first agent request after the compaction, when
        switching costs nothing in cache. Its first request is cold, the rest
        warm; each is priced component by component.
    Latency estimate = prior mean + residual. The residual is an EWMA (weight
    alpha) of observed minus prior TTFT and seconds/token, decaying toward 0
    as exp(-elapsed / tau), and projected forward with the same decay.
    Observations between compactions never cause a switch; they inform the
    next compaction's decisions.
    """

    def __init__(self, providers: Sequence[str], prices: Mapping[str, Any], priors: Mapping[str, Any],
                 forecast: Any, threshold: int, lam: float, start: str, alpha: float = 0.2,
                 tau: float = 120.0, cold_cached: int = 512, heavy_uncached: int = 3000) -> None:
        providers = list(providers)
        if len(providers) < 2 or len(set(providers)) != len(providers):
            raise ValueError("router needs at least two distinct providers")
        if start not in providers:
            raise ValueError("start must be one of the providers")
        if set(prices) < set(providers) or set(priors) < set(providers):
            raise ValueError("router needs prices and latency priors for every provider")
        if not (lam >= 0 and tau > 0 and 0 < alpha <= 1 and threshold > 0):
            raise ValueError("router needs lam >= 0, tau > 0, 0 < alpha <= 1, threshold > 0")
        self.providers, self.prices, self.priors, self.fc = providers, prices, priors, forecast
        self.threshold, self.lam, self.start = threshold, lam, start
        self.alpha, self.tau, self.cold, self.heavy_uncached = alpha, tau, cold_cached, heavy_uncached
        self.reset()

    def reset(self) -> None:
        self.res = {p: [0.0, 0.0, -math.inf] for p in self.providers}  # ttft, spt residuals; time seen
        self.seg = self.start
        self.now = 0.0

    def observe(self, provider: str, ttft: float | None, spt: float | None, heavy: bool, now: float) -> None:
        self.now = now
        if provider not in self.res:
            return
        r, pr = self.res[provider], self.priors[provider]
        k = self._decay(provider, now)
        if ttft is not None:
            r[0] = r[0] * k + self.alpha * (ttft - (pr.heavy_ttft if heavy else pr.ttft) - r[0] * k)
        if spt is not None:
            r[1] = r[1] * k + self.alpha * (spt - pr.spt - r[1] * k)
        r[2] = now

    def _decay(self, p: str, now: float) -> float:
        last = self.res[p][2]
        return 0.0 if last == -math.inf else math.exp(-max(0.0, now - last) / self.tau)

    def _resid(self, p: str, horizon_s: float) -> tuple[float, float]:
        """Residuals averaged over the coming horizon, decaying as they go."""
        k = self._decay(p, self.now)
        avg = 1.0 if horizon_s <= 0 else self.tau / horizon_s * (1 - math.exp(-horizon_s / self.tau))
        return self.res[p][0] * k * avg, self.res[p][1] * k * avg

    def segment_len(self, prompt: int) -> int:
        return max(1, math.ceil((self.threshold - prompt) / max(self.fc.growth, 1.0)))

    def score_segment(self, p: str, prompt: int, m: int) -> float:
        """Closed form over m agent requests with prompts prompt + k * growth; the first is cold."""
        pr, f, out, g = self.prices[p], self.fc.warm_cached_frac, self.fc.agent_output, self.fc.growth
        prior = self.priors[p]
        total_prompt = m * prompt + g * m * (m - 1) / 2
        cached = f * total_prompt + min(self.cold, prompt) - f * prompt
        cost = ((total_prompt - cached) * pr.input + cached * pr.cached + m * out * pr.output) / 1_000_000
        base = m * (prior.ttft + out * prior.spt)
        if prompt - min(self.cold, prompt) > self.heavy_uncached:
            base += prior.heavy_ttft - prior.ttft
        rt, rs = self._resid(p, base)
        return cost + self.lam * max(base + m * (rt + out * rs), 0.0)

    def score_compaction(self, p: str, prompt: int) -> float:
        pr, prior, out = self.prices[p], self.priors[p], self.fc.compaction_output
        cost = (prompt * pr.input + out * pr.output) / 1_000_000
        base = prior.heavy_ttft + out * prior.spt
        rt, rs = self._resid(p, base)
        return cost + self.lam * max(base + rt + out * rs, 0.0)

    def compaction_provider(self, prompt: int, now: float) -> tuple[str, dict[str, float]]:
        self.now = now
        scores = {p: self.score_compaction(p, prompt) for p in self.providers}
        return min(self.providers, key=scores.__getitem__), scores

    def segment_provider(self, prompt: int, now: float) -> tuple[str, dict[str, float]]:
        self.now = now
        m = self.segment_len(prompt)
        scores = {p: self.score_segment(p, prompt, m) for p in self.providers}
        self.seg = min(self.providers, key=scores.__getitem__)
        return self.seg, scores


class CompactionAwareRouterPolicy:
    """Gateway adapter for CompactionAwareRouter.

    Prompt tokens are estimated from the serialized request size with a
    calibrated tokens-per-byte ratio (the same measure the gateway journals).
    The agent's provider changes only on the first agent request after a
    compaction; compaction calls are routed on their own.
    """

    name = "compaction_aware_router"

    def __init__(self, router: CompactionAwareRouter, tokens_per_byte: float, clock=None) -> None:
        if not tokens_per_byte > 0:
            raise ValueError("tokens_per_byte must be positive")
        import time
        self.router, self.tokens_per_byte = router, tokens_per_byte
        self.clock = clock or time.monotonic
        self.t0 = self.clock()
        self._lock = threading.Lock()

    @property
    def start(self) -> str:
        return self.router.start

    def _now(self) -> float:
        return self.clock() - self.t0

    def _prompt_tokens(self, request: RequestInfo, state: RoutingState) -> int | None:
        try:
            return math.ceil(serialized_context_bytes(request.body) * self.tokens_per_byte)
        except (TypeError, ValueError, UnicodeEncodeError):
            return state.pi_estimated_tokens_after

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        with self._lock:
            agent = self.router.seg
            if request.kind == "compaction":
                tokens = self._prompt_tokens(request, state)
                if tokens is None:
                    return RoutingDecision(agent, self.name, "compaction_prompt_size_unavailable")
                provider, scores = self.router.compaction_provider(tokens, self._now())
                return RoutingDecision(provider, self.name, "route_compaction_call",
                                       estimates={"prompt_tokens": tokens, "agent_provider": agent,
                                                  "scores": scores})
            if not request.first_post_compaction:
                return RoutingDecision(agent, self.name, "stay_between_compactions")
            tokens = self._prompt_tokens(request, state)
            if tokens is None:
                return RoutingDecision(agent, self.name, "prompt_size_unavailable")
            provider, scores = self.router.segment_provider(tokens, self._now())
            return RoutingDecision(provider, self.name,
                                   "switch_after_compaction" if provider != agent else "stay_after_compaction",
                                   estimates={"prompt_tokens": tokens, "previous_agent_provider": agent,
                                              "segment_requests": self.router.segment_len(tokens),
                                              "scores": scores})

    def observe(self, provider: str | None, outcome: Mapping[str, Any]) -> None:
        if provider is None or outcome.get("status") != "completed":
            return
        ttft = upstream_ttft_s(outcome)
        spt = None
        first, last, out = outcome.get("first_delta_s"), outcome.get("last_delta_s"), outcome.get("completion_tokens")
        if (isinstance(first, (int, float)) and isinstance(last, (int, float)) and isinstance(out, int)
                and out >= 50 and last > first):
            spt = (last - first) / out
        prompt, cached = outcome.get("prompt_tokens"), outcome.get("cached_tokens") or 0
        heavy = outcome.get("kind") == "compaction" or (
            isinstance(prompt, int) and prompt - cached > self.router.heavy_uncached)
        with self._lock:
            self.router.observe(provider, ttft, spt, heavy, self._now())


def load_router_policy(path: Path, model: str) -> CompactionAwareRouterPolicy:
    """Load and strictly validate a compaction_aware_router/v1 config."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "compaction_aware_router/v1":
        raise ValueError("router config must have schema compaction_aware_router/v1")
    if data.get("model") != model:
        raise ValueError("router config model does not match --model")

    def num(value: Any, label: str, *, positive: bool = False) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} must be a finite nonnegative number")
        if positive and value <= 0:
            raise ValueError(f"{label} must be positive")
        return float(value)

    providers = data.get("providers")
    if not isinstance(providers, list) or not all(isinstance(p, str) and p for p in providers):
        raise ValueError("providers must be a list of endpoint tags")
    prices = {p: RouterPrices(*(num(data["prices"][p][k], f"prices.{p}.{k}") for k in ("input", "cached", "output")))
              for p in providers}
    priors = {p: RouterPrior(*(num(data["priors"][p][k], f"priors.{p}.{k}", positive=True)
                               for k in ("ttft", "heavy_ttft", "spt"))) for p in providers}
    f = data["forecast"]
    forecast = RouterForecast(num(f["agent_output"], "forecast.agent_output"),
                              num(f["compaction_output"], "forecast.compaction_output"),
                              num(f["warm_cached_frac"], "forecast.warm_cached_frac"),
                              num(f["growth"], "forecast.growth", positive=True))
    if forecast.warm_cached_frac > 1:
        raise ValueError("forecast.warm_cached_frac must be at most 1")
    router = CompactionAwareRouter(
        providers, prices, priors, forecast, int(num(data["threshold_tokens"], "threshold_tokens", positive=True)),
        num(data["lambda_usd_per_s"], "lambda_usd_per_s"), data.get("start_provider"),
        alpha=num(data["alpha"], "alpha", positive=True), tau=num(data["tau_s"], "tau_s", positive=True),
        cold_cached=int(num(data["cold_cached_tokens"], "cold_cached_tokens")),
        heavy_uncached=int(num(data["heavy_uncached_tokens"], "heavy_uncached_tokens")))
    return CompactionAwareRouterPolicy(router, num(data["tokens_per_byte"], "tokens_per_byte", positive=True))
