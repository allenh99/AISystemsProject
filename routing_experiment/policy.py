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
