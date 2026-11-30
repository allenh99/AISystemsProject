"""Live routing baselines and compaction-aware provider selection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Protocol

from .core import Candidate


@dataclass(frozen=True)
class RoutingState:
    # Selected endpoint, not a claim about the actual serving provider.
    current_provider: str | None
    active_compaction_id: str | None = None
    pending_boundary_id: str | None = None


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


class RoutingPolicy(Protocol):
    name: str

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision: ...


@dataclass(frozen=True)
class FixedPolicy:
    provider: str
    name: str = field(default="fixed", init=False)

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        return RoutingDecision(self.provider, self.name, "fixed_provider")


@dataclass(frozen=True)
class NativeStickyPolicy:
    name: str = field(default="native_sticky", init=False)

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        return RoutingDecision(None, self.name, "delegate_to_openrouter")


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
        context = {k: request.body[k] for k in ("messages", "tools", "response_format") if k in request.body}
        size = len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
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
    )


@dataclass(frozen=True)
class CompactionAwarePolicy:
    """Use frozen, route-specific remaining-cost forecasts at a compaction boundary.

    The switch forecast must include the alternative's first cold request and
    any cache-write premium. No live usage or future task outcome enters choose().
    """

    from_provider: str
    to_provider: str
    stay_tokens: RemainingTokens
    switch_tokens: RemainingTokens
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
        if request.kind != "agent" or not request.first_post_compaction:
            return RoutingDecision(current, self.name, "stay_between_compactions")
        if current == self.to_provider:
            return RoutingDecision(current, self.name, "already_on_alternative")

        stay = estimate_remaining_cost(self.stay_tokens, self.prices[self.from_provider])
        switch = estimate_remaining_cost(self.switch_tokens, self.prices[self.to_provider])
        chosen = self.to_provider if stay - switch > self.margin_usd else current
        return RoutingDecision(chosen, self.name,
                               "switch_after_compaction" if chosen != current else "savings_below_margin",
                               estimates={"stay_cost_usd": str(stay),
                                          "switch_cost_usd": str(switch),
                                          "margin_usd": str(self.margin_usd)})


def load_compaction_aware_policy(path: Path, model: str) -> CompactionAwarePolicy:
    """Load a pre-registered forecast; never infer one from the live task run."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("adaptive config must be an object")
    if config.get("model") != model:
        raise ValueError("adaptive config model differs from the gateway model")

    def tokens(key: str) -> RemainingTokens:
        values = config[key]
        if not isinstance(values, dict):
            raise ValueError(f"{key} must be an object")
        return RemainingTokens(*(values[field] for field in
                                 ("uncached_input", "cached_read", "cache_write", "output")))

    def prices(tag: str) -> TokenPrices:
        values = config["prices"][tag]
        if not isinstance(values, dict):
            raise ValueError(f"prices for {tag} must be an object")
        return TokenPrices(*(Decimal(str(values[field])) for field in
                             ("uncached_input", "cached_read", "cache_write", "output")))

    from_provider, to_provider = config["from_provider"], config["to_provider"]
    return CompactionAwarePolicy(from_provider, to_provider,
                                 tokens("stay_tokens"), tokens("switch_tokens"),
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
