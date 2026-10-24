"""Cost-first decision primitives for a future compaction-aware gateway."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .core import Candidate


@dataclass(frozen=True)
class TokenPrices:
    """USD per token, captured from an endpoint price snapshot."""

    uncached_input: Decimal
    cached_read: Decimal
    cache_write: Decimal
    output: Decimal

    def __post_init__(self) -> None:
        if any(value < 0 for value in vars(self).values()):
            raise ValueError("token prices cannot be negative")


@dataclass(frozen=True)
class RemainingTokens:
    """Forecast over all remaining calls, including the first cold call."""

    uncached_input: int
    cached_read: int
    cache_write: int
    output: int

    def __post_init__(self) -> None:
        if any(value < 0 for value in vars(self).values()):
            raise ValueError("forecast token counts cannot be negative")


def estimate_remaining_cost(tokens: RemainingTokens, prices: TokenPrices) -> Decimal:
    """Estimate future spend; measured total_cost remains the final authority."""

    return (
        tokens.uncached_input * prices.uncached_input
        + tokens.cached_read * prices.cached_read
        + tokens.cache_write * prices.cache_write
        + tokens.output * prices.output
    )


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
