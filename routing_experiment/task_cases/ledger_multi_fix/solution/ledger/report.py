"""Monthly report for a ledger."""

from __future__ import annotations

from .ledger import Ledger
from .money import format_amount


def monthly_totals(ledger: Ledger) -> list[tuple[str, int]]:
    totals: dict[str, int] = {}
    for entry in ledger.entries:
        key = f"{entry.day.year:04d}-{entry.day.month:02d}"
        totals[key] = totals.get(key, 0) + entry.cents
    return sorted(totals.items())


def render(ledger: Ledger) -> str:
    return "\n".join(f"{month}  {format_amount(total)}" for month, total in monthly_totals(ledger))
