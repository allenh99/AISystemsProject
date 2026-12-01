"""In-memory ledger of parsed entries."""

from __future__ import annotations

from datetime import date
from typing import Iterable

from .parser import Entry


class Ledger:
    def __init__(self, entries: Iterable[Entry] = ()) -> None:
        self.entries = list(entries)

    def add(self, entry: Entry) -> None:
        self.entries.append(entry)

    def balance(self, category: str | None = None, start: date | None = None,
                end: date | None = None) -> int:
        """Sum of cents for matching entries."""
        wanted = category.strip().lower() if category is not None else None
        total = 0
        for entry in self.entries:
            if wanted is not None and entry.category != wanted:
                continue
            if start is not None and entry.day < start:
                continue
            if end is not None and entry.day > end:
                continue
            total += entry.cents
        return total

    def categories(self) -> list[str]:
        return sorted({entry.category for entry in self.entries})
