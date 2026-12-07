"""Parse ledger CSV lines of the form: date,category,amount[,note]."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

from .money import parse_amount


@dataclass(frozen=True)
class Entry:
    day: date
    category: str
    cents: int
    note: str = ""


def parse_line(line: str) -> Entry:
    parts = line.rstrip("\n").split(",")
    if len(parts) < 3:
        raise ValueError(f"expected at least 3 fields: {line!r}")
    day = date.fromisoformat(parts[0].strip())
    category = parts[1].strip().lower()
    cents = parse_amount(parts[2])
    note = parts[3].strip() if len(parts) > 3 else ""
    return Entry(day, category, cents, note)


def parse_lines(lines: Iterable[str]) -> list[Entry]:
    entries = []
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        entries.append(parse_line(line))
    return entries
