"""Render events as a text table or JSON."""

from __future__ import annotations

import json
from typing import Sequence

from .store import Event


def to_table(events: Sequence[Event]) -> str:
    """See docs/SPEC.md, section "Table format"."""
    rows = [("TIME", "NAME", "TAGS")]
    rows += [(e.at.strftime("%Y-%m-%d %H:%M"), e.name, ",".join(e.tags)) for e in events]
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    return "\n".join("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
                     for row in rows)


def to_json(events: Sequence[Event]) -> str:
    """See docs/SPEC.md, section "JSON format"."""
    return json.dumps([{"at": e.at.isoformat(), "name": e.name, "tags": list(e.tags)}
                       for e in events], sort_keys=True)
