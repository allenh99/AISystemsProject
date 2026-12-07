"""Event storage and querying."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Event:
    at: datetime
    name: str
    tags: tuple[str, ...] = ()


class EventStore:
    def __init__(self) -> None:
        self._events: list[Event] = []

    def add(self, event: Event) -> None:
        self._events.append(event)

    def all(self) -> list[Event]:
        return list(self._events)

    def query(self, tag: str | None = None, since: datetime | None = None,
              until: datetime | None = None, limit: int | None = None) -> list[Event]:
        """See docs/SPEC.md, section "Querying"."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be nonnegative")
        wanted = tag.lower() if tag is not None else None
        matches = [e for e in sorted(self._events, key=lambda e: e.at)
                   if (wanted is None or wanted in (t.lower() for t in e.tags))
                   and (since is None or e.at >= since)
                   and (until is None or e.at < until)]
        if limit is not None:
            matches = matches[len(matches) - limit:] if limit else []
        return matches
