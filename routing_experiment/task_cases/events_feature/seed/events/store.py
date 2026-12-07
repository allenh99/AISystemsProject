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
        raise NotImplementedError
