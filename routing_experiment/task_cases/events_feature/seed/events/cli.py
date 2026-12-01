"""Command-line entry point for querying an event store."""

from __future__ import annotations

from typing import Sequence

from .store import EventStore


def main(argv: Sequence[str], store: EventStore) -> str:
    """See docs/SPEC.md, section "Command line". Returns the rendered output."""
    raise NotImplementedError
