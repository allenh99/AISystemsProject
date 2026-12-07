"""Render events as a text table or JSON."""

from __future__ import annotations

from typing import Sequence

from .store import Event


def to_table(events: Sequence[Event]) -> str:
    """See docs/SPEC.md, section "Table format"."""
    raise NotImplementedError


def to_json(events: Sequence[Event]) -> str:
    """See docs/SPEC.md, section "JSON format"."""
    raise NotImplementedError
