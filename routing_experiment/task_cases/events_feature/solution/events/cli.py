"""Command-line entry point for querying an event store."""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Sequence

from .format import to_json, to_table
from .store import EventStore


def _day(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid date: {text!r}") from None


def _limit(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid limit: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("limit must be nonnegative")
    return value


def main(argv: Sequence[str], store: EventStore) -> str:
    """See docs/SPEC.md, section "Command line". Returns the rendered output."""
    parser = argparse.ArgumentParser(prog="events")
    parser.add_argument("--tag")
    parser.add_argument("--since", type=_day)
    parser.add_argument("--until", type=_day)
    parser.add_argument("--limit", type=_limit)
    parser.add_argument("--format", choices=("table", "json"), default="table")
    args = parser.parse_args(list(argv))
    events = store.query(tag=args.tag, since=args.since, until=args.until, limit=args.limit)
    return to_json(events) if args.format == "json" else to_table(events)
