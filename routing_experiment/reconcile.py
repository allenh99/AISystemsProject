"""Resolve pending generation charges from a journal without replaying requests."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .openrouter import OpenRouterClient
from .telemetry import Journal, billing_fields


def pending_requests(paths: list[Path], accept_inline: bool = False) -> dict[str, dict[str, Any]]:
    requests: dict[str, dict[str, Any]] = {}
    resolved: set[str] = set()
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except ValueError:
                # An interrupted final write may leave a partial last row.
                if index == len(lines) - 1:
                    continue
                raise ValueError(f"invalid journal row {index + 1} in {path}") from None
            request_id = row.get("request_id")
            if not request_id:
                continue
            state = requests.setdefault(request_id, {})
            for key in ("request_id", "run_id", "generation_id"):
                if row.get(key) is not None:
                    state[key] = row[key]
            if row.get("billing_status") == "resolved" and row.get("cost_usd") is not None:
                resolved.add(request_id)
            # The response already carried the exact charge: nothing to wait for (opt-in,
            # because only the /generation lookup confirms the served provider and model).
            if accept_inline and row.get("event") == "request_finished" and row.get("inline_cost_usd") is not None:
                resolved.add(request_id)
    return {key: row for key, row in requests.items() if key not in resolved}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journals", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New billing journal; original files are preserved")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY")
    client = OpenRouterClient(key)
    try:
        pending = pending_requests(args.journals)
        with Journal(args.output) as journal:
            for row in pending.values():
                generation_id = row.get("generation_id")
                metadata = client.generation_metadata(generation_id) if generation_id else {}
                journal.write("billing", **row, **billing_fields(metadata))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(pending)} billing checks; requests without generation IDs remain pending.")


if __name__ == "__main__":
    main()
