"""Shared metadata-only, append-only experiment records."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Journal:
    """Create a fresh journal and persist each event before proceeding."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("x", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, event: str, **fields: Any) -> None:
        with self.lock:
            self.stream.write(json.dumps({"event": event, "timestamp": utc_now(), **fields}) + "\n")
            self.stream.flush()
            os.fsync(self.stream.fileno())

    def close(self) -> None:
        self.stream.close()

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def usage_fields(usage: Mapping[str, Any] | None) -> dict[str, Any]:
    usage = usage or {}
    details = usage.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "cache_write_tokens": details.get("cache_write_tokens"),
        # OpenRouter puts the exact charge in usage.cost; it matched the delayed
        # /generation lookup on 306/306 agent calls, so it can stand in for it.
        "inline_cost_usd": (str(usage["cost"]) if isinstance(usage.get("cost"), (int, float))
                            and not isinstance(usage.get("cost"), bool) else None),
    }


def billing_fields(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "actual_provider": metadata.get("provider_name"),
        "actual_model": metadata.get("model"),
        "cost_usd": metadata.get("total_cost"),
        "billing_status": "resolved" if metadata.get("total_cost") is not None else "pending",
        "metadata_cached_tokens": metadata.get("native_tokens_cached"),
    }


def pinned_provider(slug: str) -> dict[str, Any]:
    return {"order": [slug], "only": [slug], "allow_fallbacks": False}
