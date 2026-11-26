"""Metadata-only Pi/gateway synchronization for one run; no summarization logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class SynchronizationError(ValueError):
    pass


@dataclass
class CompactionTracker:
    run_id: str
    required: bool = False
    bridge_id: str | None = None
    active_id: str | None = None
    pending_id: str | None = None
    invalid: bool = False
    history: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def reject(self, message: str) -> None:
        self.invalid = True
        raise SynchronizationError(message)

    def event(self, event: dict[str, Any]) -> bool:
        """Return False for exact duplicates. Caller serializes events and requests."""
        allowed = {"run_id", "bridge_id", "event", "compaction_id", "reason", "tokens_before",
                   "estimated_tokens_after", "aborted", "will_retry"}
        if set(event) - allowed or event.get("run_id") != self.run_id:
            raise ValueError("invalid event fields or run ID")
        bridge = event.get("bridge_id")
        if not isinstance(bridge, str) or not bridge or len(bridge) > 128:
            raise ValueError("bridge ID is required")
        if self.invalid:
            raise SynchronizationError("run synchronization is invalid; start a new run")
        kind = event.get("event")
        if kind == "bridge_ready":
            if set(event) != {"run_id", "bridge_id", "event"}:
                raise ValueError("unexpected bridge registration fields")
            if self.bridge_id and self.bridge_id != bridge:
                self.reject("a different Pi session is already attached to this run")
            duplicate = self.bridge_id == bridge
            self.bridge_id, self.required = bridge, True
            return not duplicate
        if self.bridge_id != bridge:
            self.reject("compaction event has no matching bridge registration")
        if kind not in ("started", "succeeded", "failed"):
            raise ValueError("unknown compaction event")
        ident = event.get("compaction_id")
        if not isinstance(ident, str) or not ident or len(ident) > 128:
            raise ValueError("compaction ID is required")
        if event.get("reason") not in ("manual", "threshold", "overflow"):
            raise ValueError("compaction reason is required")
        for key in ("tokens_before", "estimated_tokens_after"):
            if key in event and (type(event[key]) is not int or event[key] < 0):
                raise ValueError("token estimates must be nonnegative integers")
        for key in ("aborted", "will_retry"):
            if key in event and type(event[key]) is not bool:
                raise ValueError("compaction flags must be boolean")
        key = (ident, kind)
        if key in self.history:
            if self.history[key] != event:
                self.reject("conflicting duplicate compaction event")
            return False
        if kind == "started":
            if self.active_id or self.pending_id or any(k[0] == ident for k in self.history):
                self.reject("overlapping compaction or unconsumed boundary")
            self.active_id = ident
        else:
            if self.active_id != ident:
                self.reject("terminal event does not match active compaction")
            if self.history[(ident, "started")]["reason"] != event["reason"]:
                self.reject("compaction reason changed during the attempt")
            self.active_id = None
            self.pending_id = ident if kind == "succeeded" else None
        self.history[key] = dict(event)
        return True

    def check_request(self, headers: Mapping[str, str]) -> None:
        if self.invalid:
            raise SynchronizationError("run synchronization is invalid; start a new run")
        if not self.required and not headers.get("X-Routing-Bridge-Id"):
            return
        if not self.bridge_id:
            raise SynchronizationError("waiting for Pi compaction bridge registration")
        expected = {"X-Routing-Run-Id": self.run_id, "X-Routing-Bridge-Id": self.bridge_id,
                    "X-Routing-Phase": "compaction" if self.active_id else "agent",
                    "X-Routing-Compaction-Id": self.active_id or ""}
        if any(headers.get(key, "") != value for key, value in expected.items()):
            self.reject("request phase does not match acknowledged compaction state")
