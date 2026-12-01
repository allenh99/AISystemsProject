"""Discover OpenRouter endpoints and optionally run billable compatibility probes."""

from __future__ import annotations

import argparse
import json
import re
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from .openrouter import OpenRouterClient
from .telemetry import Journal, billing_fields, pinned_provider, usage_fields, utc_now


TOOL = {"type": "function", "function": {
    "name": "add", "description": "Add two integers.",
    "parameters": {"type": "object", "properties": {
        "a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"], "additionalProperties": False},
}}


def select_endpoint(snapshot: dict[str, Any], slug: str) -> dict[str, Any]:
    endpoints = snapshot["data"]["endpoints"]
    matches = [e for e in endpoints if e.get("tag") == slug]
    if len(matches) != 1:
        raise ValueError(f"expected one endpoint with tag {slug!r}; found {len(matches)}")
    # Base slugs can match variants even when a base endpoint also exists.
    if any(str(e.get("tag", "")).startswith(slug + "/") for e in endpoints):
        raise ValueError(f"{slug!r} also matches variants; choose a more specific endpoint tag")
    return matches[0]


def compatibility(endpoint: dict[str, Any], min_context: int, max_tokens: int) -> dict[str, str]:
    context = endpoint.get("context_length")
    output = endpoint.get("max_completion_tokens")
    params = endpoint.get("supported_parameters")
    prices = endpoint.get("pricing") or {}
    return {
        "context": "unknown" if context is None else ("pass" if context >= min_context else "fail"),
        "output_limit": "unknown" if output is None else ("pass" if output >= max_tokens else "fail"),
        "parameters": "unknown" if params is None else (
            "pass" if {"tools", "tool_choice", "max_tokens"}.issubset(params) else "fail"),
        "prices": "pass" if all(prices.get(k) is not None for k in ("prompt", "completion")) else "unknown",
    }


def cache_prefix(marker: str, chars: int) -> str:
    """Synthetic data; character count is deliberately not labeled a token count."""
    header = f"Experiment {marker}. The following is synthetic repository data.\n"
    lines = []
    for i in range(chars // 60 + 1):
        lines.append(f"module_{i:05d}.py: LIMIT_{i:05d} = {i * 17}; test_{i:05d} checks that limit.\n")
    return header + "".join(lines)[:chars]


class Probes:
    def __init__(self, client: OpenRouterClient, journal: Journal, model: str,
                 endpoint: dict[str, Any], max_tokens: int) -> None:
        self.client, self.journal, self.model = client, journal, model
        self.endpoint, self.max_tokens = endpoint, max_tokens
        self.rows: list[dict[str, Any]] = []

    def request(self, phase: str, messages: list[dict[str, Any]], session: str,
                **options: Any) -> dict[str, Any]:
        request_id = uuid4().hex
        common = {"request_id": request_id, "phase": phase, "session_id": session,
                  "model": self.model, "requested_provider": self.endpoint["tag"]}
        body = {"model": self.model, "messages": messages, "session_id": session,
                "provider": pinned_provider(self.endpoint["tag"]), "stream": False,
                "max_tokens": self.max_tokens, **options}
        self.journal.write("request_started", **common)
        start = time.monotonic()
        try:
            response = self.client.chat(body)
        except Exception as exc:
            row = {**common, "status": "request_error", "error_type": type(exc).__name__,
                   # Only the status code from our client's own error format; never free-form text.
                   "http_status": int(m.group(1)) if (m := re.match(r"OpenRouter HTTP (\d{3}) ", str(exc))) else None,
                   "generation_id": None, "cost_usd": None, "billing_status": "pending"}
            self.rows.append(row)
            self.journal.write("request_finished", **row)
            raise
        generation_id = response.get("id")
        row = {**common, "generation_id": generation_id,
               "response_time_s": time.monotonic() - start,
               "status": "upstream_error" if response.get("error") else "completed",
               **usage_fields(response.get("usage")), "cost_usd": None, "billing_status": "pending"}
        self.rows.append(row)
        # Persist the generation ID before a potentially slow/failed billing lookup.
        self.journal.write("request_finished", **row)
        try:
            metadata = self.client.generation_metadata(generation_id) if generation_id else {}
        except Exception:
            metadata = {}
        row.update(billing_fields(metadata))
        if row["cached_tokens"] is None:
            row["cached_tokens"] = metadata.get("native_tokens_cached")
        self.journal.write("billing", request_id=request_id, generation_id=generation_id,
                           **billing_fields(metadata))
        return response

    def tool_probe(self) -> bool:
        session = uuid4().hex
        messages = [{"role": "user", "content": f"Probe {session}. Call add with a=17 and b=25."}]
        response = self.request("tool_call", messages, session, tools=[TOOL],
                                tool_choice={"type": "function", "function": {"name": "add"}})
        choices = response.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        calls = message.get("tool_calls") or []
        if len(calls) != 1:
            return False
        call = calls[0]
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments", ""))
        except (ValueError, TypeError):
            return False
        if function.get("name") != "add" or not call.get("id") or arguments != {"a": 17, "b": 25}:
            return False
        messages += [message, {"role": "tool", "tool_call_id": call["id"], "content": "42"},
                     {"role": "user", "content": "Reply with only the integer returned by the tool."}]
        response = self.request("tool_result", messages, session, tools=[TOOL], tool_choice="none")
        choices = response.get("choices") or []
        return bool(choices and str(choices[0].get("message", {}).get("content", "")).strip() == "42")

    def cache_probe(self, repeats: int, requests: int, chars: int,
                    cache_control: dict[str, Any] | None) -> None:
        for repeat in range(repeats):
            session = uuid4().hex
            prefix = cache_prefix(session, chars)
            content: Any = prefix
            if cache_control is not None:
                content = [{"type": "text", "text": prefix, "cache_control": cache_control}]
            for index in range(requests):
                self.request(f"cache:{repeat}:{index}", [
                    {"role": "system", "content": content},
                    {"role": "user", "content": f"Question {index}: reply only READY."},
                ], session)


def summarize(rows: list[dict[str, Any]], endpoint: dict[str, Any], tool_ok: bool | None) -> dict[str, Any]:
    repeated = [r for r in rows if r["phase"].startswith("cache:") and not r["phase"].endswith(":0")]
    observed = [r.get("cached_tokens") for r in repeated]
    providers = [r.get("actual_provider") for r in rows]
    expected = endpoint.get("provider_name")
    provider_check = "unknown"
    if expected and providers and all(p is not None for p in providers):
        provider_check = "pass" if all(p.casefold() == expected.casefold() for p in providers) else "fail"
    if any(r.get("status") != "completed" for r in rows):
        provider_check = "fail"
    models = [r.get("actual_model") for r in rows]
    model_check = "unknown"
    if models and all(m is not None for m in models):
        model_check = "pass" if all(r["actual_model"] == r["model"] for r in rows) else "fail"
    costs = [r.get("cost_usd") for r in rows]
    total = str(sum((Decimal(str(c)) for c in costs), Decimal(0))) if costs and all(c is not None for c in costs) else None
    return {
        "tool_round_trip": "unknown" if tool_ok is None else ("pass" if tool_ok else "fail"),
        "provider_identity": provider_check,
        "model_identity": model_check,
        "endpoint_identity_note": "Generation provider_name verifies the provider, not a particular region or variant.",
        "cache_reads": "pass" if any(c is not None and c > 0 for c in observed) else "unknown",
        "cache_note": "Positive cache reads required to demonstrate caching; missing or zero reads are inconclusive.",
        "billing": "pass" if total is not None else "unknown",
        "total_cost_usd": total, "request_count": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider-a")
    parser.add_argument("--provider-b")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--endpoint-snapshot", type=Path, help="Use saved discovery JSON (offline without --execute)")
    parser.add_argument("--execute", action="store_true", help="Send billable tool/cache probes")
    parser.add_argument("--min-context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prefix-chars", type=int, default=40000, help="Character count, not token count; tune for cache minimum")
    parser.add_argument("--cache-requests", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cache-control", type=Path, help='JSON cache-control object, e.g. {"type":"ephemeral"}')
    args = parser.parse_args()
    if any(v <= 0 for v in (args.min_context, args.max_tokens, args.prefix_chars, args.repeats)) or args.cache_requests < 2:
        parser.error("positive limits/repeats and at least two cache requests required")
    if bool(args.provider_a) != bool(args.provider_b) or (args.execute and not args.provider_a):
        parser.error("supply both --provider-a and --provider-b for a pair; required with --execute")
    if args.provider_a and args.provider_a == args.provider_b:
        parser.error("choose two distinct endpoint tags")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and (args.execute or not args.endpoint_snapshot):
        parser.error("set OPENROUTER_API_KEY, or use --endpoint-snapshot without --execute")
    client = OpenRouterClient(key or "offline")
    try:
        snapshot = json.loads(args.endpoint_snapshot.read_text()) if args.endpoint_snapshot else client.endpoints(args.model)
        if snapshot["data"]["id"] != args.model:
            raise ValueError("snapshot model ID differs from --model")
        endpoints = [select_endpoint(snapshot, s) for s in (args.provider_a, args.provider_b) if s]
        control = json.loads(args.cache_control.read_text()) if args.cache_control else None
        if control is not None and not isinstance(control, dict):
            raise ValueError("cache-control file must contain an object")
        checks = {e["tag"]: compatibility(e, args.min_context, args.max_tokens) for e in endpoints}
        if args.execute and any(v != "pass" for c in checks.values() for v in c.values()):
            raise ValueError("endpoint compatibility is incomplete; run discovery and inspect before executing")
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    manifest = {"created_at": utc_now(), "model": args.model, "executed": args.execute,
                "snapshot_source": str(args.endpoint_snapshot) if args.endpoint_snapshot else "live",
                "endpoints": endpoints, "compatibility": checks,
                "probe_settings": {"min_context": args.min_context, "max_tokens": args.max_tokens,
                                   "prefix_chars": args.prefix_chars, "repeats": args.repeats,
                                   "cache_requests": args.cache_requests, "cache_control": control},
                "maximum_planned_requests": len(endpoints) * (2 + args.repeats * args.cache_requests)}
    (args.output_dir / "endpoint-snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary: dict[str, Any] = {"executed": args.execute, "endpoints": {}}
    with Journal(args.output_dir / "probe-results.jsonl") as journal:
        for endpoint in endpoints:
            probe = Probes(client, journal, args.model, endpoint, args.max_tokens)
            tool_ok = None
            error = None
            if args.execute:
                try:
                    tool_ok = probe.tool_probe()
                    probe.cache_probe(args.repeats, args.cache_requests, args.prefix_chars, control)
                except Exception as exc:
                    error = type(exc).__name__
                    journal.write("probe_error", requested_provider=endpoint["tag"], error_type=error)
            result = summarize(probe.rows, endpoint, tool_ok)
            result["compatibility"] = checks[endpoint["tag"]]
            result["error_type"] = error
            result["ready_for_cache_study"] = args.execute and error is None and all(
                result[k] == "pass" for k in ("tool_round_trip", "provider_identity", "model_identity", "cache_reads", "billing"))
            summary["endpoints"][endpoint["tag"]] = result
    summary["ready_for_cache_study"] = bool(endpoints) and all(r["ready_for_cache_study"] for r in summary["endpoints"].values())
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    tags = [e.get("tag") for e in snapshot["data"]["endpoints"]]
    print(f"Available endpoint tags: {', '.join(str(t) for t in tags)}")
    print(f"Wrote discovery and probe report to {args.output_dir}")
    if not args.execute:
        print("Discovery only: no generation requests sent.")
    else:
        print(f"Ready for cache study: {summary['ready_for_cache_study']}")
        if not summary["ready_for_cache_study"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
