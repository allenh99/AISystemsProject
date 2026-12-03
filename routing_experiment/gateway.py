"""One-run, localhost OpenRouter gateway with transparent streaming and billing logs."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from .compaction import CompactionTracker, SynchronizationError
from .openrouter import OpenRouterClient
from .policy import (CompactionAwarePlaceholder, CompactionAwarePolicy, CompactionAwareRouterPolicy, FixedPolicy,
                     MultiBoundaryCompactionAwarePolicy,
                     NativeStickyPolicy, RecentLatencyPolicy, RequestInfo, RequestPricePolicy,
                     RoutingDecision, RoutingPolicy, RoutingState, load_compaction_aware_policy,
                     load_multi_boundary_policy, load_request_prices, load_router_policy,
                     serialized_context_bytes)
from .telemetry import Journal, billing_fields, pinned_provider, usage_fields


class StreamObserver:
    """Observe SSE without modifying forwarded bytes or retaining model text."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.buffer = b""
        self.data: list[bytes] = []
        self.generation_id: str | None = None
        self.inline_provider: str | None = None
        self.usage: dict[str, Any] = usage_fields(None)
        self.first: dict[str, float] = {}
        self.last_delta_s: float | None = None
        self.done = False
        self.upstream_error = False
        self.parse_errors = 0

    def observe(self, event: dict[str, Any]) -> None:
        if isinstance(event.get("id"), str):
            self.generation_id = event["id"]
        if isinstance(event.get("provider"), str):  # upstream name, when OpenRouter sends it
            self.inline_provider = event["provider"]
        if isinstance(event.get("usage"), dict):
            self.usage = usage_fields(event["usage"])
        if event.get("error"):
            self.upstream_error = True
        elapsed = time.monotonic() - self.started
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            fields = {"text": delta.get("content"),
                      "reasoning": delta.get("reasoning") or delta.get("reasoning_content") or delta.get("reasoning_details"),
                      "tool": any((call.get("function") or {}).get("name") or
                                  (call.get("function") or {}).get("arguments")
                                  for call in delta.get("tool_calls") or [])}
            for kind, value in fields.items():
                if value:
                    self.first.setdefault(kind, elapsed)
                    self.last_delta_s = elapsed
            if choice.get("finish_reason") == "error":
                self.upstream_error = True

    def feed(self, chunk: bytes) -> None:
        self.buffer += chunk
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                self.data.append(line[5:].removeprefix(b" "))
            elif not line and self.data:
                payload = b"\n".join(self.data)
                self.data = []
                if payload == b"[DONE]":
                    self.done = True
                else:
                    try:
                        event = json.loads(payload)
                        if not isinstance(event, dict):
                            raise ValueError("SSE data must be an object")
                        self.observe(event)
                    except (ValueError, TypeError, AttributeError):
                        self.parse_errors += 1
            # Comments and event/id/retry lines are intentionally ignored.
        if len(self.buffer) + sum(map(len, self.data)) > 2 * 1024 * 1024:
            raise ValueError("upstream SSE event exceeds observation limit")


def unwrap_policy(policy: RoutingPolicy) -> RoutingPolicy:
    """Follow `wrapped` links so type-based gateway rules see the real policy."""
    seen = set()
    while hasattr(policy, "wrapped") and id(policy) not in seen:
        seen.add(id(policy))
        policy = policy.wrapped
    return policy


def append_instruction(messages: list[Any], instruction: str) -> None:
    """Add 'Additional focus: ...' to the last user message, as Pi's customInstructions do."""
    text = f"\n\nAdditional focus: {instruction}"
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = content + text
                return
            if isinstance(content, list):
                for part in reversed(content):
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        part["text"] += text
                        return
                content.append({"type": "text", "text": text.lstrip()})
                return
    raise ValueError("compaction request has no user message")


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, address: tuple[str, int], *, client: OpenRouterClient, journal: Journal,
                 model: str, provider: str | None, run_id: str, token: str,
                 policy: RoutingPolicy | None = None, require_compaction_events: bool = False,
                 summary_instruction: str | None = None) -> None:
        if address[0] != "127.0.0.1":
            raise ValueError("gateway binds only to 127.0.0.1")
        if not all((model, run_id, token)):
            raise ValueError("model, run ID, and local gateway token are required")
        self.client, self.journal = client, journal
        # Appended to compaction requests the way Pi appends its own customInstructions
        # (which auto-compaction never sets), e.g. to bound the summary's length.
        self.summary_instruction = summary_instruction
        self.model, self.provider, self.run_id, self.token = model, provider, run_id, token
        # The agent's provider; self.provider is wherever the last request went. They
        # differ only while a compaction call is dispatched away from the agent.
        self.agent_provider = provider
        self.policy = policy or (FixedPolicy(provider) if provider else NativeStickyPolicy())
        # Wrappers (e.g. the task harness's request limit) must not hide the policy type.
        self.base_policy = unwrap_policy(self.policy)
        adaptive = isinstance(self.base_policy, (CompactionAwarePolicy, MultiBoundaryCompactionAwarePolicy,
                                                 CompactionAwareRouterPolicy, CompactionAwarePlaceholder))
        if adaptive and not provider:
            raise ValueError("adaptive routing requires an initial provider")
        if isinstance(self.base_policy, CompactionAwarePolicy) and provider != self.base_policy.from_provider:
            raise ValueError("initial provider must match the adaptive policy config")
        if (isinstance(self.base_policy, MultiBoundaryCompactionAwarePolicy) and
                provider != self.base_policy.initial_provider):
            raise ValueError("initial provider must match the multi-boundary policy config")
        if isinstance(self.base_policy, CompactionAwareRouterPolicy) and provider != self.base_policy.start:
            raise ValueError("initial provider must match the router config start_provider")
        self.compaction = CompactionTracker(run_id, required=require_compaction_events or
                                            adaptive)
        self.adaptive_decision_made = False
        self.run_lock = threading.Lock()
        self.billing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="billing")
        super().__init__(address, GatewayHandler)

    def route_request(self, body: dict[str, Any]) -> tuple[RoutingDecision, RequestInfo]:
        """Choose once per accepted request, then apply only routing fields."""
        pending_id = self.compaction.pending_id
        pi_after = (self.compaction.history.get((pending_id, "succeeded"), {}).get("estimated_tokens_after")
                    if pending_id else None)
        state = RoutingState(self.agent_provider, self.compaction.active_id, pending_id,
                             self.adaptive_decision_made, pi_after, last_dispatched_provider=self.provider)
        info = RequestInfo(body, kind="compaction" if state.active_compaction_id else "agent",
                           compaction_id=state.active_compaction_id or state.pending_boundary_id,
                           first_post_compaction=state.pending_boundary_id is not None)
        decision = self.policy.choose(info, state)
        body["session_id"] = self.run_id
        if info.kind == "compaction" and self.summary_instruction:
            append_instruction(body["messages"], self.summary_instruction)
        if decision.provider:
            body["provider"] = pinned_provider(decision.provider)
        elif decision.allowed_providers:
            # No provider.order: OpenRouter documents that order disables sticky routing.
            body["provider"] = {"only": list(decision.allowed_providers)}
        else:
            body.pop("provider", None)
        self.provider = decision.provider
        if info.kind == "agent":
            self.agent_provider = decision.provider
        if isinstance(self.base_policy, CompactionAwarePolicy) and info.kind == "agent" and info.first_post_compaction:
            self.adaptive_decision_made = True
        self.compaction.pending_id = None
        return decision, info

    def record_billing(self, request_id: str, generation_id: str) -> None:
        try:
            metadata = self.client.generation_metadata(generation_id)
        except Exception:
            metadata = {}
        self.journal.write("billing", run_id=self.run_id, request_id=request_id,
                           generation_id=generation_id, **billing_fields(metadata))

    def server_close(self) -> None:
        super().server_close()
        self.billing.shutdown(wait=True)


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GatewayServer
    max_body_bytes = 16 * 1024 * 1024

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self.server.client.timeout_s)

    def log_message(self, *_: object) -> None:
        # Base handler logs URLs/errors to stderr; the journal is our only log.
        pass

    def json_response(self, status: int, value: dict[str, Any]) -> None:
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.json_response(200, {"status": "ok", "run_id": self.server.run_id})
        else:
            self.json_response(404, {"error": "unknown route"})

    def do_POST(self) -> None:
        if self.path not in ("/v1/chat/completions", "/events"):
            self.json_response(404, {"error": "unknown route"})
            return
        expected = f"Bearer {self.server.token}"
        if not secrets.compare_digest(self.headers.get("Authorization", ""), expected):
            self.json_response(401, {"error": "invalid gateway token"})
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("chunked request bodies are not supported")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1:
                raise ValueError("one Content-Length is required")
            length = int(lengths[0])
            if not 0 < length <= self.max_body_bytes:
                raise ValueError("invalid request body length")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete request body")
            body = json.loads(raw)
            if self.path == "/events":
                if not isinstance(body, dict):
                    raise ValueError("event must be an object")
                self.handle_event(body)
                return
            if not isinstance(body, dict) or body.get("model") != self.server.model:
                raise ValueError("request must use the configured model")
            if "models" in body or "route" in body:
                raise ValueError("model fallback routing is not supported")
            if not isinstance(body.get("messages"), list) or not body["messages"]:
                raise ValueError("messages must be a nonempty array")
            if "stream" in body and not isinstance(body["stream"], bool):
                raise ValueError("stream must be boolean")
        except (ValueError, OSError):
            self.json_response(400, {"error": "invalid or unsupported request"})
            return
        # Pi can start its next turn as soon as it sees [DONE], just before the
        # previous handler finishes journaling. Allow that short handoff while
        # still rejecting a genuinely overlapping generation.
        if not self.server.run_lock.acquire(timeout=1.0):
            self.json_response(409, {"error": "a generation is already active for this run"})
            return
        try:
            try:
                self.server.compaction.check_request(self.headers)
            except SynchronizationError as exc:
                self.server.journal.write("synchronization_error", run_id=self.server.run_id,
                                          reason=str(exc), invalid=self.server.compaction.invalid)
                self.json_response(409, {"error": str(exc)})
                return
            self.forward(body)
        finally:
            self.server.run_lock.release()

    def handle_event(self, body: dict[str, Any]) -> None:
        # Pi can see [DONE] just before the previous handler finishes journaling.
        # Wait for that handler instead of racing the compaction state transition.
        if not self.server.run_lock.acquire(timeout=self.server.client.timeout_s):
            self.json_response(409, {"error": "generation still active; event was not applied"})
            return
        try:
            try:
                changed = self.server.compaction.event(body)
            except (ValueError, SynchronizationError) as exc:
                self.server.journal.write("synchronization_error", run_id=self.server.run_id,
                                          reason=str(exc), invalid=self.server.compaction.invalid)
                self.json_response(409, {"error": str(exc)})
                return
            if changed:
                self.server.journal.write("pi_event", **{k: v for k, v in body.items() if k != "event"},
                                          pi_event=body["event"])
            self.json_response(200, {"status": "accepted" if changed else "duplicate",
                                     "run_id": self.server.run_id, "protocol": 1})
        finally:
            self.server.run_lock.release()

    def forward(self, body: dict[str, Any]) -> None:
        server = self.server
        request_id = uuid4().hex
        started = time.monotonic()
        observer = StreamObserver(started)
        previous_provider = server.agent_provider
        try:
            decision, info = server.route_request(body)
        except ValueError as exc:
            self.json_response(400, {"error": str(exc)})
            return
        common = {"run_id": server.run_id, "request_id": request_id,
                  "model": server.model, "requested_provider": decision.provider,
                  "policy": decision.policy, "kind": info.kind, "compaction_id": info.compaction_id,
                  "first_post_compaction": info.first_post_compaction}
        # previous_provider / switched describe the agent's provider. A compaction call
        # sent elsewhere is not a switch; it is flagged by compaction_routed_away.
        server.journal.write("routing_decision", **common, previous_provider=previous_provider,
                              switched=(info.kind == "agent" and decision.provider != previous_provider
                                        and previous_provider is not None),
                              compaction_routed_away=(info.kind == "compaction" and previous_provider is not None
                                                      and decision.provider != previous_provider),
                              reason=decision.reason, implemented=decision.implemented,
                              estimates=dict(decision.estimates),
                              allowed_providers=list(decision.allowed_providers) or None)
        # prompt_bytes uses the same measure as the compaction-aware policy, so pairing it
        # with billed prompt_tokens calibrates that policy's tokens_per_byte.
        server.journal.write("request_started", **common, stream=body.get("stream", False),
                             prompt_bytes=serialized_context_bytes(body))
        url = urlsplit(server.client.base_url)
        connection: http.client.HTTPConnection | None = None
        response_started = False
        status = "upstream_error"
        http_status = None
        error_type = None
        first_byte_s = None
        dispatch_s = None
        try:
            connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            connection = connection_type(url.hostname, url.port, timeout=server.client.timeout_s)
            encoded = json.dumps(body).encode()
            dispatch_s = time.monotonic() - started
            connection.request("POST", url.path.rstrip("/") + "/chat/completions", encoded, {
                "Authorization": f"Bearer {server.client.api_key}", "Content-Type": "application/json",
                "Accept": "text/event-stream" if body.get("stream") else "application/json",
                "Accept-Encoding": "identity",
            })
            upstream = connection.getresponse()
            http_status = upstream.status
            self.send_response(upstream.status)
            self.send_header("Content-Type", upstream.getheader("Content-Type", "application/json"))
            self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-cache")
            if upstream.getheader("Retry-After") is not None:
                self.send_header("Retry-After", upstream.getheader("Retry-After"))
            self.end_headers()
            self.close_connection = True
            response_started = True
            streaming = "text/event-stream" in upstream.getheader("Content-Type", "")
            nonstream = bytearray()
            while True:
                chunk = upstream.read1(8192)
                if not chunk:
                    break
                if first_byte_s is None:
                    first_byte_s = time.monotonic() - started
                if streaming:
                    previous_id = observer.generation_id
                    observer.feed(chunk)
                    if observer.generation_id and not previous_id:
                        server.journal.write("generation_identified", **common, generation_id=observer.generation_id)
                else:
                    nonstream.extend(chunk)
                    if len(nonstream) > self.max_body_bytes:
                        raise ValueError("upstream JSON exceeds limit")
                self.wfile.write(chunk)
                self.wfile.flush()
            if not streaming:
                try:
                    observer.observe(json.loads(nonstream))
                except (ValueError, TypeError, AttributeError):
                    observer.parse_errors += 1
            if upstream.status >= 400 or observer.upstream_error:
                status = "upstream_error"
            elif observer.parse_errors or (streaming and not observer.done):
                status = "incomplete"
            else:
                status = "completed"
        except (BrokenPipeError, ConnectionResetError):
            status = "disconnected"
        except Exception as exc:
            error_type = type(exc).__name__
            status = "timeout" if isinstance(exc, TimeoutError) else "transport_error"
            if not response_started:
                try:
                    self.json_response(502, {"error": "upstream request failed", "request_id": request_id})
                except OSError:
                    pass
        finally:
            if connection:
                connection.close()
            # Close the client response before any billing network operation.
            self.close_connection = True
            first_delta_s = min(observer.first.values()) if observer.first else None
            observe = getattr(server.policy, "observe", None)
            if observe is not None:
                try:
                    observe(decision.provider, {**observer.usage, "status": status, "dispatch_s": dispatch_s,
                                                "first_delta_s": first_delta_s, "last_delta_s": observer.last_delta_s,
                                                "response_time_s": time.monotonic() - started,
                                                "kind": info.kind, "first_post_compaction": info.first_post_compaction,
                                                "generation_id": observer.generation_id})
                except Exception as exc:  # a learning policy must never break journaling
                    server.journal.write("policy_observe_error", **common, error_type=type(exc).__name__)
            server.journal.write("request_finished", **common, generation_id=observer.generation_id,
                inline_provider=observer.inline_provider,
                status=status, http_status=http_status, error_type=error_type,
                dispatch_s=dispatch_s, first_byte_s=first_byte_s,
                first_delta_s=first_delta_s,
                first_text_s=observer.first.get("text"), first_reasoning_s=observer.first.get("reasoning"),
                first_tool_s=observer.first.get("tool"), last_delta_s=observer.last_delta_s,
                response_time_s=time.monotonic() - started, parse_errors=observer.parse_errors,
                billing_status="pending", **observer.usage)
            if observer.generation_id:
                server.billing.submit(server.record_billing, request_id, observer.generation_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument("--provider", help="Exact fixed OpenRouter endpoint slug")
    routing.add_argument("--native-sticky", action="store_true")
    parser.add_argument("--policy", choices=("fixed", "native-sticky", "request-price", "recent-latency",
                                            "compaction-aware", "compaction-aware-multi", "compaction-aware-router",
                                            "compaction-aware-placeholder"))
    parser.add_argument("--allowed-providers",
                        help="Comma-separated endpoint tags: native-sticky routes only within them; "
                             "recent-latency compares them (first tag is tried first)")
    parser.add_argument("--latency-window", type=int, default=5, help="Recent TTFT samples per endpoint")
    parser.add_argument("--latency-prior", action="append", default=[], metavar="TAG=SECONDS",
                        help="Frozen starting TTFT sample for recent-latency (repeatable)")
    parser.add_argument("--initial-provider", help="Starting endpoint for adaptive routing")
    parser.add_argument("--adaptive-config", type=Path, help="Frozen forecasts and prices for compaction-aware routing")
    parser.add_argument("--multi-config", type=Path, help="Segment forecasts and prices for multi-boundary routing")
    parser.add_argument("--router-config", type=Path, help="Frozen config for compaction-aware-router routing")
    parser.add_argument("--pricing-manifest", type=Path, help="Feasibility manifest for request-price routing")
    parser.add_argument("--expected-output-tokens", type=int, default=256)
    parser.add_argument("--require-compaction-events", action="store_true", help="Wait for the Pi bridge before accepting generations")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--timeout-seconds", type=float, default=180)
    args = parser.parse_args()
    key, token = os.environ.get("OPENROUTER_API_KEY"), os.environ.get("ROUTING_GATEWAY_TOKEN")
    if not key or not token:
        parser.error("set OPENROUTER_API_KEY and ROUTING_GATEWAY_TOKEN")
    if not 0 <= args.port <= 65535 or args.timeout_seconds <= 0:
        parser.error("invalid port or timeout")
    name = args.policy or ("fixed" if args.provider else "native-sticky" if args.native_sticky else None)
    try:
        if name is None:
            raise ValueError("select --policy, --provider, or --native-sticky")
        if args.provider and name != "fixed" or args.native_sticky and name != "native-sticky":
            raise ValueError("legacy routing flags conflict with --policy")
        if args.initial_provider and name not in ("compaction-aware", "compaction-aware-multi",
                                                  "compaction-aware-router", "compaction-aware-placeholder"):
            raise ValueError("--initial-provider is only for adaptive routing")
        if args.adaptive_config and name != "compaction-aware":
            raise ValueError("--adaptive-config is only for compaction-aware routing")
        if args.multi_config and name != "compaction-aware-multi":
            raise ValueError("--multi-config is only for compaction-aware-multi routing")
        if args.router_config and name != "compaction-aware-router":
            raise ValueError("--router-config is only for compaction-aware-router routing")
        if args.pricing_manifest and name != "request-price":
            raise ValueError("--pricing-manifest is only for request-price routing")
        allowed = tuple(tag.strip() for tag in args.allowed_providers.split(",")) if args.allowed_providers else ()
        if allowed and name not in ("native-sticky", "recent-latency"):
            raise ValueError("--allowed-providers is only for native-sticky or recent-latency routing")
        if args.latency_prior and name != "recent-latency":
            raise ValueError("--latency-prior is only for recent-latency routing")
        provider = args.provider
        manifest_hash = None
        adaptive_config_hash = None
        if name == "fixed":
            if not provider:
                raise ValueError("fixed routing requires --provider")
            policy = FixedPolicy(provider)
        elif name == "native-sticky":
            policy = NativeStickyPolicy(allowed)
        elif name == "recent-latency":
            if not allowed:
                raise ValueError("recent-latency requires --allowed-providers")
            priors = {}
            for item in args.latency_prior:
                tag, sep, seconds = item.rpartition("=")
                if not sep or not tag:
                    raise ValueError("--latency-prior must look like TAG=SECONDS")
                priors[tag] = float(seconds)
            policy = RecentLatencyPolicy(allowed, args.latency_window, priors)
        elif name == "request-price":
            if not args.pricing_manifest:
                raise ValueError("request-price requires --pricing-manifest")
            policy = RequestPricePolicy(load_request_prices(args.pricing_manifest, args.model), args.expected_output_tokens)
            manifest_hash = hashlib.sha256(args.pricing_manifest.read_bytes()).hexdigest()
        elif name == "compaction-aware-placeholder":
            provider = args.initial_provider
            if not provider:
                raise ValueError("adaptive placeholder requires --initial-provider")
            policy = CompactionAwarePlaceholder()
        elif name == "compaction-aware":
            provider = args.initial_provider
            if not provider or not args.adaptive_config:
                raise ValueError("compaction-aware routing requires --initial-provider and --adaptive-config")
            policy = load_compaction_aware_policy(args.adaptive_config, args.model)
            if provider != policy.from_provider:
                raise ValueError("--initial-provider must match adaptive config from_provider")
            adaptive_config_hash = hashlib.sha256(args.adaptive_config.read_bytes()).hexdigest()
        elif name == "compaction-aware-router":
            if not args.router_config:
                raise ValueError("compaction-aware-router routing requires --router-config")
            policy = load_router_policy(args.router_config, args.model)
            provider = args.initial_provider or policy.start
            if provider != policy.start:
                raise ValueError("--initial-provider must match router config start_provider")
            adaptive_config_hash = hashlib.sha256(args.router_config.read_bytes()).hexdigest()
        else:
            provider = args.initial_provider
            if not provider or not args.multi_config:
                raise ValueError("compaction-aware-multi routing requires --initial-provider and --multi-config")
            policy = load_multi_boundary_policy(args.multi_config, args.model)
            if provider != policy.initial_provider:
                raise ValueError("--initial-provider must match multi config initial_provider")
            adaptive_config_hash = hashlib.sha256(args.multi_config.read_bytes()).hexdigest()
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))
    client = OpenRouterClient(key, timeout_s=args.timeout_seconds)
    try:
        with Journal(args.journal) as journal:
            with GatewayServer(("127.0.0.1", args.port), client=client, journal=journal,
                               model=args.model, provider=provider, policy=policy,
                               run_id=args.run_id, token=token,
                               require_compaction_events=args.require_compaction_events) as server:
                journal.write("gateway_started", run_id=args.run_id, model=args.model,
                              requested_provider=provider, policy=policy.name, port=server.server_port,
                              require_compaction_events=server.compaction.required,
                              pricing_manifest_sha256=manifest_hash,
                              adaptive_config_sha256=adaptive_config_hash,
                              allowed_providers=list(allowed) or None,
                              latency_window=policy.window if isinstance(policy, RecentLatencyPolicy) else None,
                              latency_priors=policy.priors if isinstance(policy, RecentLatencyPolicy) else None,
                              expected_output_tokens=args.expected_output_tokens if name == "request-price" else None,
                              prices={slug: {"input": str(p.input), "output": str(p.output), "request": str(p.request)}
                                      for slug, p in policy.prices.items()} if isinstance(policy, RequestPricePolicy) else None)
                print(f"Gateway ready at http://127.0.0.1:{server.server_port}/v1", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    print("Stopping gateway; draining in-flight requests and billing lookups.")
    except OSError as exc:
        parser.error(f"could not start gateway: {type(exc).__name__}")


if __name__ == "__main__":
    main()
