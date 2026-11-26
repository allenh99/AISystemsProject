"""One-run, localhost OpenRouter gateway with transparent streaming and billing logs."""

from __future__ import annotations

import argparse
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

from .openrouter import OpenRouterClient
from .telemetry import Journal, billing_fields, pinned_provider, usage_fields


class StreamObserver:
    """Observe SSE without modifying forwarded bytes or retaining model text."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.buffer = b""
        self.data: list[bytes] = []
        self.generation_id: str | None = None
        self.usage: dict[str, Any] = usage_fields(None)
        self.first: dict[str, float] = {}
        self.last_delta_s: float | None = None
        self.done = False
        self.upstream_error = False
        self.parse_errors = 0

    def observe(self, event: dict[str, Any]) -> None:
        if isinstance(event.get("id"), str):
            self.generation_id = event["id"]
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


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, address: tuple[str, int], *, client: OpenRouterClient, journal: Journal,
                 model: str, provider: str | None, run_id: str, token: str) -> None:
        if address[0] != "127.0.0.1":
            raise ValueError("gateway binds only to 127.0.0.1")
        if not all((model, run_id, token)):
            raise ValueError("model, run ID, and local gateway token are required")
        self.client, self.journal = client, journal
        self.model, self.provider, self.run_id, self.token = model, provider, run_id, token
        self.run_lock = threading.Lock()
        self.billing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="billing")
        super().__init__(address, GatewayHandler)

    def route_request(self, body: dict[str, Any]) -> str:
        """Apply this run's routing fields and return the policy name for logging."""
        body["session_id"] = self.run_id
        if self.provider:
            body["provider"] = pinned_provider(self.provider)
            return "fixed"
        body.pop("provider", None)
        return "native_sticky"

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
        if self.path != "/v1/chat/completions":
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
        # A gateway belongs to one sequential agent run. Reject accidental overlap.
        if not self.server.run_lock.acquire(blocking=False):
            self.json_response(409, {"error": "a generation is already active for this run"})
            return
        try:
            self.forward(body)
        finally:
            self.server.run_lock.release()

    def forward(self, body: dict[str, Any]) -> None:
        server = self.server
        request_id = uuid4().hex
        started = time.monotonic()
        observer = StreamObserver(started)
        policy = server.route_request(body)
        common = {"run_id": server.run_id, "request_id": request_id,
                  "model": server.model, "requested_provider": server.provider,
                  "policy": policy}
        server.journal.write("request_started", **common, stream=body.get("stream", False))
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
            server.journal.write("request_finished", **common, generation_id=observer.generation_id,
                status=status, http_status=http_status, error_type=error_type,
                dispatch_s=dispatch_s, first_byte_s=first_byte_s,
                first_delta_s=min(observer.first.values()) if observer.first else None,
                first_text_s=observer.first.get("text"), first_reasoning_s=observer.first.get("reasoning"),
                first_tool_s=observer.first.get("tool"), last_delta_s=observer.last_delta_s,
                response_time_s=time.monotonic() - started, parse_errors=observer.parse_errors,
                billing_status="pending", **observer.usage)
            if observer.generation_id:
                server.billing.submit(server.record_billing, request_id, observer.generation_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    routing = parser.add_mutually_exclusive_group(required=True)
    routing.add_argument("--provider", help="Exact fixed OpenRouter endpoint slug")
    routing.add_argument("--native-sticky", action="store_true")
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
    client = OpenRouterClient(key, timeout_s=args.timeout_seconds)
    try:
        with Journal(args.journal) as journal:
            with GatewayServer(("127.0.0.1", args.port), client=client, journal=journal,
                               model=args.model, provider=args.provider,
                               run_id=args.run_id, token=token) as server:
                journal.write("gateway_started", run_id=args.run_id, model=args.model,
                              requested_provider=args.provider, port=server.server_port)
                print(f"Gateway ready at http://127.0.0.1:{server.server_port}/v1", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    print("Stopping gateway; draining in-flight requests and billing lookups.")
    except OSError as exc:
        parser.error(f"could not start gateway: {type(exc).__name__}")


if __name__ == "__main__":
    main()
