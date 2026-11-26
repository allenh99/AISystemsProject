"""Local fake-upstream integration tests. No external API or Pi installation needed."""

import http.client
import json
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

from .gateway import GatewayHandler, GatewayServer, StreamObserver
from .openrouter import OpenRouterClient
from .telemetry import Journal


def sse(event):
    return b"data: " + json.dumps(event).encode() + b"\r\n\r\n"


STREAM = (b": keepalive\r\n\r\n" + sse({"id": "gen-test", "choices": [{"delta": {"role": "assistant"}}]}) +
          sse({"id": "gen-test", "choices": [{"delta": {"tool_calls": [
              {"index": 0, "id": "call-test", "type": "function", "function": {"name": "read", "arguments": ""}}]}}]}) +
          sse({"id": "gen-test", "choices": [{"delta": {"tool_calls": [
              {"index": 0, "function": {"arguments": '{"path":"file.py"}'}}]}, "finish_reason": "tool_calls"}]}) +
          sse({"id": "gen-test", "choices": [], "usage": {"prompt_tokens": 100,
              "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 80}}}) + b"data: [DONE]\r\n\r\n")


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((body, self.headers.get("Authorization")))
        mode = self.server.mode
        if mode == "http_error":
            data = b'{"error":{"message":"rejected"}}'
            status, content_type = 429, "application/json"
        elif not body.get("stream"):
            data = json.dumps({"id": "gen-test", "choices": [{"message": {"content": "private response"}}],
                               "usage": {"prompt_tokens": 100, "completion_tokens": 3}}).encode()
            status, content_type = 200, "application/json"
        else:
            data, status, content_type = STREAM, 200, "text/event-stream"
            if mode == "truncated":
                data = STREAM.split(b"data: [DONE]")[0]
            elif mode == "stream_error":
                data = sse({"id": "gen-test", "error": {"message": "private error"}}) + b"data: [DONE]\n\n"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            if mode == "timeout":
                self.server.release.wait(2)
                self.wfile.write(data)
            elif mode == "gated":
                first = data.index(b"data: ")
                self.wfile.write(data[:first])
                self.wfile.flush()
                self.server.release.wait(5)
                self.wfile.write(data[first:])
            else:
                for offset in range(0, len(data), 13):
                    self.wfile.write(data[offset:offset + 13])
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


@contextmanager
def running_gateway(mode="normal", provider="alpha", billing_gate=None):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "events.jsonl"
        with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream, Journal(path) as journal:
            upstream.mode, upstream.calls = mode, []
            upstream.release = threading.Event()
            thread = threading.Thread(target=upstream.serve_forever)
            thread.start()
            client = OpenRouterClient("upstream-secret", base_url=f"http://127.0.0.1:{upstream.server_port}/api/v1", timeout_s=3)
            def metadata(generation_id):
                if billing_gate:
                    billing_gate.wait(5)
                return {"total_cost": 0.012, "provider_name": "Alpha", "model": "same/model"}
            client.generation_metadata = metadata
            try:
                with GatewayServer(("127.0.0.1", 0), client=client, journal=journal, model="same/model",
                                   provider=provider, run_id="run-one", token="local-secret") as gateway:
                    worker = threading.Thread(target=gateway.serve_forever)
                    worker.start()
                    try:
                        yield gateway, upstream, path
                    finally:
                        upstream.release.set()
                        if billing_gate:
                            billing_gate.set()
                        gateway.shutdown()
                        worker.join()
            finally:
                upstream.shutdown()
                thread.join()


def request(gateway, body=None, token="local-secret"):
    client = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=3)
    body = body if body is not None else {"model": "same/model", "messages": [{"role": "user", "content": "private prompt"}], "stream": True}
    client.request("POST", "/v1/chat/completions", json.dumps(body),
                   {"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    return client, client.getresponse()


def wait_rows(path, event):
    for _ in range(100):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if any(row["event"] == event for row in rows):
            return rows
        time.sleep(0.01)
    raise AssertionError(f"missing {event}")


class GatewayTests(unittest.TestCase):
    def test_parser_handles_fragmented_multiline_unicode_and_ignores_role_and_comments(self):
        observer = StreamObserver(time.monotonic())
        observer.feed(b": ping\n\ndata: {\"id\":\"gen\",\n")
        observer.feed(b'data: "choices":[{"delta":{"role":"assistant"}}]}\n\n')
        self.assertEqual(observer.first, {})
        event = sse({"choices": [{"delta": {"reasoning": "think", "content": "caf\u00e9"}}]})
        for byte in event:
            observer.feed(bytes([byte]))
        self.assertEqual(set(observer.first), {"text", "reasoning"})
        self.assertEqual(observer.parse_errors, 0)

    def test_stream_is_byte_identical_and_routes_are_pinned(self):
        with running_gateway() as (gateway, upstream, path):
            body = {"model": "same/model", "messages": [{"role": "user", "content": "private prompt"}],
                    "stream": True, "tools": [{"type": "function", "function": {"name": "read"}}],
                    "provider": {"order": ["wrong"]}, "session_id": "wrong", "temperature": 0}
            client, response = request(gateway, body)
            self.assertEqual(response.status, 200)
            self.assertEqual(response.read(), STREAM)
            client.close()
            rows = wait_rows(path, "billing")
            sent, auth = upstream.calls[0]
            self.assertEqual(sent["messages"], body["messages"])
            self.assertEqual(sent["tools"], body["tools"])
            self.assertEqual(sent["session_id"], "run-one")
            self.assertEqual(sent["provider"], {"order": ["alpha"], "only": ["alpha"], "allow_fallbacks": False})
            self.assertEqual(auth, "Bearer upstream-secret")
            finished = next(r for r in rows if r["event"] == "request_finished")
            self.assertEqual(finished["status"], "completed")
            self.assertEqual(finished["policy"], "fixed")
            self.assertEqual(finished["requested_provider"], "alpha")
            self.assertEqual(finished["cached_tokens"], 80)
            self.assertIsNotNone(finished["first_tool_s"])
            self.assertIsNone(finished["first_text_s"])
            self.assertEqual(rows[-1]["cost_usd"], 0.012)
            log = path.read_text()
            for secret in ("private prompt", "file.py", "local-secret", "upstream-secret"):
                self.assertNotIn(secret, log)

    def test_streaming_is_incremental_and_billing_does_not_block(self):
        billing_gate = threading.Event()
        with running_gateway("gated", billing_gate=billing_gate) as (gateway, upstream, path):
            client, response = request(gateway)
            first = response.read1(8192)
            self.assertIn(b": keepalive", first)
            self.assertFalse(upstream.release.is_set())
            upstream.release.set()
            self.assertEqual(first + response.read(), STREAM)
            client.close()
            rows = wait_rows(path, "request_finished")
            self.assertFalse(any(r["event"] == "billing" for r in rows))
            billing_gate.set()
            wait_rows(path, "billing")

    def test_nonstream_and_native_sticky_preserve_response_and_remove_manual_route(self):
        with running_gateway(provider=None) as (gateway, upstream, path):
            client, response = request(gateway, {"model": "same/model", "messages": [{"role": "user", "content": "hi"}],
                                                "provider": {"order": ["alpha"]}})
            self.assertEqual(json.loads(response.read())["id"], "gen-test")
            client.close()
            self.assertNotIn("provider", upstream.calls[0][0])
            self.assertEqual(upstream.calls[0][0]["session_id"], "run-one")
            row = next(r for r in wait_rows(path, "billing") if r["event"] == "request_finished")
            self.assertIsNone(row["first_delta_s"])
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["policy"], "native_sticky")
            self.assertIsNone(row["requested_provider"])
            self.assertNotIn("private response", path.read_text())

    def test_bad_auth_model_and_overlap_do_not_reach_upstream(self):
        with running_gateway() as (gateway, upstream, path):
            client, response = request(gateway, token="wrong")
            self.assertEqual(response.status, 401)
            response.read(); client.close()
            client, response = request(gateway, {"model": "wrong", "messages": []})
            self.assertEqual(response.status, 400)
            response.read(); client.close()
            gateway.run_lock.acquire()
            try:
                client, response = request(gateway)
                self.assertEqual(response.status, 409)
                response.read(); client.close()
            finally:
                gateway.run_lock.release()
            self.assertEqual(upstream.calls, [])

    def test_errors_and_truncated_streams_are_logged_without_retry(self):
        for mode, expected in (("http_error", "upstream_error"), ("stream_error", "upstream_error"), ("truncated", "incomplete")):
            with self.subTest(mode=mode), running_gateway(mode) as (gateway, upstream, path):
                client, response = request(gateway)
                if mode == "http_error":
                    self.assertEqual(response.status, 429)
                response.read(); client.close()
                row = next(r for r in wait_rows(path, "request_finished") if r["event"] == "request_finished")
                self.assertEqual(row["status"], expected)
                self.assertEqual(len(upstream.calls), 1)
                self.assertNotIn("private error", path.read_text())

    def test_disconnect_retains_generation_id_and_still_reconciles_billing(self):
        with running_gateway() as (gateway, upstream, path):
            handler = GatewayHandler.__new__(GatewayHandler)
            handler.server = gateway
            handler.send_response = handler.send_header = handler.end_headers = Mock()
            handler.wfile = Mock()
            # Permit small early fragments until the ID has reached the observer.
            delivered = bytearray()
            def write(chunk):
                delivered.extend(chunk)
                if b"tool_calls" in delivered:
                    raise BrokenPipeError()
            handler.wfile.write.side_effect = write
            handler.forward({"model": "same/model", "messages": [{"role": "user", "content": "hi"}], "stream": True})
            rows = wait_rows(path, "billing")
            finished = next(r for r in rows if r["event"] == "request_finished")
            self.assertEqual(finished["status"], "disconnected")
            self.assertEqual(finished["generation_id"], "gen-test")

    def test_upstream_inactivity_is_a_timeout_not_a_success_or_retry(self):
        with running_gateway("timeout") as (gateway, upstream, path):
            gateway.client.timeout_s = 0.05
            client, response = request(gateway)
            self.assertEqual(response.read(), b"")
            client.close()
            row = next(r for r in wait_rows(path, "request_finished") if r["event"] == "request_finished")
            self.assertEqual(row["status"], "timeout")
            self.assertEqual(row["billing_status"], "pending")
            self.assertEqual(len(upstream.calls), 1)


if __name__ == "__main__":
    unittest.main()
