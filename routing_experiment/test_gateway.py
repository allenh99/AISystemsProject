"""Local fake-upstream integration tests. No external API or Pi installation needed."""

import http.client
import json
import tempfile
import threading
import time
import unittest
from decimal import Decimal
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

from .gateway import GatewayHandler, GatewayServer, StreamObserver
from .openrouter import OpenRouterClient
from .telemetry import Journal
from .policy import (AdaptiveForecast, CompactionAwarePlaceholder, CompactionAwarePolicy,
                     MultiBoundaryCompactionAwarePolicy, MultiBoundaryForecast,
                     MultiBoundaryTurnForecast, NativeStickyPolicy, RecentLatencyPolicy, RequestPricePolicy, RequestPrices,
                     RoutingDecision, TokenPrices, TurnForecast, serialized_context_bytes)
from .test_compaction import event, phase_headers
from .task_harness import RequestLimitPolicy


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
        pinned = (body.get("provider") or {}).get("only") or [None]
        delay = self.server.delays.get(pinned[0], 0)
        if delay:
            time.sleep(delay)  # simulated provider queueing before the first byte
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


# serve_forever() checks for shutdown every 0.5 s by default; with two servers per
# test that wait dominated the suite (about 20 s -> 3 s).
POLL_S = 0.02


@contextmanager
def running_gateway(mode="normal", provider="alpha", billing_gate=None, policy=None, require_events=False):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "events.jsonl"
        with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream, Journal(path) as journal:
            upstream.mode, upstream.calls, upstream.delays = mode, [], {}
            upstream.release = threading.Event()
            thread = threading.Thread(target=upstream.serve_forever, kwargs={"poll_interval": POLL_S})
            thread.start()
            client = OpenRouterClient("upstream-secret", base_url=f"http://127.0.0.1:{upstream.server_port}/api/v1", timeout_s=3)
            def metadata(generation_id):
                if billing_gate:
                    billing_gate.wait(5)
                return {"total_cost": 0.012, "provider_name": "Alpha", "model": "same/model"}
            client.generation_metadata = metadata
            try:
                with GatewayServer(("127.0.0.1", 0), client=client, journal=journal, model="same/model",
                                   provider=provider, run_id="run-one", token="local-secret", policy=policy,
                                   require_compaction_events=require_events) as gateway:
                    worker = threading.Thread(target=gateway.serve_forever, kwargs={"poll_interval": POLL_S})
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


def request(gateway, body=None, token="local-secret", headers=None):
    client = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=3)
    body = body if body is not None else {"model": "same/model", "messages": [{"role": "user", "content": "private prompt"}], "stream": True}
    client.request("POST", "/v1/chat/completions", json.dumps(body),
                   {"Authorization": f"Bearer {token}", "Content-Type": "application/json", **(headers or {})})
    return client, client.getresponse()


def wait_rows(path, event):
    for _ in range(100):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if any(row["event"] == event for row in rows):
            return rows
        time.sleep(0.01)
    raise AssertionError(f"missing {event}")


class GatewayTests(unittest.TestCase):
    def post_event(self, gateway, body, expected=200):
        client = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=3)
        client.request("POST", "/events", json.dumps(body), {"Authorization": "Bearer local-secret"})
        response = client.getresponse()
        self.assertEqual(response.status, expected)
        result = json.loads(response.read())
        client.close()
        return result

    def complete(self, gateway, headers):
        client, response = request(gateway, headers=headers)
        self.assertEqual(response.status, 200)
        self.assertEqual(response.read(), STREAM)
        client.close()

    def test_compaction_boundary_switches_once_with_test_only_policy(self):
        class TestPolicy:
            name = "test_only_boundary_switch"
            def choose(self, info, state):
                return RoutingDecision("beta" if info.first_post_compaction else state.current_provider,
                                       self.name, "test_only")
        with running_gateway(policy=TestPolicy(), require_events=True) as (gateway, upstream, path):
            self.post_event(gateway, event("bridge_ready"))
            self.complete(gateway, phase_headers())
            self.post_event(gateway, event("started"))
            self.complete(gateway, phase_headers("compaction", "c1"))
            self.post_event(gateway, event("succeeded"))
            self.complete(gateway, phase_headers())
            self.assertEqual(self.post_event(gateway, event("succeeded"))["status"], "duplicate")
            self.complete(gateway, phase_headers())
            # Barrier waits for final response journaling without altering state.
            self.post_event(gateway, event("bridge_ready"))
            decisions = [json.loads(line) for line in path.read_text().splitlines() if json.loads(line)["event"] == "routing_decision"]
            self.assertEqual([r["kind"] for r in decisions], ["agent", "compaction", "agent", "agent"])
            self.assertEqual([r["first_post_compaction"] for r in decisions], [False, False, True, False])
            self.assertEqual([call[0]["provider"]["order"] for call in upstream.calls], [["alpha"], ["alpha"], ["beta"], ["beta"]])

    def test_placeholder_requires_bridge_and_never_switches(self):
        with running_gateway(policy=CompactionAwarePlaceholder()) as (gateway, upstream, path):
            client, response = request(gateway)
            self.assertEqual(response.status, 409)
            response.read(); client.close()
            self.assertEqual(upstream.calls, [])
            self.post_event(gateway, event("bridge_ready"))
            self.post_event(gateway, event("started"))
            self.complete(gateway, phase_headers("compaction", "c1"))
            self.post_event(gateway, event("failed", aborted=True))
            self.complete(gateway, phase_headers())
            self.post_event(gateway, event("started", "c2"))
            self.complete(gateway, phase_headers("compaction", "c2"))
            self.post_event(gateway, event("succeeded", "c2"))
            self.complete(gateway, phase_headers())
            self.post_event(gateway, event("bridge_ready"))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            decisions = [r for r in rows if r["event"] == "routing_decision"]
            self.assertTrue(all(r["requested_provider"] == "alpha" and not r["implemented"] for r in decisions))
            self.assertEqual(sum(r["first_post_compaction"] for r in decisions), 1)
            self.assertEqual(decisions[-1]["reason"], "adaptive_policy_not_implemented")

    def test_compaction_aware_policy_requires_bridge_and_switches_at_boundary(self):
        policy = CompactionAwarePolicy(
            "alpha", "beta",
            AdaptiveForecast(Decimal("1"), (TurnForecast(0, 10, Decimal(0), Decimal(0),
                                                        Decimal(0), Decimal(0)),)),
            {"alpha": TokenPrices(Decimal("0.01"), Decimal("0"), Decimal("0"), Decimal("0.01")),
             "beta": TokenPrices(Decimal("0.001"), Decimal("0"), Decimal("0"), Decimal("0.001"))},
            Decimal("0.10"))
        with running_gateway(policy=policy) as (gateway, upstream, path):
            client, response = request(gateway)
            self.assertEqual(response.status, 409)
            response.read(); client.close()
            self.assertEqual(upstream.calls, [])
            self.post_event(gateway, event("bridge_ready"))
            self.complete(gateway, phase_headers())
            self.post_event(gateway, event("started"))
            self.complete(gateway, phase_headers("compaction", "c1"))
            self.post_event(gateway, event("succeeded", estimated_tokens_after=123))
            self.complete(gateway, phase_headers())
            self.complete(gateway, phase_headers())
            self.assertTrue(gateway.adaptive_decision_made)
            self.post_event(gateway, event("started", "c2"))
            self.complete(gateway, phase_headers("compaction", "c2"))
            self.post_event(gateway, event("succeeded", "c2"))
            self.complete(gateway, phase_headers())
            self.post_event(gateway, event("bridge_ready"))
            decisions = [row for row in (json.loads(line) for line in path.read_text().splitlines())
                         if row["event"] == "routing_decision"]
            self.assertEqual([call[0]["provider"]["order"] for call in upstream.calls],
                             [["alpha"], ["alpha"], ["beta"], ["beta"], ["beta"], ["beta"]])
            self.assertEqual([row["first_post_compaction"] for row in decisions],
                             [False, False, True, False, False, True])
            self.assertEqual(decisions[2]["policy"], "compaction_aware")
            self.assertEqual(decisions[2]["reason"], "switch_after_compaction")
            self.assertEqual(decisions[2]["estimates"]["margin_usd"], "0.10")
            self.assertGreater(decisions[2]["estimates"]["prompt_size_bytes"], 0)
            self.assertEqual(decisions[2]["estimates"]["pi_estimated_tokens_after"], 123)
            self.assertEqual(decisions[5]["reason"], "adaptive_decision_already_made")
            self.assertTrue(all(row["implemented"] for row in decisions))
        with self.assertRaisesRegex(ValueError, "initial provider"):
            with running_gateway(provider="beta", policy=policy):
                pass

    def test_multi_boundary_policy_does_not_latch_and_journals_each_boundary(self):
        zero = {"alpha": Decimal(0), "beta": Decimal(0)}
        policy = MultiBoundaryCompactionAwarePolicy(
            ("alpha", "beta"), "alpha", Decimal(1),
            (MultiBoundaryForecast((MultiBoundaryTurnForecast("agent", 0, 0, zero, zero),), 2),
             MultiBoundaryForecast((MultiBoundaryTurnForecast("agent", 0, 2000, zero, zero),), 2)),
            {"alpha": TokenPrices(Decimal("0.01"), Decimal(0), Decimal(0), Decimal(0)),
             "beta": TokenPrices(Decimal("0.001"), Decimal(0), Decimal(0), Decimal("0.01"))},
            Decimal(0))
        body = {"model": "same/model", "messages": [{"role": "user", "content": "x" * 1000}], "stream": True}
        with running_gateway(policy=policy) as (gateway, upstream, path):
            self.post_event(gateway, event("bridge_ready"))
            for ident in ("c1", "c2"):
                self.post_event(gateway, event("started", ident))
                self.complete(gateway, phase_headers("compaction", ident))
                self.post_event(gateway, event("succeeded", ident))
                client, response = request(gateway, body.copy(), headers=phase_headers())
                self.assertEqual(response.read(), STREAM)
                client.close()
            decisions = [row for row in (json.loads(line) for line in path.read_text().splitlines())
                         if row["event"] == "routing_decision" and row["first_post_compaction"]]
            self.assertEqual([row["requested_provider"] for row in decisions], ["beta", "alpha"])
            self.assertEqual([row["estimates"]["boundary_index"] for row in decisions], [1, 2])
            self.assertFalse(gateway.adaptive_decision_made)
        with self.assertRaisesRegex(ValueError, "initial provider"):
            with running_gateway(provider="beta", policy=policy):
                pass


    def test_router_sends_compaction_call_away_without_moving_agent(self):
        from .policy import CompactionAwareRouter, CompactionAwareRouterPolicy, RouterForecast, RouterPrices, RouterPrior
        prices = {"alpha": RouterPrices(1.0, 0.01, 10.0), "beta": RouterPrices(1.0, 1.0, 1.0)}
        priors = {"alpha": RouterPrior(0.5, 0.6, 0.003), "beta": RouterPrior(3.0, 4.0, 0.008)}
        core = CompactionAwareRouter(("alpha", "beta"), prices, priors, RouterForecast(150, 1500, 0.9, 600),
                                     28000, 0.0, "alpha")
        policy = CompactionAwareRouterPolicy(core, 0.25)
        observed = []
        real_observe = policy.observe
        policy.observe = lambda provider, outcome: (observed.append((provider, outcome)), real_observe(provider, outcome))
        big = {"model": "same/model", "messages": [{"role": "user", "content": "x" * 40000}], "stream": True}
        with running_gateway(policy=policy) as (gateway, upstream, path):
            self.post_event(gateway, event("bridge_ready"))
            self.complete(gateway, phase_headers())
            self.post_event(gateway, event("started", "c1"))
            client, response = request(gateway, dict(big), headers=phase_headers("compaction", "c1"))
            self.assertEqual(response.read(), STREAM)
            client.close()
            self.assertEqual(gateway.agent_provider, "alpha")
            self.post_event(gateway, event("succeeded", "c1"))
            self.complete(gateway, phase_headers())
            self.complete(gateway, phase_headers())
            rows = wait_rows(path, "request_finished")
            decisions = [r for r in rows if r["event"] == "routing_decision"]
            pinned = [(b.get("provider") or {}).get("only") for b, _ in upstream.calls]
        self.assertEqual([d["requested_provider"] for d in decisions], ["alpha", "beta", "alpha", "alpha"])
        self.assertEqual([d["reason"] for d in decisions][1:3], ["route_compaction_call", "stay_after_compaction"])
        self.assertEqual([d["switched"] for d in decisions], [False] * 4)
        self.assertEqual([d["compaction_routed_away"] for d in decisions], [False, True, False, False])
        self.assertEqual(pinned, [["alpha"], ["beta"], ["alpha"], ["alpha"]])
        self.assertEqual(gateway.agent_provider, "alpha")
        provider, outcome = observed[1]
        self.assertEqual((provider, outcome["kind"]), ("beta", "compaction"))
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "first_delta_s", "last_delta_s",
                    "dispatch_s", "response_time_s"):
            self.assertIn(key, outcome)
        with self.assertRaisesRegex(ValueError, "start_provider"):
            with running_gateway(provider="beta", policy=policy):
                pass

    def test_compaction_aware_stay_decision_is_not_revisited(self):
        policy = CompactionAwarePolicy(
            "alpha", "beta",
            AdaptiveForecast(Decimal("1"), (TurnForecast(0, 0, Decimal("0.5"), Decimal(0),
                                                        Decimal(0), Decimal(0)),)),
            {"alpha": TokenPrices(Decimal("0.01"), Decimal("0.001"), Decimal(0), Decimal(0)),
             "beta": TokenPrices(Decimal("0.005"), Decimal(0), Decimal(0), Decimal(0))},
            Decimal("0.5"))
        # The task harness wraps every policy in RequestLimitPolicy; the gateway must still
        # recognize the compaction-aware policy so its decide-once rule applies.
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                self._check_stay_decision_is_not_revisited(
                    RequestLimitPolicy(policy, 50) if wrapped else policy)
        with self.assertRaisesRegex(ValueError, "initial provider"):
            with running_gateway(provider="beta", policy=RequestLimitPolicy(policy, 50)):
                pass

    def _check_stay_decision_is_not_revisited(self, policy):
        with running_gateway(policy=policy) as (gateway, upstream, path):
            self.post_event(gateway, event("bridge_ready"))
            self.post_event(gateway, event("started"))
            self.complete(gateway, phase_headers("compaction", "c1"))
            self.post_event(gateway, event("succeeded"))
            self.complete(gateway, phase_headers())
            self.assertTrue(gateway.adaptive_decision_made)
            self.post_event(gateway, event("started", "c2"))
            self.complete(gateway, phase_headers("compaction", "c2"))
            self.post_event(gateway, event("succeeded", "c2"))
            body = {"model": "same/model", "messages": [{"role": "user", "content": "x" * 2000}], "stream": True}
            client, response = request(gateway, body, headers=phase_headers())
            self.assertEqual(response.read(), STREAM)
            client.close()
            self.post_event(gateway, event("bridge_ready"))
            decisions = [row for row in (json.loads(line) for line in path.read_text().splitlines())
                         if row["event"] == "routing_decision"]
            self.assertEqual(decisions[1]["reason"], "savings_below_margin")
            self.assertEqual(decisions[-1]["reason"], "adaptive_decision_already_made")
            self.assertTrue(all(call[0]["provider"]["order"] == ["alpha"] for call in upstream.calls))

    def test_missed_compaction_end_rejects_request_before_upstream(self):
        with running_gateway(require_events=True) as (gateway, upstream, path):
            self.post_event(gateway, event("bridge_ready"))
            self.post_event(gateway, event("started"))
            client, response = request(gateway, headers=phase_headers())
            self.assertEqual(response.status, 409)
            response.read(); client.close()
            self.assertEqual(upstream.calls, [])
            self.assertTrue(gateway.compaction.invalid)

    def test_price_policy_routes_actual_requests_and_logs_forecasts(self):
        policy = RequestPricePolicy({
            "alpha": RequestPrices(Decimal("0.001"), Decimal("0.1")),
            "beta": RequestPrices(Decimal("0.01"), Decimal("0.001")),
        }, expected_output_tokens=100)
        with running_gateway(provider=None, policy=policy) as (gateway, upstream, path):
            self.post_event(gateway, event("bridge_ready"))
            for content in ("hi", "x" * 20000):
                client, response = request(gateway, {"model": "same/model", "stream": True,
                    "messages": [{"role": "user", "content": content}]}, headers=phase_headers())
                self.assertEqual(response.read(), STREAM)
                client.close()
                self.post_event(gateway, event("bridge_ready"))
            self.assertEqual([call[0]["provider"]["order"] for call in upstream.calls], [["beta"], ["alpha"]])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            decisions = [r for r in rows if r["event"] == "routing_decision"]
            self.assertEqual([r["switched"] for r in decisions], [False, True])
            self.assertEqual(decisions[1]["policy"], "request_price")
            self.assertEqual(set(decisions[1]["estimates"]["estimated_costs_usd"]), {"alpha", "beta"})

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

    def test_observer_keeps_inline_cost_and_provider_from_the_final_chunk(self):
        observer = StreamObserver(time.monotonic())
        observer.feed(sse({"id": "gen-1", "provider": "DeepInfra", "choices": [{"delta": {"content": "x"}}]}))
        observer.feed(sse({"id": "gen-1", "choices": [], "usage": {
            "prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0002877771,
            "prompt_tokens_details": {"cached_tokens": 4}}}))
        self.assertEqual((observer.inline_provider, observer.usage["inline_cost_usd"], observer.usage["cached_tokens"]),
                         ("DeepInfra", "0.0002877771", 4))
        bare = StreamObserver(time.monotonic())
        bare.feed(sse({"id": "gen-2", "usage": {"prompt_tokens": 1, "cost": True}}))
        self.assertEqual((bare.inline_provider, bare.usage["inline_cost_usd"]), (None, None))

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

    def test_native_sticky_within_allowed_sends_only_without_order(self):
        policy = NativeStickyPolicy(("alpha", "beta"))
        with running_gateway(provider=None, policy=policy) as (gateway, upstream, path):
            self.complete(gateway, None)
            self.complete(gateway, None)
            wait_rows(path, "billing")
            for body, _ in upstream.calls:
                self.assertEqual(body["provider"], {"only": ["alpha", "beta"]})
                self.assertEqual(body["session_id"], "run-one")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            decisions = [r for r in rows if r["event"] == "routing_decision"]
            self.assertEqual([r["allowed_providers"] for r in decisions], [["alpha", "beta"]] * 2)
            self.assertTrue(all(r["requested_provider"] is None and not r["switched"] for r in decisions))
            # Request size uses the compaction-aware policy's own measure, for tokens_per_byte calibration.
            started = [r for r in rows if r["event"] == "request_started"]
            self.assertEqual([r["prompt_bytes"] for r in started],
                             [serialized_context_bytes(body) for body, _ in upstream.calls])

    def test_recent_latency_explores_then_follows_the_faster_endpoint(self):
        policy = RecentLatencyPolicy(("alpha", "beta"), window=3)
        with running_gateway(provider="alpha", policy=policy) as (gateway, upstream, path):
            upstream.delays = {"alpha": 0.15}
            for _ in range(4):
                self.complete(gateway, None)
            self.post_event(gateway, event("bridge_ready"))  # barrier: last handler finished
            routed = [body["provider"]["only"] for body, _ in upstream.calls]
            # Explore alpha (configured first), explore beta, then stay on faster beta.
            self.assertEqual(routed, [["alpha"], ["beta"], ["beta"], ["beta"]])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            decisions = [r for r in rows if r["event"] == "routing_decision"]
            self.assertEqual([r["reason"] for r in decisions],
                             ["explore_unmeasured_endpoint"] * 2 + ["lowest_recent_median_ttft"] * 2)
            self.assertEqual([r["switched"] for r in decisions], [False, True, False, False])
            self.assertEqual(decisions[-1]["estimates"]["samples"], {"alpha": 1, "beta": 2})
            self.assertGreater(decisions[-1]["estimates"]["median_ttft_s"]["alpha"],
                               decisions[-1]["estimates"]["median_ttft_s"]["beta"])
            self.assertFalse(any(r["event"] == "policy_observe_error" for r in rows))

    def test_recent_latency_ignores_failed_requests(self):
        policy = RecentLatencyPolicy(("alpha", "beta"))
        with running_gateway(mode="http_error", provider="alpha", policy=policy) as (gateway, upstream, path):
            for _ in range(2):
                client, response = request(gateway)
                self.assertEqual(response.status, 429)
                response.read(); client.close()
            self.post_event(gateway, event("bridge_ready"))
            # Failures add no samples, so the policy keeps exploring alpha.
            self.assertEqual([body["provider"]["only"] for body, _ in upstream.calls], [["alpha"], ["alpha"]])
            self.assertEqual(len(policy.samples["alpha"]), 0)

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

    def test_next_turn_waits_for_previous_handler_to_finish(self):
        with running_gateway() as (gateway, upstream, path):
            gateway.run_lock.acquire()
            threading.Timer(0.05, gateway.run_lock.release).start()
            client, response = request(gateway)
            self.assertEqual(response.status, 200)
            response.read(); client.close()
            self.assertEqual(len(upstream.calls), 1)
            self.assertEqual(next(r for r in wait_rows(path, "request_finished")
                                  if r["event"] == "request_finished")["status"], "completed")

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


class AppendInstructionTest(unittest.TestCase):
    def test_appends_to_last_user_text_like_pi_custom_instructions(self):
        from .gateway import append_instruction
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"}, {"role": "user", "content": "# Conversation\nx"}]
        append_instruction(msgs, "Be brief.")
        self.assertEqual(msgs[3]["content"], "# Conversation\nx\n\nAdditional focus: Be brief.")
        self.assertEqual(msgs[1]["content"], "a")
        parts = [{"role": "user", "content": [{"type": "text", "text": "t"}, {"type": "image_url"}]}]
        append_instruction(parts, "Be brief.")
        self.assertEqual(parts[0]["content"][0]["text"], "t\n\nAdditional focus: Be brief.")
        with self.assertRaises(ValueError):
            append_instruction([{"role": "system", "content": "s"}], "x")
