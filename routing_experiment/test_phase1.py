"""Offline checks for the Phase 1 paired-continuation harness.

Unit tests need only the standard library. The end-to-end test also needs a real
Pi binary (PI_BIN_FOR_TESTS=/path/to/pi). It drives real Pi through real in-process
gateways to a local fake OpenRouter that simulates per-provider prefix caching
and generation billing, so it makes no network or billable calls.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import unittest
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from .phase1 import (ARMS, MARKER_CHARS, Config, Harness, aggregate, arm_order, estimate, new_marker,
                     summarize_repeat, warm_prompt, write_models_json)
from .policy import RequestPrices

PI_BIN = os.environ.get("PI_BIN_FOR_TESTS")
MODEL = "vendor/model-x"


class UnitTests(unittest.TestCase):
    def test_marker_is_fixed_length_and_in_every_prompt(self) -> None:
        a, b = new_marker(), new_marker()
        self.assertEqual((len(a), len(b)), (MARKER_CHARS, MARKER_CHARS))
        self.assertNotEqual(a, b)
        first, second = warm_prompt(a, 0, 3000), warm_prompt(a, 1, 3000)
        self.assertIn(a, first)
        self.assertIn(a, second)
        self.assertNotIn(b, second)
        self.assertEqual(len(warm_prompt(b, 0, 3000)), len(first))  # markers never change length
        self.assertIn("LIMIT_00042", warm_prompt(a, 0, 6000))

    def test_arm_order_alternates_and_compacts_between_pairs(self) -> None:
        even, odd = arm_order(0), arm_order(1)
        self.assertEqual(even[2], "compact")
        self.assertEqual(sorted(even), sorted(odd))
        self.assertEqual(set(even) - {"compact"}, set(ARMS))
        self.assertEqual(even[:2], list(reversed(odd[:2])))

    def test_models_json_points_only_the_named_provider_at_gateway(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "t.json"
            template.write_text(json.dumps({"providers": {"openrouter": {"baseUrl": "x", "apiKey": "$T"}}}))
            write_models_json(Path(tmp) / "agent", template, "openrouter", "http://127.0.0.1:9/v1")
            written = json.loads((Path(tmp) / "agent" / "models.json").read_text())
            self.assertEqual(written["providers"]["openrouter"]["baseUrl"], "http://127.0.0.1:9/v1")
            with self.assertRaises(ValueError):
                write_models_json(Path(tmp) / "b", template, "missing", "u")

    def test_pi_receives_only_gateway_token_for_openrouter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OPENROUTER_API_KEY": "real-secret"}):
            harness = Harness(Config(MODEL, "a", "b"), Path(tmp) / "out", "real-secret")
            env = harness.pi_env(Path(tmp) / "agent")
            self.assertEqual(env["OPENROUTER_API_KEY"], harness.token)
            self.assertEqual(env["ROUTING_GATEWAY_TOKEN"], harness.token)
            self.assertNotEqual(env["OPENROUTER_API_KEY"], "real-secret")

    def test_relative_output_paths_are_absolute_for_pi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            relative = Path(os.path.relpath(Path(tmp) / "out", Path.cwd()))
            harness = Harness(Config(MODEL, "a", "b"), relative, "fake-key")
            self.assertTrue(harness.work.is_absolute())
            self.assertTrue(Path(harness.pi_env(harness.work / "agents" / "test")["PI_CODING_AGENT_DIR"])
                            .is_relative_to(Path(tmp).resolve()))

    def test_manifest_has_no_local_absolute_paths(self) -> None:
        from .phase1 import build_manifest
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "private-models.json"
            template.write_text("{}")
            cfg = Config(MODEL, "a", "b", pi_bin=str(Path(tmp) / "bin" / "pi"), pi_models_template=template)
            text = json.dumps(build_manifest(cfg))
            self.assertNotIn(tmp, text)
            self.assertNotIn(str(Path.home()), text)
            self.assertIn("private-models.json", text)
        default = json.dumps(build_manifest(Config(MODEL, "a", "b")))
        self.assertIn('"routing_experiment/pi-models.example.json"', default)

    def test_config_rejects_same_provider(self) -> None:
        with self.assertRaises(ValueError):
            Config(MODEL, "p/a", "p/a").validate()

    def test_estimate_counts_requests_and_prices(self) -> None:
        cfg = Config(MODEL, "a", "b", repeats=2, warm_turns=3)
        plan = estimate(cfg, {"a": RequestPrices(Decimal("0.000001"), Decimal("0.000002")),
                              "b": RequestPrices(Decimal("0.000002"), Decimal("0.000004"))})
        self.assertEqual(plan["per_repeat"]["requests"], 2 + 3 + 2 + 4)  # primes + warm + summaries + arms
        self.assertEqual(plan["requests"], 22)
        no_prime = Config(MODEL, "a", "b", repeats=2, warm_turns=3, prime=False)
        self.assertEqual(estimate(no_prime, None)["per_repeat"]["requests"], 9)
        self.assertGreater(Decimal(plan["list_price_upper_bound_usd"]), 0)
        self.assertIsNone(estimate(cfg, None)["list_price_upper_bound_usd"])

    def test_summary_computes_penalties_and_keeps_unknowns_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            journals = Path(tmp)

            def finished(rid, provider, prompt, cached, cost=None):
                rows = [{"event": "request_finished", "request_id": rid, "status": "completed",
                         "requested_provider": provider, "prompt_tokens": prompt, "cached_tokens": cached,
                         "dispatch_s": 0.1, "first_delta_s": 0.4}]
                if cost is not None:
                    rows.append({"event": "billing", "request_id": rid, "actual_provider": provider,
                                 "cost_usd": cost, "billing_status": "resolved"})
                return rows

            def write(name, rows):
                (journals / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

            warm = finished("w1", "A", 1000, 0, "0.001") + finished("c1", "A", 1000, 900, "0.0005")
            write("x-warm", warm)
            write("x-pre_stay_A", finished("1", "A", 10000, 9000, "0.002"))
            write("x-pre_switch_B", finished("2", "B", 10000, 0, "0.010"))
            write("x-post_stay_A", finished("3", "A", 2000, 600, "0.0008"))
            write("x-post_switch_B", finished("4", "B", 2000, 0))  # billing never resolved
            record = {"repeat": 0, "repeat_id": "x", "order": arm_order(0), "warm_run_id": "x-warm",
                      "compaction": {"journal_lines": [1, 3], "tokens_before": 10000,
                                     "estimated_tokens_after": 1500, "summary_chars": 900},
                      "arms": [{"arm": a, "run_id": f"x-{a}"} for a in ARMS]}
            s = summarize_repeat(record, journals)
            self.assertEqual(s["compaction"]["requests"], 1)
            self.assertEqual(s["compaction"]["cost_usd"], "0.0005")
            self.assertEqual(s["switch_penalty"]["pre"]["cost_usd"], "0.008")
            self.assertEqual(s["switch_penalty"]["pre"]["uncached_tokens"], "9000")
            self.assertIsNone(s["switch_penalty"]["post"]["cost_usd"])  # unknown, not zero
            self.assertEqual(s["switch_penalty"]["post"]["uncached_tokens"], "600")
            self.assertAlmostEqual(s["h1"]["post_stay_cached_fraction"], 0.3)
            self.assertTrue(any("post_switch_B" in p for p in s["problems"]))
            agg = aggregate([s])
            self.assertEqual(agg["repeats_with_both_penalties"], 0)
            self.assertIsNone(agg["total_cost_usd"])
            # A later reconcile pass resolves the charge; resolved rows win over pending ones.
            late = [{"event": "billing", "request_id": "4", "billing_status": "pending", "cost_usd": None},
                    {"event": "billing", "request_id": "4", "actual_provider": "B",
                     "billing_status": "resolved", "cost_usd": "0.002"}]
            fixed = summarize_repeat(record, journals, late)
            self.assertEqual(fixed["switch_penalty"]["post"]["cost_usd"], "0.0012")
            self.assertEqual(fixed["problems"], [])


# ---------------------------------------------------------------------------
# Fake OpenRouter: per-provider prefix cache plus generation billing
# ---------------------------------------------------------------------------

class FakeOpenRouter(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_: object) -> None:
        pass

    def _send(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)

    def do_GET(self) -> None:
        gid = parse_qs(urlsplit(self.path).query).get("id", [""])[0]
        with self.server.lock:
            seen = self.server.lookups[gid] = self.server.lookups.get(gid, 0) + 1
        if seen <= self.server.drop_lookups:
            self.close_connection = True  # drop without a response, like a network hiccup
            return
        # Billing lags: the gateway's own 3 attempts miss, so the harness must reconcile.
        meta = self.server.generations.get(gid) if seen > self.server.billing_lag else None
        self._send(200 if meta else 404, json.dumps({"data": meta} if meta else {}).encode(), "application/json")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        provider = (body.get("provider") or {}).get("order", [None])[0]
        parts = [json.dumps(m, sort_keys=True) for m in body["messages"]]
        prompt = sum(map(len, parts)) // 4
        with self.server.lock:
            seen = self.server.cache.setdefault(provider, set())
            depth = max((k for k in range(1, len(parts) + 1) if tuple(parts[:k]) in seen), default=0)
            cached = sum(map(len, parts[:depth])) // 4
            for k in range(1, len(parts) + 1):
                seen.add(tuple(parts[:k]))
            gid = f"gen-{len(self.server.generations)}"
            summary = "summar" in json.dumps(body["messages"][0]).lower()
            marker = re.search(r"Experiment ([0-9a-f]{12})", json.dumps(body["messages"]))
            # Like a real summarizer, keep the run's identifier in the summary.
            text = f"## Goal\nReview repository {marker.group(1) if marker else ''}." if summary else "READY"
            self.server.generations[gid] = {"provider_name": provider, "model": body["model"],
                                            "total_cost": (prompt - cached) * 1e-6 + cached * 1e-7}
            self.server.calls.append({"provider": provider, "prompt": prompt, "cached": cached})
        events = [{"id": gid, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}]},
                  {"id": gid, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                  {"id": gid, "choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": 3,
                                                       "total_tokens": prompt + 3,
                                                       "prompt_tokens_details": {"cached_tokens": cached}}}]
        data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
        self._send(200, data, "text/event-stream")


class ReconcileTests(unittest.TestCase):
    def test_dropped_billing_connections_leave_charges_pending_without_crashing(self) -> None:
        from .openrouter import OpenRouterClient
        from .phase1 import reconcile_pending

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenRouter)
        upstream.generations, upstream.lookups, upstream.lock = {"gen-1": {"total_cost": 1}}, {}, threading.Lock()
        upstream.billing_lag, upstream.drop_lookups = 0, 99
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "journals").mkdir()
                (out / "billing").mkdir()
                (out / "journals" / "r.jsonl").write_text(json.dumps(
                    {"event": "request_finished", "request_id": "q1", "run_id": "r", "generation_id": "gen-1"}) + "\n")
                client = OpenRouterClient("k", base_url=f"http://127.0.0.1:{upstream.server_port}/api/v1",
                                          timeout_s=5, metadata_attempts=1)
                self.assertEqual(reconcile_pending(out, client, "auto-01"), 1)
                row = json.loads((out / "billing" / "auto-01.jsonl").read_text())
                self.assertEqual((row["request_id"], row["billing_status"]), ("q1", "pending"))
        finally:
            upstream.shutdown()
            upstream.server_close()


@unittest.skipUnless(PI_BIN, "needs PI_BIN_FOR_TESTS")
class EndToEndFakeOpenRouterTests(unittest.TestCase):
    def test_two_repeats_produce_paired_arms_with_expected_cache_pattern(self) -> None:
        from .phase1 import run, summarize_dir

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenRouter)
        upstream.cache, upstream.generations, upstream.calls, upstream.lookups = {}, {}, [], {}
        upstream.billing_lag, upstream.drop_lookups = 3, 0
        upstream.lock = threading.Lock()
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                template = Path(tmp) / "models.json"
                template.write_text(json.dumps({"providers": {"fake": {
                    "baseUrl": "replaced", "api": "openai-completions",
                    "apiKey": "$ROUTING_GATEWAY_TOKEN", "authHeader": True,
                    "compat": {"supportsUsageInStreaming": True, "maxTokensField": "max_tokens"},
                    "models": [{"id": MODEL, "contextWindow": 128000, "maxTokens": 4096,
                                "cost": {"input": 1, "output": 2, "cacheRead": 0.1, "cacheWrite": 1}}]}}}))
                cfg = Config(MODEL, "prov-a", "prov-b", repeats=2, warm_turns=3, chunk_chars=6000,
                             keep_recent_tokens=500, pi_provider="fake", pi_bin=PI_BIN,
                             pi_models_template=template, timeout_s=120, billing_wait_s=0,
                             openrouter_base_url=f"http://127.0.0.1:{upstream.server_port}/api/v1")
                summary = run(cfg, Path(tmp) / "out", "fake-key")
                out = Path(tmp) / "out"
                self.assertEqual(summary["failed_repeats"], [], summary["failed_repeats"])
                self.assertEqual(len(summary["repeats"]), 2)
                for rep in summary["repeats"]:
                    self.assertEqual(rep["problems"], [], rep["problems"])
                    arms = rep["arms"]
                    self.assertEqual(set(arms), set(ARMS))
                    for name, row in arms.items():
                        self.assertEqual(row["actual_provider"], "prov-b" if name.endswith("_B") else "prov-a")
                    # Warm A reuses the whole conversation; B reuses only the primed shared prefix,
                    # and that shared prefix is the same before and after compaction.
                    self.assertGreater(arms["pre_stay_A"]["cached_tokens"], arms["pre_switch_B"]["cached_tokens"])
                    self.assertGreater(arms["pre_switch_B"]["cached_tokens"], 0)
                    self.assertEqual(arms["pre_switch_B"]["cached_tokens"], arms["post_switch_B"]["cached_tokens"])
                    self.assertEqual(rep["prime"]["requests"], 2)
                    # Compaction shortened the prompt and both post arms share it exactly.
                    self.assertLess(arms["post_stay_A"]["prompt_tokens"], arms["pre_stay_A"]["prompt_tokens"])
                    self.assertEqual(arms["post_stay_A"]["prompt_tokens"], arms["post_switch_B"]["prompt_tokens"])
                    self.assertGreaterEqual(rep["compaction"]["requests"], 1)
                    self.assertGreater(Decimal(rep["switch_penalty"]["pre"]["cost_usd"]),
                                       Decimal(rep["switch_penalty"]["post"]["cost_usd"]))
                self.assertEqual(summary["aggregate"]["post_penalty_smaller_count"], 2)
                manifest = json.loads((out / "manifest.json").read_text())
                self.assertIsNotNone(manifest["pi_version"])
                self.assertTrue((out / "billing" / "auto-01.jsonl").is_file())  # lagging charges reconciled
                self.assertIsNotNone(summary["aggregate"]["total_cost_usd"])
                self.assertEqual(summarize_dir(out)["aggregate"], summary["aggregate"])
                from .export_csv import export
                written = export(out)  # real harness output flattens cleanly
                self.assertEqual((written["phase1_arms.csv"], written["phase1_penalties.csv"]), (8, 2))
                # Journals stay metadata-only: no synthetic repository text leaks into them.
                for journal in (out / "journals").glob("*.jsonl"):
                    self.assertNotIn("LIMIT_000", journal.read_text())
        finally:
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    unittest.main()
