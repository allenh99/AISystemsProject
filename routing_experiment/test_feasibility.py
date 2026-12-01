"""Offline checks for endpoint selection, probes, and billing recovery."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from .feasibility import Probes, compatibility, select_endpoint, summarize
from .reconcile import pending_requests
from .telemetry import Journal


def endpoint(tag="alpha"):
    return {"tag": tag, "provider_name": tag.title(), "context_length": 64000,
            "max_completion_tokens": 4096, "supported_parameters": ["tools", "tool_choice", "max_tokens"],
            "pricing": {"prompt": "0.000001", "completion": "0.000002"}}


class FakeClient:
    def __init__(self):
        self.bodies = []

    def chat(self, body):
        self.bodies.append(body)
        choice = body.get("tool_choice")
        if isinstance(choice, dict):
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function",
                "function": {"name": "add", "arguments": '{"a":17,"b":25}'}}]}
        else:
            message = {"role": "assistant", "content": "42" if choice == "none" else "READY"}
        return {"id": f"gen-{len(self.bodies)}", "choices": [{"message": message}],
                "usage": {"prompt_tokens": 10000, "completion_tokens": 5,
                          "prompt_tokens_details": {"cached_tokens": 9000}}}

    def generation_metadata(self, generation_id):
        return {"provider_name": "Alpha", "total_cost": 0.001, "model": "same/model"}


class FeasibilityTests(unittest.TestCase):
    def test_selection_rejects_ambiguous_slug_and_checks_limits(self):
        snapshot = {"data": {"endpoints": [endpoint(), endpoint("alpha/turbo")]}}
        with self.assertRaisesRegex(ValueError, "variants"):
            select_endpoint(snapshot, "alpha")
        self.assertEqual(select_endpoint(snapshot, "alpha/turbo")["tag"], "alpha/turbo")
        self.assertEqual(compatibility(endpoint(), 128000, 256)["context"], "fail")
        missing = endpoint()
        missing.pop("supported_parameters")
        self.assertEqual(compatibility(missing, 1000, 256)["parameters"], "unknown")

    def test_tool_roundtrip_cache_isolation_and_metadata_only_journal(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.jsonl"
            with Journal(path) as journal:
                probe = Probes(client, journal, "same/model", endpoint(), 256)
                self.assertTrue(probe.tool_probe())
                probe.cache_probe(2, 3, 1000, {"type": "ephemeral"})
                result = summarize(probe.rows, endpoint(), True)
            self.assertEqual(result["cache_reads"], "pass")
            self.assertEqual(result["billing"], "pass")
            self.assertEqual(result["total_cost_usd"], "0.008")
            self.assertEqual(client.bodies[2]["messages"][0], client.bodies[3]["messages"][0])
            self.assertNotEqual(client.bodies[2]["messages"][0], client.bodies[5]["messages"][0])
            self.assertFalse(client.bodies[0]["provider"]["allow_fallbacks"])
            text = path.read_text()
            self.assertNotIn("module_", text)
            self.assertNotIn("tool_calls", text)
            self.assertEqual(pending_requests([path]), {})

    def test_zero_missing_cache_or_wrong_provider_never_passes(self):
        rows = [{"phase": "cache:0:1", "cached_tokens": 0, "actual_provider": "Beta",
                 "cost_usd": None, "status": "completed"}]
        result = summarize(rows, endpoint(), False)
        self.assertEqual(result["cache_reads"], "unknown")
        self.assertEqual(result["billing"], "unknown")
        self.assertEqual(result["provider_identity"], "fail")
        rows[0]["cached_tokens"] = None
        self.assertEqual(summarize(rows, endpoint(), None)["cache_reads"], "unknown")

    def test_failed_request_is_journaled_and_never_retried(self):
        client = FakeClient()
        attempts = []
        def fail(body):
            attempts.append(body)
            raise RuntimeError("secret must not appear")
        client.chat = fail
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.jsonl"
            with Journal(path) as journal:
                probe = Probes(client, journal, "same/model", endpoint(), 256)
                with self.assertRaises(RuntimeError):
                    probe.tool_probe()
            self.assertEqual(len(attempts), 1)
            self.assertNotIn("secret must", path.read_text())
        client.chat = lambda body: (_ for _ in ()).throw(RuntimeError("OpenRouter HTTP 429 for POST"))
        with tempfile.TemporaryDirectory() as directory:  # only the status code of our own error format is kept
            path = Path(directory) / "probe.jsonl"
            with Journal(path) as journal:
                with self.assertRaises(RuntimeError):
                    Probes(client, journal, "same/model", endpoint(), 256).tool_probe()
            finished = [json.loads(l) for l in path.read_text().splitlines() if '"request_finished"' in l]
            self.assertEqual(finished[0]["http_status"], 429)
            self.assertNotIn("for POST", path.read_text())
            self.assertEqual(len(pending_requests([path])), 1)

    def test_missing_billing_stays_pending_and_wrong_model_is_detected(self):
        client = FakeClient()
        client.generation_metadata = lambda _: {}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.jsonl"
            with Journal(path) as journal:
                probe = Probes(client, journal, "same/model", endpoint(), 256)
                self.assertTrue(probe.tool_probe())
            result = summarize(probe.rows, endpoint(), True)
            self.assertEqual(result["billing"], "unknown")
            self.assertIsNone(result["total_cost_usd"])
            self.assertEqual(len(pending_requests([path])), 2)
            for row in probe.rows:
                row["actual_model"] = "different/model"
            self.assertEqual(summarize(probe.rows, endpoint(), True)["model_identity"], "fail")

    def test_offline_discovery_does_not_execute_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot.json"
            snapshot.write_text(json.dumps({"data": {"id": "same/model", "endpoints": [endpoint(), endpoint("beta")]}}))
            command = [sys.executable, "-m", "routing_experiment.feasibility", "--model", "same/model",
                       "--provider-a", "alpha", "--provider-b", "beta", "--endpoint-snapshot", str(snapshot),
                       "--output-dir", str(root / "out")]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "out/probe-results.jsonl").read_text(), "")
            self.assertFalse(json.loads((root / "out/summary.json").read_text())["ready_for_cache_study"])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_recovery_handles_interrupted_last_row_and_resolved_zero_charge(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            with Journal(path) as journal:
                journal.write("request_started", request_id="one")
                journal.write("generation_identified", request_id="one", generation_id="gen-one")
                journal.write("request_started", request_id="two")
                journal.write("billing", request_id="two", cost_usd=0, billing_status="resolved")
            with path.open("a") as stream:
                stream.write('{"event":')
            self.assertEqual(pending_requests([path]), {"one": {"request_id": "one", "generation_id": "gen-one"}})


if __name__ == "__main__":
    unittest.main()
