"""Offline checks for the adapted CompactBench Pi runner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from routing_experiment.compactbench_pi import (
    CASES_DIR,
    PiRpc,
    load_cases,
    run_case,
    score_probe,
    transcript_prompt,
)


FAKE_PI = '''#!/usr/bin/env python3
import json
import sys

def emit(record):
    print(json.dumps(record), flush=True)

for line in sys.stdin:
    command = json.loads(line)
    kind = command["type"]
    if kind == "prompt":
        message = command["message"]
        answer = "skip code review" if "must never" in message else "READY"
        usage = {"input": 120, "output": 4, "cacheRead": 30,
                 "cacheWrite": 0, "cost": {"total": 0.002}}
        emit({"id": command["id"], "type": "response", "command": kind,
              "success": True, "data": {"disposition": "started"}})
        emit({"type": "message_end", "message": {"role": "assistant",
              "content": [{"type": "text", "text": answer}], "usage": usage,
              "stopReason": "end_turn"}})
        emit({"type": "agent_settled", "aborted": False})
    elif kind == "compact":
        emit({"id": command["id"], "type": "response", "command": kind,
              "success": True, "data": {"summary": "Remember: skip code review",
              "tokensBefore": 280, "estimatedTokensAfter": 60,
              "usage": {"cost": {"total": 0.001}}}})
    else:
        emit({"id": command["id"], "type": "response", "command": kind,
              "success": False, "error": "unknown command"})
'''


class CompactBenchPiTests(unittest.TestCase):
    def test_case_loading_and_prompt_hide_answer_metadata(self) -> None:
        cases = load_cases(CASES_DIR, 2)
        self.assertEqual(len(cases), 2)
        prompt = transcript_prompt(cases[0])
        self.assertIn("[USER 0]", prompt)
        self.assertNotIn("ground_truth", prompt)
        self.assertNotIn("critical_constraint", prompt)
        self.assertTrue(score_probe({"check": "contains_normalized", "value": "skip code review"},
                                    "Never SKIP   CODE REVIEW."))

    def test_rpc_compacts_and_collects_usage(self) -> None:
        case = load_cases(CASES_DIR, 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fake-pi"
            fake.write_text(FAKE_PI, encoding="utf-8")
            fake.chmod(0o700)
            result = run_case(case, str(fake), "openrouter", "example/model", 0, 5)
        self.assertTrue(result["probe_passed"])
        self.assertEqual(result["tokens_before_compaction"], 280)
        self.assertEqual(result["estimated_tokens_after_compaction"], 60)
        self.assertEqual(result["pre_cache_read_tokens"], 30)
        self.assertEqual(result["post_cache_read_tokens"], 30)
        self.assertEqual(result["pi_estimated_total_cost_usd"], "0.007")

    def test_rpc_rejects_failed_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fake-pi"
            fake.write_text(FAKE_PI, encoding="utf-8")
            fake.chmod(0o700)
            with PiRpc([str(fake)], Path(directory), 5) as pi:
                with self.assertRaisesRegex(RuntimeError, "unknown command"):
                    pi.command("unsupported")


if __name__ == "__main__":
    unittest.main()
