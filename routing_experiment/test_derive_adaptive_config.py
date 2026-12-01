"""Offline checks for deriving a compaction-aware config from calibration summaries."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .derive_adaptive_config import main
from .policy import RequestInfo, RoutingState, load_compaction_aware_policy

MODEL = "vendor/model"


def call(kind, prompt, cached, out, first_post=False):
    return {"kind": kind, "status": "completed", "first_post_compaction": first_post,
            "prompt_tokens": prompt, "cached_tokens": cached, "cache_write_tokens": 0,
            "completion_tokens": out, "cost_usd": 0.0001}


def attempt(tag, post_calls):
    calls = [call("agent", 1000, 0, 50), call("compaction", 900, 0, 400)]
    calls += [call("agent", p, c, o, i == 0) for i, (p, c, o) in enumerate(post_calls)]
    return tag, calls


def write_calibration(root: Path, attempts) -> None:
    (root / "attempts").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"model": MODEL}))
    rows = []
    for i, (tag, calls) in enumerate(attempts):
        path = root / "attempts" / f"r{i:02d}" / "summary.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"calls": calls}))
        rows.append({"provider_tag": tag, "task_success": True, "pending_charge_count": 0,
                     "summary_path": str(path.relative_to(root))})
    rows.append({"provider_tag": "a", "task_success": False, "pending_charge_count": 0,
                 "summary_path": "missing.json"})  # failed attempts are skipped, never read
    (root / "summary.json").write_text(json.dumps({"attempts": rows}))


class DeriveAdaptiveConfigTests(unittest.TestCase):
    def test_turns_follow_post_compaction_calls_and_config_loads(self) -> None:
        attempts = [
            attempt("a", [(2000, 800, 70), (2500, 2000, 90), (2600, 2500, 110)]),
            attempt("a", [(2100, 840, 70), (2700, 2160, 90), (2800, 0, 130)]),
            attempt("b", [(2000, 800, 60), (2400, 1200, 80)]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "cal", Path(tmp) / "adaptive.json"
            write_calibration(root, attempts)
            manifest = Path(tmp) / "feasibility.json"
            manifest.write_text(json.dumps({"model": MODEL, "endpoints": [
                {"tag": t, "pricing": {"prompt": "0.0000001", "completion": "0.0000003",
                                       "input_cache_read": "0.00000001"}} for t in ("a", "b")]}))
            main(["--calibration", str(root), "--feasibility-manifest", str(manifest),
                  "--from-provider", "a", "--to-provider", "b", "--tokens-per-byte", "0.27",
                  "--margin-usd", "0.00008", "--output", str(out)])
            config = json.loads(out.read_text())
            turns = config["turns"]
            self.assertEqual(len(turns), 3)  # median of 3, 3, 2 remaining calls
            self.assertEqual([t["input_delta_tokens"] for t in turns], [0, 500, 650])
            self.assertEqual(turns[0]["switch_cached_fraction"], "0.000")  # cold after a switch
            self.assertEqual(turns[0]["stay_cached_fraction"], "0.400")
            # Mean, not median: a's cache miss on its third call (0 of 2800) lowers the share.
            self.assertEqual(turns[2]["stay_cached_fraction"], "0.481")
            self.assertEqual(turns[1]["switch_cached_fraction"], "0.500")
            self.assertEqual(config["prices"]["a"]["cache_write"], "0.0000001")
            policy = load_compaction_aware_policy(out, MODEL)
            decision = policy.choose(RequestInfo({"messages": [{"role": "user", "content": "x" * 4000}]},
                                                 first_post_compaction=True), RoutingState("a"))
            self.assertIn(decision.reason, {"switch_after_compaction", "savings_below_margin"})
            self.assertEqual(decision.estimates["remaining_turns"], 3)
            with self.assertRaises(SystemExit):  # never overwrites an existing config
                main(["--calibration", str(root), "--feasibility-manifest", str(manifest),
                      "--from-provider", "a", "--to-provider", "b", "--tokens-per-byte", "0.27",
                      "--margin-usd", "0.00008", "--output", str(out)])


if __name__ == "__main__":
    unittest.main()
