"""Offline checks for the calibrate -> derive -> compare pipeline and feasibility reconciliation."""

from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from . import pipeline
from .reconcile_feasibility import reconcile
from .test_feasibility import endpoint


def args(**over):
    base = dict(task="t.json", model="m", provider_a="a", provider_b="b", feasibility="results/feas",
                policies="fixed-a,fixed-b,compaction-aware", config=None, calibration_dir="results/cal",
                extra_calibration=[], config_out="cfg.json", calibration_repeats=2, calibration_cap=Decimal("0.15"),
                attempt_reserve=Decimal("0.06"), tokens_per_byte=Decimal("0.269"), margin_usd=Decimal("0.00008"),
                comparison_dir="results/cmp", repeats=2, concurrency=3, comparison_cap=Decimal("0.35"),
                initial_reserve=Decimal("0.06"), reserve_multiplier=Decimal("1.2"), switch_after=None,
                switch_rule="late", max_requests=150, wall_time_seconds=3600, context_window=16384,
                total_cap=Decimal("0.50"), env_file=".env", execute=False)
    base.update(over)
    return type("Args", (), base)()


def calibration_folder(root: Path, attempts: list[tuple[str, list[str], bool]]) -> None:
    """attempts: (provider, call kinds in order, usable)."""
    rows = []
    for i, (tag, kinds, usable) in enumerate(attempts):
        (root / "attempts" / f"r{i}").mkdir(parents=True)
        (root / "attempts" / f"r{i}" / "summary.json").write_text(json.dumps({"calls": [
            {"kind": k, "status": "completed"} for k in kinds]}))
        rows.append({"provider_tag": tag, "summary_path": f"attempts/r{i}/summary.json", "task_success": usable,
                     "score_pass_fraction": None, "pi_error_type": None, "request_limit_reached": False,
                     "failed_request_count": 0, "unbilled_failed_request_count": 0, "compaction_count": 1,
                     "pending_charge_count": 0, "provider_identity_ok": True})
    (root / "summary.json").write_text(json.dumps({"attempts": rows}))


class PipelineTests(unittest.TestCase):
    def test_dry_run_plans_three_steps_and_refuses_caps_over_the_total(self) -> None:
        steps = pipeline.plan(args())
        self.assertEqual([name for name, _ in steps], ["calibrate", "derive", "compare"])
        compare = steps[2][1]
        self.assertEqual(compare[compare.index("--adaptive-config") + 1], "cfg.json")
        self.assertEqual(compare[compare.index("--reserve-multiplier") + 1], "1.2")
        self.assertIn("--attempt-reserve-usd", steps[0][1])
        self.assertEqual([n for n, _ in pipeline.plan(args(config="given.json"))], ["compare"])
        lines = []
        self.assertEqual(pipeline.run_pipeline(args(), log=lines.append), 0)
        self.assertTrue(all(line.startswith(("pipeline:", "[dry run]")) for line in lines))
        with self.assertRaises(ValueError):
            pipeline.run_pipeline(args(total_cap=Decimal("0.40")), log=lambda _: None)
        with self.assertRaises(ValueError):  # timing control needs a switch point from somewhere
            pipeline.plan(args(policies="fixed-a,switch-at-request", calibration_dir=None, config="c.json"))

    def test_multi_policy_derives_and_passes_its_own_config(self) -> None:
        value = args(policies="fixed-a,compaction-aware-multi", config=None, config_out=None,
                     multi_config=None, multi_config_out="multi.json", max_switches=3, min_attempts=2)
        steps = pipeline.plan(value)
        self.assertEqual([name for name, _ in steps], ["calibrate", "derive-multi", "compare"])
        derive, compare = steps[1][1], steps[2][1]
        self.assertEqual(derive[derive.index("--max-switches") + 1], "3")
        self.assertEqual(compare[compare.index("--multi-config") + 1], "multi.json")

    def test_reserve_tokens_reach_calibration_and_comparison(self) -> None:
        steps = dict(pipeline.plan(args(context_window=32768, reserve_tokens=14000)))
        for name in ("calibrate", "compare"):
            command = steps[name]
            self.assertEqual(command[command.index("--context-window") + 1], "32768")
            self.assertEqual(command[command.index("--reserve-tokens") + 1], "14000")

    def test_switch_point_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration_folder(root, [("a", ["agent"] * 6 + ["compaction"], True),
                                      ("b", ["agent"] * 10 + ["compaction"], True),
                                      ("a", ["agent"] * 8 + ["compaction", "agent"], True)])
            self.assertEqual(pipeline.switch_after(root, "late"), 5)   # earliest first compaction (6) minus 1
            self.assertEqual(pipeline.switch_after(root, "half"), 4)   # median 8 // 2

    def test_execute_runs_steps_in_order_and_stops_without_valid_runs_on_both(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ran = []
            def fake(cmd):
                ran.append(cmd[2])
                if cmd[2] == "routing_experiment.calibration":
                    calibration_folder(root / "results" / "cal", [("a", ["agent"] * 4 + ["compaction"], True),
                                                                  ("b", ["agent"] * 6 + ["compaction"], True)])
                return 0
            with patch.object(pipeline, "ROOT", root):
                code = pipeline.run_pipeline(args(execute=True, policies="fixed-a,switch-at-request,compaction-aware"),
                                             run=fake, log=lambda _: None)
            self.assertEqual(code, 0)
            self.assertEqual(ran, ["routing_experiment.calibration", "routing_experiment.derive_adaptive_config",
                                   "routing_experiment.compare"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration_folder(root / "results" / "cal", [("a", ["agent", "compaction"], True), ("b", ["agent"], False)])
            ran, lines = [], []
            with patch.object(pipeline, "ROOT", root):  # existing calibration is reused, then the gate stops it
                code = pipeline.run_pipeline(args(execute=True), run=lambda c: ran.append(c) or 0, log=lines.append)
            self.assertEqual((code, ran), (1, []))
            self.assertTrue(any("valid runs only on ['a']" in line for line in lines))


class ReconcileFeasibilityTests(unittest.TestCase):
    def test_pending_lookups_resolve_and_the_report_is_rebuilt(self) -> None:
        class Client:
            calls = 0
            def generation_metadata(self, generation_id):
                Client.calls += 1
                if Client.calls == 1:
                    raise RuntimeError("OpenRouter HTTP 404 for GET")  # billing not landed yet
                return {"total_cost": 0.0001, "provider_name": "Alpha", "model": "same/model-dated"}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_text(json.dumps({"endpoints": [endpoint()]}))
            (folder / "summary.json").write_text(json.dumps({"endpoints": {"alpha": {"tool_round_trip": "pass"}}}))
            (folder / "probe-results.jsonl").write_text(json.dumps(
                {"event": "request_finished", "request_id": "r1", "requested_provider": "alpha", "phase": "tool_call", "model": "same/model",
                 "generation_id": "g1", "status": "completed", "prompt_tokens": 10, "cached_tokens": 0}) + "\n")
            summary = reconcile(folder, Client(), max_wait_s=5, poll_s=0, log=lambda _: None)
            self.assertEqual(Client.calls, 2)
            self.assertEqual(summary["actual_models"], ["same/model-dated"])
            self.assertEqual(summary["endpoints"]["alpha"]["billing"], "pass")
            self.assertTrue((folder / "summary-reconciled.json").exists())
            self.assertIn('"cost_usd": 0.0001', (folder / "billing" / "manual-01.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
