"""Offline checks for reproducible coding-task attempts and calibration."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from .calibration import DEFAULT_TASK, attempt_metrics, planning_estimate, validate_feasibility
from .policy import FixedPolicy, RecentLatencyPolicy, RequestInfo, RoutingState
from .task_harness import (RequestLimitPolicy, TaskRunConfig, TaskSpec, check_task,
                           pi_environment, summarize_attempt, verify_task_starts_failing,
                           write_pi_config)
from .telemetry import Journal


class TaskHarnessTests(unittest.TestCase):
    def test_task_starts_failing_and_fresh_snapshot_can_be_fixed(self) -> None:
        task = TaskSpec.load(DEFAULT_TASK)
        verify_task_starts_failing(task)
        original = task.seed_sha256()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            shutil.copytree(task.seed, work)
            self.assertFalse(check_task(task, work, 10)["passed"])
            source = work / "limits.py"
            source.write_text(source.read_text().replace("configured or override or default",
                                                       "override if override is not None else configured if configured is not None else default"))
            self.assertTrue(check_task(task, work, 10)["passed"])
        self.assertEqual(task.seed_sha256(), original)

    def test_split_task_keeps_each_read_below_the_compaction_threshold(self) -> None:
        # calibration-01: one 50 KB read of the original padding (~13k tokens) filled the
        # 16k window, and Pi could not compact the in-progress read away. Each history
        # file must fit under the 6,384-token threshold on its own (bytes/4 is a rough
        # upper-range token estimate), while all of them together must still exceed it.
        task = TaskSpec.load(DEFAULT_TASK.parent.parent / "config_limit_split" / "task.json")
        verify_task_starts_failing(task)
        history = sorted((task.seed / "context").glob("history_*.md"))
        self.assertGreaterEqual(len(history), 4)
        threshold = TaskRunConfig("m").context_window - TaskRunConfig("m").reserve_tokens
        for path in history:
            self.assertLess(path.stat().st_size / 4, threshold / 3, path.name)
        self.assertGreater(sum(p.stat().st_size for p in history) / 4, threshold)
        index = (task.seed / "PROJECT_CONTEXT.md").read_text()
        self.assertTrue(all(f"context/{p.name}" in index for p in history))

    def test_longer_tasks_fail_on_seed_and_pass_with_reference_solution(self) -> None:
        # solution/ sits beside seed/, so it is never copied into the agent's workspace.
        threshold = TaskRunConfig("m").context_window - TaskRunConfig("m").reserve_tokens
        # The exercism_* tasks bundle four public Exercism exercises each (MIT; see SOURCE.json).
        for task_id in ("ledger_multi_fix", "events_feature", "exercism_parsing",
                        "exercism_structures", "exercism_games"):
            with self.subTest(task=task_id):
                task = TaskSpec.load(DEFAULT_TASK.parent.parent / task_id / "task.json")
                verify_task_starts_failing(task)
                for path in task.seed.rglob("*"):
                    if path.is_file():  # no single read may come near the compaction threshold
                        self.assertLess(path.stat().st_size / 4, threshold / 2, path.name)
                with tempfile.TemporaryDirectory() as tmp:
                    work = Path(tmp) / "work"
                    shutil.copytree(task.seed, work)
                    shutil.copytree(task.spec_path.parent / "solution", work, dirs_exist_ok=True)
                    self.assertTrue(check_task(task, work, 30)["passed"])

    def test_pi_default_settings_and_gateway_key_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            write_pi_config(root / "agent", work, "vendor/model", "http://127.0.0.1:9/v1",
                            16384, 2048, 10000)
            settings = json.loads((work / ".pi" / "settings.json").read_text())
            self.assertEqual(settings["compaction"], {"enabled": True, "keepRecentTokens": 0,
                                                      "reserveTokens": 10000})
            models = json.loads((root / "agent" / "models.json").read_text())
            self.assertEqual(models["providers"]["openrouter"]["modelOverrides"]["vendor/model"],
                             {"contextWindow": 16384, "maxTokens": 2048})
            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "real-secret"}):
                env = pi_environment(root / "agent", "local-token", "run-1", "http://127.0.0.1:9")
            self.assertEqual(env["OPENROUTER_API_KEY"], "local-token")
            self.assertEqual(env["ROUTING_GATEWAY_TOKEN"], "local-token")
            self.assertNotIn("real-secret", env.values())

    def test_request_limit_bounds_upstream_dispatches(self) -> None:
        limited = RequestLimitPolicy(FixedPolicy("p/a"), 2)
        info, state = RequestInfo({"messages": []}), RoutingState("p/a")
        self.assertEqual(limited.choose(info, state).provider, "p/a")
        self.assertEqual(limited.choose(info, state).provider, "p/a")
        with self.assertRaisesRegex(ValueError, "request limit"):
            limited.choose(info, state)
        self.assertTrue(limited.reached)
        self.assertEqual(limited.accepted, 2)

    def test_request_limit_forwards_observations_to_learning_policies(self) -> None:
        latency = RecentLatencyPolicy(("p/a", "p/b"))
        limited = RequestLimitPolicy(latency, 5)
        limited.observe("p/a", {"status": "completed", "dispatch_s": 0.0, "first_delta_s": 0.4})
        self.assertEqual(list(latency.samples["p/a"]), [0.4])
        RequestLimitPolicy(FixedPolicy("p/a"), 1).observe("p/a", {})  # no-op without observe()

    def test_summary_joins_delayed_billing_and_counts_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "journals").mkdir()
            (out / "billing").mkdir()
            with Journal(out / "journals" / "gateway.jsonl") as journal:
                journal.write("pi_event", pi_event="succeeded", compaction_id="c1")
                journal.write("routing_decision", first_post_compaction=True)
                journal.write("request_finished", request_id="r1", kind="agent", compaction_id="c1",
                              first_post_compaction=True, status="completed", requested_provider="a",
                              prompt_tokens=1000, cached_tokens=20, cache_write_tokens=0,
                              completion_tokens=10, response_time_s=1.0, first_delta_s=0.2)
            with Journal(out / "billing" / "auto-01.jsonl") as journal:
                journal.write("billing", request_id="r1", actual_provider="A", actual_model="m",
                              cost_usd="0.002", billing_status="resolved")
            summary = summarize_attempt(out, task_id="t", policy="fixed", wall_time_s=4,
                                        check={"passed": True}, pi_error_type=None,
                                        request_limit_reached=False)
            self.assertEqual(summary["total_cost_usd"], "0.002")
            self.assertEqual(summary["compaction_count"], 1)
            self.assertEqual(summary["first_post_compaction_count"], 1)
            self.assertTrue(summary["task_success"])
            metrics = attempt_metrics(summary, "a")
            self.assertEqual(metrics["remaining_agent_calls_after_first_compaction"], 1)
            self.assertEqual(metrics["first_post_cached_tokens"], 20)

    def test_feasibility_accepts_one_observed_revision_but_not_missing_checks(self) -> None:
        endpoints = [{"tag": tag, "pricing": {"prompt": "0.000001", "completion": "0.000002"}}
                     for tag in ("a", "b")]
        manifest = {"model": "vendor/alias", "endpoints": endpoints}
        passes = {k: "pass" for k in ("tool_round_trip", "provider_identity", "cache_reads", "billing")}
        report = {"same_actual_model_across_endpoints": True,
                  "endpoints": {"a": passes, "b": passes}}
        selected = validate_feasibility(manifest, report, "vendor/alias", "a", "b")
        self.assertEqual(set(selected), {"a", "b"})
        estimate = planning_estimate(TaskRunConfig("vendor/alias"), selected, ("a", "b"), 1)
        self.assertGreater(Decimal(estimate), 0)
        report["endpoints"]["b"] = {**passes, "billing": "unknown"}
        with self.assertRaises(ValueError):
            validate_feasibility(manifest, report, "vendor/alias", "a", "b")


if __name__ == "__main__":
    unittest.main()
