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

from .calibration import (DEFAULT_TASK, attempt_metrics, attempt_problem, invalidating_failures, outcome_ok,
                          planning_estimate, settle_billing, validate_feasibility)
from .policy import FixedPolicy, RecentLatencyPolicy, RequestInfo, RoutingState
from .task_harness import (HIDDEN_DIR, RequestLimitPolicy, TaskRunConfig, TaskSpec, check_task,
                           count_test_methods, pi_environment, score_tests, summarize_attempt,
                           verify_task_starts_failing, write_pi_config)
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

    def test_hidden_test_task_grades_in_a_scratch_copy_and_scores_per_file(self) -> None:
        task = TaskSpec.load(DEFAULT_TASK.parent.parent / "exercism_hidden" / "task.json")
        self.assertIsNotNone(task.hidden)
        hidden = sorted(task.hidden.glob("*_test.py"))
        self.assertEqual(len(hidden), 12)
        self.assertEqual(sum(count_test_methods(p) for p in hidden), 208)
        self.assertFalse(any(task.seed.rglob("*_test.py") and p.name in {h.name for h in hidden}
                             for p in task.seed.rglob("*")))  # full test files never reach the workspace
        for example in task.seed.glob("*_examples_test.py"):  # examples are a strict subset of the hidden tests
            full = task.hidden / example.name.replace("_examples_test", "_test")
            self.assertLess(count_test_methods(example), count_test_methods(full), example.name)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            shutil.copytree(task.seed, work)
            seed_result = check_task(task, work, 30)
            self.assertEqual((seed_result["passed"], seed_result["score"]["tests_passed"]), (False, 0))
            shutil.copytree(task.spec_path.parent / "solution", work, dirs_exist_ok=True)
            (work / "transpose.py").write_text("def transpose(text):\n    return text\n")  # mostly wrong
            result = check_task(task, work, 30)
            score = result["score"]
            self.assertFalse(result["passed"])
            self.assertEqual(score["files_fully_passing"], 11)
            row = score["by_file"]["transpose_test"]
            self.assertEqual((row["total"], row["outcome"]), (12, "ran"))
            self.assertLess(row["passed"], 12)
            self.assertEqual(score["tests_passed"], 208 - 12 + row["passed"])
            self.assertFalse((work / HIDDEN_DIR).exists())  # the agent's tree is never touched

    def test_scoring_survives_import_errors_and_hangs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "__init__.py").write_text("")
            (root / "pkg" / "good_test.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_a(self): pass\n"
                "    def test_b(self): self.fail()\n")
            (root / "pkg" / "broken_test.py").write_text(
                "import unittest\nimport missing_module\nclass T(unittest.TestCase):\n    def test_a(self): pass\n")
            (root / "pkg" / "hang_test.py").write_text(
                "import unittest, time\nclass T(unittest.TestCase):\n    def test_a(self): time.sleep(30)\n")
            # An agent-written module that shadows the stdlib must not be able to fake results.
            (root / "unittest.py").write_text("raise SystemExit('shadowed')\n")
            (root / "json.py").write_text("raise SystemExit('shadowed')\n")
            score = score_tests(root, "pkg/*_test.py", {"PATH": os.environ["PATH"]}, per_file_timeout_s=2)
            self.assertEqual({k: (v["passed"], v["total"], v["outcome"]) for k, v in score["by_file"].items()},
                             {"good_test": (1, 2, "ran"), "broken_test": (0, 1, "import_or_crash"),
                              "hang_test": (0, 1, "timeout")})
            self.assertEqual((score["tests_passed"], score["tests_total"], score["files_fully_passing"]), (1, 4, 0))
            self.assertAlmostEqual(score["mean_file_fraction"], 0.5 / 3)

    def test_graded_runs_of_scored_tasks_are_usable_without_full_marks(self) -> None:
        base = {"task_success": False, "pi_error_type": None, "request_limit_reached": False,
                "failed_request_count": 0, "unbilled_failed_request_count": 0, "compaction_count": 2,
                "pending_charge_count": 0, "provider_identity_ok": True, "score_pass_fraction": None}
        self.assertFalse(outcome_ok(base))  # unscored task: the check must pass
        self.assertTrue(attempt_problem(base))
        scored = {**base, "score_pass_fraction": 0.68}
        self.assertTrue(outcome_ok(scored))
        self.assertFalse(attempt_problem(scored))
        self.assertTrue(attempt_problem({**scored, "pi_error_type": "TimeoutError"}))  # still needs a complete run

    def test_hidden_tests_must_live_beside_the_spec_outside_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seed" / "inner").mkdir(parents=True)
            spec = root / "task.json"
            for hidden in ("seed/inner", "../elsewhere", "missing"):
                spec.write_text(json.dumps({"id": "t", "prompt": "p", "check": ["true"], "hidden_tests": hidden}))
                with self.assertRaises(ValueError, msg=hidden):
                    TaskSpec.load(spec)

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
            self.assertEqual(settings["retry"], {"enabled": True, "maxRetries": 6, "baseDelayMs": 2000})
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

    def test_cost_limit_refuses_dispatch_before_the_cap(self) -> None:
        from decimal import Decimal
        limited = RequestLimitPolicy(FixedPolicy("p/a"), 100, Decimal("0.05"), Decimal("0.01"))
        info, state = RequestInfo({"messages": []}), RoutingState("p/a")
        limited.choose(info, state)
        limited.observe("p/a", {"status": "completed", "inline_cost_usd": "0.03"})
        limited.choose(info, state)  # 0.03 + 0.01 bound <= 0.05
        limited.observe("p/a", {"status": "completed", "inline_cost_usd": None, "generation_id": "g"})
        self.assertEqual(limited.spent_usd, Decimal("0.04"))  # missing cost charged the bound
        limited.observe("p/a", {"status": "transport_error", "inline_cost_usd": None})  # unbilled
        limited.choose(info, state)  # 0.04 + 0.01 bound == cap: still allowed
        limited.observe("p/a", {"status": "completed", "inline_cost_usd": "0.005"})
        with self.assertRaisesRegex(ValueError, "cost limit"):
            limited.choose(info, state)  # 0.045 + 0.01 bound > 0.05
        self.assertTrue(limited.cost_limit_reached and limited.reached)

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

    def test_calibration_settles_billing_once_at_the_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            location = output / "attempts" / "r00-B"
            (location / "journals").mkdir(parents=True)
            with Journal(location / "journals" / "gateway.jsonl") as journal:
                journal.write("pi_event", pi_event="succeeded", compaction_id="c1")
                journal.write("request_finished", request_id="r1", kind="agent", status="completed",
                              generation_id="g1", requested_provider="b", first_post_compaction=True,
                              prompt_tokens=10, completion_tokens=1)
            summary = summarize_attempt(location, task_id="t", policy="fixed", wall_time_s=1,
                                        check={"passed": True}, pi_error_type=None, request_limit_reached=False)
            (location / "summary.json").write_text(json.dumps(summary))
            attempt = {**attempt_metrics(summary, "b"), "expected_provider_name": "DeepInfra",
                       "provider_identity_ok": False, "summary_path": "attempts/r00-B/summary.json"}
            self.assertFalse(attempt_problem(attempt))  # identity is not judged while billing is pending
            rounds, sleeps = [], []
            def reconcile(loc: Path, label: str) -> None:
                rounds.append(label)
                if len(rounds) == 2:  # the lookup resolves on the second round
                    (loc / "billing").mkdir(exist_ok=True)
                    with Journal(loc / "billing" / f"{label}.jsonl") as journal:
                        journal.write("billing", request_id="r1", cost_usd="0.004", actual_provider="DeepInfra",
                                      actual_model="m", billing_status="resolved")
            settle_billing(output, [attempt], reconcile, wait_s=100, poll_s=30, sleep=sleeps.append,
                           clock=lambda: 0.0, log=lambda _: None)
            self.assertEqual((rounds, sleeps), (["final-01", "final-02"], [30]))
            self.assertEqual((attempt["total_cost_usd"], attempt["pending_charge_count"]), ("0.004", 0))
            self.assertTrue(attempt["provider_identity_ok"])
            self.assertEqual(attempt["summary_path"], "attempts/r00-B/summary-reconciled.json")
            self.assertTrue((location / "summary-reconciled.json").exists())

            shutil.rmtree(location / "billing")  # never resolves: stops once the wait has passed
            attempt.update(pending_charge_count=1, summary_path="attempts/r00-B/summary.json")
            times = iter([0.0, 50.0, 200.0])
            rounds.clear()
            settle_billing(output, [attempt], lambda loc, label: rounds.append(label), wait_s=100,
                           sleep=lambda _: None, clock=lambda: next(times), log=lambda _: None)
            self.assertEqual(rounds, ["final-01", "final-02"])

    def test_inline_cost_fills_in_until_the_lookup_resolves(self) -> None:
        from .reconcile import pending_requests
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "journals").mkdir()
            with Journal(out / "journals" / "gateway.jsonl") as journal:
                journal.write("request_finished", request_id="r1", kind="agent", status="completed",
                              generation_id="g1", inline_cost_usd="0.0003", inline_provider="Crusoe")
                journal.write("request_finished", request_id="r2", kind="compaction", status="completed",
                              generation_id="g2", inline_cost_usd=None)
                journal.write("request_finished", request_id="r3", kind="agent", status="completed",
                              generation_id="g3", inline_cost_usd="0.0001")
                journal.write("billing", request_id="r3", cost_usd="0.00011", actual_provider="DeepInfra",
                              actual_model="m-dated", billing_status="resolved")
            path = out / "journals" / "gateway.jsonl"
            self.assertEqual(set(pending_requests([path])), {"r1", "r2"})  # default: the lookup decides
            self.assertEqual(set(pending_requests([path], accept_inline=True)), {"r2"})
            summary = summarize_attempt(out, task_id="t", policy="fixed", wall_time_s=1,
                                        check={"passed": True}, pi_error_type=None, request_limit_reached=False)
            r1, r2, r3 = summary["calls"]
            self.assertEqual((r1["cost_usd"], r1["billing_status"], r1["actual_provider"], r1["actual_model"]),
                             ("0.0003", "inline", "Crusoe", None))
            self.assertEqual((r2["cost_usd"], r2["billing_status"]), (None, "pending"))
            self.assertEqual((r3["cost_usd"], r3["billing_status"], r3["inline_cost_usd"]),
                             ("0.00011", "resolved", "0.0001"))  # the lookup wins when both exist
            self.assertEqual((summary["pending_charge_count"], summary["total_cost_usd"]), (1, None))

    def test_failed_request_without_generation_is_unbilled_not_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "journals").mkdir()
            with Journal(out / "journals" / "gateway.jsonl") as journal:
                journal.write("request_finished", request_id="r1", kind="agent", status="upstream_error",
                              http_status=521, generation_id=None, requested_provider="b")
                journal.write("request_finished", request_id="r2", kind="agent", status="completed",
                              generation_id="g2", requested_provider="b", prompt_tokens=10, completion_tokens=1)
                journal.write("billing", request_id="r2", cost_usd="0.001", billing_status="resolved")
                # A failed request that did get a generation ID can still be billed: keep it pending.
                journal.write("request_finished", request_id="r3", kind="agent", status="incomplete",
                              generation_id="g3", requested_provider="b")
            summary = summarize_attempt(out, task_id="t", policy="fixed", wall_time_s=1,
                                        check={"passed": True}, pi_error_type=None, request_limit_reached=False)
            self.assertEqual([c["billing_status"] for c in summary["calls"]], ["no_generation", "resolved", "pending"])
            self.assertEqual((summary["pending_charge_count"], summary["unbilled_failed_request_count"],
                              summary["failed_request_count"], summary["total_cost_usd"]), (1, 1, 2, None))
            (out / "billing").mkdir()
            with Journal(out / "billing" / "final-01.jsonl") as journal:
                journal.write("billing", request_id="r3", cost_usd="0.0005", billing_status="resolved")
            summary = summarize_attempt(out, task_id="t", policy="fixed", wall_time_s=1,
                                        check={"passed": True}, pi_error_type=None, request_limit_reached=False)
            self.assertEqual((summary["pending_charge_count"], summary["total_cost_usd"]), (0, "0.0015"))
            metrics = attempt_metrics(summary, "b")
            self.assertEqual(invalidating_failures(metrics), 1)  # r3 is not an unbilled failure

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
