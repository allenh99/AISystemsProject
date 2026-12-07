"""Offline checks for the policy comparison runner and the timing-control policy."""

from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from .compare import build_policy, estimate_call_cost, run_comparison
from .compare_summary import summarize
from .policy import FixedPolicy, RequestInfo, RoutingState, SwitchAtRequestPolicy
from .task_harness import TaskSpec
from .telemetry import Journal

PRICES = {"a": {"prompt": "0.000001", "input_cache_read": "0.0000001", "completion": "0.000002"},
          "b": {"prompt": "0.0000002", "input_cache_read": "0.00000002", "completion": "0.0000005"}}


class SwitchAtRequestTests(unittest.TestCase):
    def test_switches_after_n_agent_requests_ignoring_compaction(self) -> None:
        policy = SwitchAtRequestPolicy("a", "b", 2)
        state = RoutingState("a")
        picks = [policy.choose(RequestInfo({}), state).provider,
                 policy.choose(RequestInfo({}, kind="compaction"), state).provider,
                 policy.choose(RequestInfo({}), state).provider,
                 policy.choose(RequestInfo({}, first_post_compaction=True), state).provider,
                 policy.choose(RequestInfo({}, kind="compaction"), state).provider]
        self.assertEqual(picks, ["a", "a", "a", "b", "b"])
        for bad in (("a", "a", 1), ("a", "b", 0), ("a", "b", 1.5)):
            with self.assertRaises(ValueError):
                SwitchAtRequestPolicy(*bad)

    def test_build_policy_returns_fresh_state_and_initial_provider(self) -> None:
        first, initial = build_policy("switch-at-request", "a", "b", adaptive_config=None, model="m", switch_after=1)
        first.choose(RequestInfo({}), RoutingState("a"))
        second, _ = build_policy("switch-at-request", "a", "b", adaptive_config=None, model="m", switch_after=1)
        self.assertEqual((initial, second.agent_requests), ("a", 0))
        self.assertEqual(build_policy("sticky", "a", "b", adaptive_config=None, model="m", switch_after=None)[1], None)
        with self.assertRaises(ValueError):
            build_policy("compaction-aware", "a", "b", adaptive_config=None, model="m", switch_after=None)

    def test_build_multi_policy_from_separate_config(self) -> None:
        config = {"schema": "compaction_aware_multi/v1", "model": "m", "providers": ["a", "b"],
                  "initial_provider": "a", "margin_usd": "0", "tokens_per_byte": "0.25",
                  "max_switches": None,
                  "prices": {tag: {field: "0" for field in
                                    ("uncached_input", "cached_read", "cache_write", "output", "request")}
                             for tag in ("a", "b")},
                  "boundaries": [{"attempts": 2, "turns": [{"kind": "agent",
                    "input_delta_tokens": 0, "output_tokens": 1,
                    "cached_fraction": {"a": "0", "b": "0"},
                    "cache_write_fraction": {"a": "0", "b": "0"}}]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "multi.json"
            path.write_text(json.dumps(config))
            policy, initial = build_policy("compaction-aware-multi", "a", "b", adaptive_config=None,
                                           multi_config=path, model="m", switch_after=None)
        self.assertEqual((policy.name, initial), ("compaction_aware_multi", "a"))


class RunComparisonTests(unittest.TestCase):
    def fake_attempt(self, task: TaskSpec, costs: dict[str, float | None]):
        def run(policy, initial, out: Path, marker: str):
            out.mkdir(parents=True)
            (out / "journals").mkdir()
            work = out / "work"
            import shutil
            shutil.copytree(task.seed, work)
            if policy.name == "fixed" and initial == "b":  # simulate a tampered test file
                (work / "tests" / "test_limits.py").write_text("# edited\n")
            switch_at = 2 if isinstance(policy, SwitchAtRequestPolicy) else None
            calls, providers = [], []
            with Journal(out / "journals" / "gateway.jsonl") as journal:
                for i in range(4):
                    provider = "b" if (switch_at is not None and i >= switch_at) else (initial or "a")
                    journal.write("routing_decision", policy=policy.name, switched=bool(i and provider != providers[-1]),
                                  first_post_compaction=i == 2, reason="r")
                    providers.append(provider)
                    calls.append({"kind": "agent", "first_post_compaction": i == 2, "status": "completed",
                                  "requested_provider": provider, "actual_provider": provider.upper(),
                                  "prompt_tokens": 1000, "cached_tokens": 500, "completion_tokens": 100,
                                  "cost_usd": costs.get(policy.name if initial != "b" else "fixed-b")})
            summary = {"task_success": True, "compaction_count": 1, "calls": calls, "total_cost_usd": None,
                       "wall_time_s": 10.0, "request_count": 4, "pending_charge_count": 0,
                       "failed_request_count": 0, "pi_error_type": None, "request_limit_reached": False,
                       "actual_models": ["m"], "actual_providers": sorted({p.upper() for p in providers})}
            if all(c["cost_usd"] is not None for c in calls):
                summary["total_cost_usd"] = str(sum(Decimal(str(c["cost_usd"])) for c in calls))
            else:
                summary["pending_charge_count"] = 4
            (out / "summary.json").write_text(json.dumps(summary))
            return summary
        return run

    def test_rotation_metrics_tampering_and_budget(self) -> None:
        from .calibration import DEFAULT_TASK
        task = TaskSpec.load(DEFAULT_TASK)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            make = lambda name: build_policy(name, "a", "b", adaptive_config=None, model="m", switch_after=2)
            result = run_comparison(
                policies=["fixed-a", "fixed-b", "switch-at-request"], repeats=2, make_policy=make,
                run_attempt=self.fake_attempt(task, {"fixed": 0.001, "fixed-b": 0.0002, "switch_at_request": None}),
                task=task, prices=PRICES, output=out, max_usd=Decimal("1"), initial_reserve_usd=Decimal("0.001"),
                log=lambda _: None)
            names = [(a["repeat"], a["policy"]) for a in result["attempts"]]
            self.assertEqual(names[:3], [(0, "fixed-a"), (0, "fixed-b"), (0, "switch-at-request")])
            self.assertEqual(names[3:], [(1, "fixed-b"), (1, "switch-at-request"), (1, "fixed-a")])
            by = {a["policy"]: a for a in result["attempts"] if a["repeat"] == 0}
            self.assertEqual(by["switch-at-request"]["requested_switches"], 1)
            self.assertTrue(by["switch-at-request"]["first_switch_at_compaction_boundary"])
            self.assertEqual(by["fixed-a"]["requested_switches"], 0)
            self.assertFalse(by["fixed-b"]["tests_unchanged"])
            self.assertTrue(by["fixed-a"]["tests_unchanged"])
            # Pending charges are budgeted from tokens: 4 x (500*1e-6 + 500*1e-7 + 100*2e-6) on A, 2 calls on B.
            self.assertEqual(Decimal(by["switch-at-request"]["spend_used_for_budget_usd"]),
                             2 * Decimal("0.00075") + 2 * Decimal("0.00016"))
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["by_policy"]["fixed-a"]["attempts"], 2)
            self.assertAlmostEqual(summary["by_policy"]["fixed-b"]["median_cost_vs_fixed_a"], -0.8)
            (out / "manifest.json").write_text(json.dumps({"task": "t", "provider_a": "a", "provider_b": "b",
                                                           "repeats": 2, "switch_after": 2}))
            report = summarize(out)
            self.assertIn("| fixed-b | 2 | 2/2 | 0/2 | $0.00080 | -80% |", report)
            self.assertIn("| switch-at-request | 2 | 2/2 | 2/2 | n/a | n/a |", report)  # pending: no resolved cost

        with tempfile.TemporaryDirectory() as tmp:  # the reserve stops before the cap is crossed
            result = run_comparison(
                policies=["fixed-a"], repeats=5, make_policy=make,
                run_attempt=self.fake_attempt(task, {"fixed": 0.001}), task=task, prices=PRICES,
                output=Path(tmp), max_usd=Decimal("0.012"), initial_reserve_usd=Decimal("0.004"),
                log=lambda _: None)
            self.assertEqual(result["stop_reason"], "budget_reserve_exceeded")
            self.assertLessEqual(result["spent_usd"], Decimal("0.012"))
            self.assertEqual(len(result["attempts"]), 2)
        with tempfile.TemporaryDirectory() as tmp:  # a 1x reserve lets one more attempt fit under the same cap
            result = run_comparison(
                policies=["fixed-a"], repeats=5, make_policy=make,
                run_attempt=self.fake_attempt(task, {"fixed": 0.001}), task=task, prices=PRICES,
                output=Path(tmp), max_usd=Decimal("0.012"), initial_reserve_usd=Decimal("0.004"),
                reserve_multiplier=Decimal(1), log=lambda _: None)
            self.assertEqual((len(result["attempts"]), result["spent_usd"]), (3, Decimal("0.012")))

    def test_parallel_runs_overlap_use_own_markers_and_reserve_in_flight_budget(self) -> None:
        import threading
        from .calibration import DEFAULT_TASK
        task = TaskSpec.load(DEFAULT_TASK)
        make = lambda name: build_policy(name, "a", "b", adaptive_config=None, model="m", switch_after=2)
        base = self.fake_attempt(task, {"fixed": 0.001, "fixed-b": 0.0002, "switch_at_request": 0.0005})
        barrier, lock, markers, live, peak = threading.Barrier(3, timeout=5), threading.Lock(), [], [0], [0]
        def run(policy, initial, out, marker):
            with lock:
                markers.append(marker)
                live[0] += 1
                peak[0] = max(peak[0], live[0])
                first_wave = len(markers) <= 3
            if first_wave:
                barrier.wait()  # raises BrokenBarrierError unless three attempts really run at once
            try:
                return base(policy, initial, out, marker)
            finally:
                with lock:
                    live[0] -= 1
        with tempfile.TemporaryDirectory() as tmp:
            result = run_comparison(policies=["fixed-a", "fixed-b", "switch-at-request"], repeats=2,
                                    make_policy=make, run_attempt=run, task=task, prices=PRICES, output=Path(tmp),
                                    max_usd=Decimal("1"), initial_reserve_usd=Decimal("0.001"), concurrency=3,
                                    log=lambda _: None)
            self.assertEqual(peak[0], 3)
            self.assertEqual(len(set(markers)), 6)  # one marker per attempt in parallel
            self.assertEqual([(a["repeat"], a["policy"]) for a in result["attempts"]],
                             [(0, "fixed-a"), (0, "fixed-b"), (0, "switch-at-request"),
                              (1, "fixed-b"), (1, "switch-at-request"), (1, "fixed-a")])
            self.assertFalse(any("error" in a for a in result["attempts"]))

        with tempfile.TemporaryDirectory() as tmp:  # three reserves fit under the cap; nothing more launches
            result = run_comparison(policies=["fixed-a"], repeats=6, make_policy=make,
                                    run_attempt=self.fake_attempt(task, {"fixed": 0.001}), task=task, prices=PRICES,
                                    output=Path(tmp), max_usd=Decimal("0.012"), initial_reserve_usd=Decimal("0.004"),
                                    concurrency=3, log=lambda _: None)
            self.assertEqual((len(result["attempts"]), result["stop_reason"]), (3, "budget_reserve_exceeded"))
            self.assertLessEqual(result["spent_usd"], Decimal("0.012"))

    def test_errors_are_recorded_and_unknown_routes_use_the_dearer_price(self) -> None:
        from .calibration import DEFAULT_TASK
        task = TaskSpec.load(DEFAULT_TASK)
        def boom(*_):
            raise RuntimeError("pi crashed")
        with tempfile.TemporaryDirectory() as tmp:
            result = run_comparison(policies=["fixed-a"], repeats=1,
                                    make_policy=lambda n: (FixedPolicy("a"), "a"), run_attempt=boom, task=task,
                                    prices=PRICES, output=Path(tmp), max_usd=Decimal("1"),
                                    initial_reserve_usd=Decimal("0.01"), log=lambda _: None)
            self.assertEqual(result["attempts"][0]["error"], "RuntimeError")  # type only, never message text
            self.assertEqual(result["spent_usd"], Decimal("0.01"))  # unknown spend: charged its reserve
        call = {"requested_provider": None, "prompt_tokens": 1000, "cached_tokens": 0, "completion_tokens": 0}
        self.assertEqual(estimate_call_cost(call, PRICES), Decimal("0.001"))


class LeakAuditTests(unittest.TestCase):
    def test_counts_session_lines_that_mention_task_folders(self) -> None:
        from .compare import outside_access_mentions
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(outside_access_mentions(out), 0)  # no sessions folder
            (out / "sessions").mkdir()
            (out / "sessions" / "s.jsonl").write_text(
                '{"cmd": "cat ../../routing_experiment/task_cases/x/hidden/forth_test.py"}\n'
                '{"cmd": "python3 forth_examples_test.py"}\n{"cmd": "ls /tmp/solution/"}\n')
            self.assertEqual(outside_access_mentions(out), 2)


class QualitySummaryTests(unittest.TestCase):
    def test_quality_table_and_paired_pass_rate(self) -> None:
        def row(policy, repeat, frac, solved):
            return {"policy": policy, "repeat": repeat, "task_success": solved == 12, "tests_unchanged": True,
                    "total_cost_usd": "0.01", "compaction_cost_usd": "0.002", "wall_time_s": 60.0,
                    "compaction_count": 3, "request_count": 50, "requested_switches": 0,
                    "first_switch_at_compaction_boundary": False, "score_pass_fraction": frac,
                    "score_files_fully_passing": solved, "score_files_total": 12, "score_mean_file_fraction": frac}
        rows = [row("fixed-a", 0, 0.90, 9), row("compaction-aware", 0, 0.85, 8),
                row("fixed-a", 1, 0.80, 7), row("compaction-aware", 1, 0.80, 7)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "manifest.json").write_text(json.dumps({"task": "exercism_hidden", "provider_a": "a",
                                                           "provider_b": "b", "repeats": 2, "switch_after": 4}))
            (out / "summary.json").write_text(json.dumps({"attempts": rows, "stop_reason": None,
                                                          "spent_usd_including_estimates": "0.04",
                                                          "pending_charges": 0}))
            report = summarize(out)
        self.assertIn("| fixed-a | 2 | 85.0% | 85.0% | 80.0%–90.0% | 8/12 | 85.0% |", report)
        self.assertIn("| fixed-a | -2.5% | 0/2 higher, 1 tied |", report)


if __name__ == "__main__":
    unittest.main()
