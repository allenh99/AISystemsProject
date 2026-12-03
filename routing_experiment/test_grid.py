import json
import shutil
import tempfile
import threading
import unittest
from decimal import Decimal
from pathlib import Path

from .grid import Grid, check_feasibility, classify, journal_spend, plan_jobs
from .policy import MultiBoundaryCompactionAwarePolicy, SwitchAtRequestPolicy
from .task_harness import TaskSpec

TASK = Path(__file__).with_name("task_cases") / "exercism_parsing" / "task.json"
PRICES = {"a/x": {"prompt": "0.0000002", "input_cache_read": "0.000000005", "completion": "0.0000008"},
          "b/x": {"prompt": "0.0000001", "input_cache_read": "0.000000005", "completion": "0.0000004"}}


def spec(root: Path, **over):
    feas = root / "feas"
    feas.mkdir(exist_ok=True)
    (feas / "manifest.json").write_text(json.dumps({"model": "m", "endpoints": [
        {"tag": t, "pricing": {**p, "input_cache_read": p["input_cache_read"]}} for t, p in PRICES.items()]}))
    base = {"task": str(TASK), "model": "m", "provider_a": "a/x",
            "pairs": {"close": {"provider": "b/x", "feasibility": str(feas)}},
            "windows": [{"name": "32k", "context_window": 32768, "reserve_tokens": 10000, "run_cap_usd": "0.05"}],
            "repeats": 1, "concurrency": 2, "total_cap_usd": "1.00", "already_spent_usd": "0.01",
            "request_bound_usd": "0.01", "max_requests": 50, "wall_time_seconds": 100,
            "margin_usd": "0.00008", "tokens_per_byte": "0.269"}
    base.update(over)
    return base


def calls(provider: str, compactions: int = 2) -> list[dict]:
    """Agent calls with `compactions` compaction boundaries, 3 agent calls per segment."""
    out, prompt = [], 2000
    def call(kind, first=False, cached=0):
        return {"kind": kind, "status": "completed", "first_post_compaction": first, "prompt_tokens": prompt,
                "cached_tokens": cached, "cache_write_tokens": 0, "completion_tokens": 300, "cost_usd": "0.001",
                "requested_provider": provider, "actual_provider": provider}
    for _ in range(3):
        out.append(call("agent", cached=prompt // 2)); prompt += 1000
    for _ in range(compactions):
        out.append(call("compaction")); prompt = 3000
        out.append(call("agent", first=True, cached=1000)); prompt += 1000
        for _ in range(2):
            out.append(call("agent", cached=prompt - 500)); prompt += 1000
    return out


class FakeRunner:
    def __init__(self, fail=(), crash=()):
        self.fail, self.crash, self.started = set(fail), set(crash), []
        self.lock = threading.Lock()

    def __call__(self, policy, initial, folder: Path, marker, window):
        with self.lock:
            self.started.append((folder.name, policy))
        folder.mkdir(parents=True)
        task = TaskSpec.load(TASK)
        shutil.copytree(task.seed, folder / "work")
        (folder / "journals").mkdir()
        rows = [{"event": "request_finished", "inline_cost_usd": "0.001", "status": "completed", "generation_id": "g"}
                for _ in range(3)]
        (folder / "journals" / "gateway.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        if folder.name in self.crash:
            raise KeyboardInterrupt  # simulates a killed process: folder left without summary.json
        if folder.name in self.fail:
            raise RuntimeError("secret message that must not be stored")
        c = calls(initial)
        summary = {"calls": c, "task_success": False, "compaction_count": 2, "total_cost_usd": str(0.001 * len(c)),
                   "wall_time_s": 10.0, "request_count": len(c), "pending_charge_count": 0, "failed_request_count": 0,
                   "unbilled_failed_request_count": 0, "pi_error_type": None, "request_limit_reached": False,
                   "actual_models": [], "actual_providers": [initial],
                   "check": {"passed": False, "score": {"pass_fraction": 0.5, "tests_passed": 1, "tests_total": 2}}}
        (folder / "summary.json").write_text(json.dumps(summary))
        return summary


class GridTests(unittest.TestCase):
    def test_phases_cover_calibration_then_rotated_evaluation_and_share_fixed_a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = spec(Path(tmp), repeats=2, pairs={"close": {"provider": "b/x"}, "far": {"provider": "c/x"}},
                     windows=[{"name": "24k", "run_cap_usd": "0.1"}, {"name": "32k", "run_cap_usd": "0.1"}])
            phases = plan_jobs(s)
            self.assertEqual([p[0].phase for p in phases],
                             ["cal-24k", "eval-24k-r0", "cal-32k", "eval-32k-r0", "eval-24k-r1", "eval-32k-r1"])
            jobs = [j for p in phases for j in p]
            self.assertEqual(len(jobs), 2 * 3 + 4 * 7)  # 6 calibration + 2 repeats x 2 windows x 7 arms
            self.assertEqual(len({j.job_id for j in jobs}), len(jobs))
            r0, r1 = phases[1], phases[4]
            self.assertEqual(sum(j.arm == "fixed-a" for j in r0), 1)  # one fixed-A per window/repeat, shared
            self.assertEqual([j.arm for j in r1][-1], "fixed-a")  # rotated by one position

    def test_runs_derives_resumes_and_respects_total_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "grid"
            s = spec(Path(tmp))
            runner = FakeRunner(crash={"eval-32k-r0-multi-close"})
            grid = Grid(s, root, run_attempt=runner, prices=PRICES, log=lambda _: None)
            grid.prepare()
            with self.assertRaises(KeyboardInterrupt):
                grid.run()
            self.assertEqual(classify(root / "jobs" / "eval-32k-r0-multi-close"), "interrupted")
            meta = json.loads((root / "configs" / "32k-close.json").read_text())
            self.assertEqual(meta["switch_after"], 2)  # 3 agent calls before the first compaction, minus 1
            self.assertEqual(meta["boundaries"], 2)
            kinds = {name: type(p) for name, p in runner.started}
            self.assertIs(kinds["eval-32k-r0-multi-close"], MultiBoundaryCompactionAwarePolicy)
            self.assertIs(kinds["eval-32k-r0-timing-close"], SwitchAtRequestPolicy)
            # Resume: finished jobs are skipped, the interrupted one is kept aside and rerun.
            runner2 = FakeRunner()
            grid2 = Grid(s, root, run_attempt=runner2, prices=PRICES, log=lambda _: None)
            grid2.prepare()
            self.assertTrue((root / "jobs" / "eval-32k-r0-multi-close.interrupted-1").is_dir())
            grid2.run()
            self.assertEqual([n for n, _ in runner2.started], ["eval-32k-r0-multi-close"])
            ledger = json.loads((root / "ledger.json").read_text())
            self.assertEqual(ledger["interrupted"], {"eval-32k-r0-multi-close.interrupted-1": "0.003"})
            results = json.loads((root / "results.json").read_text())
            self.assertEqual(len(results["rows"]), 2 + 4)  # 2 calibration + 4 evaluation arms
            # Spent = already spent + attempts + interrupted spend.
            attempts = sum(Decimal(r["spend_used_for_budget_usd"]) for r in results["rows"])
            self.assertEqual(Decimal(ledger["spent_usd"]), Decimal("0.01") + attempts + Decimal("0.003"))
            # A changed spec is refused on resume.
            with self.assertRaisesRegex(ValueError, "spec.json differs"):
                Grid({**s, "repeats": 2}, root, run_attempt=runner2, prices=PRICES, log=lambda _: None).prepare()

    def test_total_cap_stops_before_launching_a_run_that_could_exceed_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "grid"
            # cap 0.08, already 0.01, run cap 0.05, each run spends 0.011: the second calibration run waits for
            # the first (0.01 + 0.05 + 0.05 > 0.08), and the first evaluation run would need 0.032 + 0.05 > 0.08.
            runner = FakeRunner()
            grid = Grid(spec(Path(tmp), total_cap_usd="0.08"), root, run_attempt=runner, prices=PRICES,
                        log=lambda _: None)
            grid.prepare()
            reason = grid.run()
            self.assertIsNotNone(reason)
            self.assertLessEqual(grid.spent(), Decimal("0.08"))
            self.assertEqual([n for n, _ in runner.started], ["cal-32k-A", "cal-32k-close"])

    def test_harness_errors_are_recorded_by_type_only_and_not_replayed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "grid"
            s = spec(Path(tmp))
            runner = FakeRunner(fail={"cal-32k-A"})
            grid = Grid(s, root, run_attempt=runner, prices=PRICES, log=lambda _: None)
            grid.prepare()
            grid.run()
            error = json.loads((root / "jobs" / "cal-32k-A" / "error.json").read_text())
            self.assertEqual(error["error"], "RuntimeError")
            self.assertNotIn("secret", (root / "results.json").read_text())
            self.assertEqual(error["spend_used_for_budget_usd"], "0.003")
            # Without A's calibration, the multi and timing arms cannot be derived; fixed arms still run.
            rows = {r["job_id"]: r for r in json.loads((root / "results.json").read_text())["rows"]}
            self.assertEqual(rows["eval-32k-r0-multi-close"]["error"], "derive_ValueError")
            self.assertNotIn("error", rows["eval-32k-r0-fixed-a"])
            runner2 = FakeRunner()
            grid2 = Grid(s, root, run_attempt=runner2, prices=PRICES, log=lambda _: None)
            grid2.prepare()
            grid2.run()
            self.assertNotIn("cal-32k-A", [n for n, _ in runner2.started])  # failed attempts are final

    def test_feasibility_evidence_can_come_from_another_probe_but_prices_must_agree(self) -> None:
        def folder(root: Path, name: str, cache_a: str, price_a: str = "0.0000002") -> str:
            f = root / name
            f.mkdir()
            ok = {k: "pass" for k in ("tool_round_trip", "provider_identity", "billing")}
            (f / "manifest.json").write_text(json.dumps({"model": "m", "endpoints": [
                {"tag": "a/x", "pricing": {"prompt": price_a}}, {"tag": "b/x", "pricing": {"prompt": "0.0000001"}}]}))
            (f / "summary-reconciled.json").write_text(json.dumps({
                "same_actual_model_across_endpoints": True, "ready_for_cache_study": cache_a == "pass",
                "endpoints": {"a/x": {**ok, "cache_reads": cache_a}, "b/x": {**ok, "cache_reads": "pass"}}}))
            return str(f)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            earlier, later = folder(root, "f12", "pass"), folder(root, "f16", "unknown")
            base = {"model": "m", "provider_a": "a/x", "pairs": {"far": {"provider": "b/x", "feasibility": later}}}
            with self.assertRaisesRegex(ValueError, "a/x has not passed"):
                check_feasibility(base)
            prices = check_feasibility({**base, "provider_evidence": {"a/x": earlier}})
            self.assertEqual(prices["a/x"], {"prompt": "0.0000002"})
            repriced = folder(root, "f13", "pass", price_a="0.0000003")
            with self.assertRaisesRegex(ValueError, "prices differ"):
                check_feasibility({**base, "provider_evidence": {"a/x": repriced}})

    def test_journal_spend_charges_the_bound_for_billed_calls_without_inline_cost(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "journals").mkdir()
            rows = [{"event": "request_finished", "inline_cost_usd": "0.002", "status": "completed"},
                    {"event": "request_finished", "inline_cost_usd": None, "status": "completed"},
                    {"event": "request_finished", "inline_cost_usd": None, "status": "transport_error"},
                    {"event": "routing_decision"}]
            (folder / "journals" / "gateway.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(journal_spend(folder, Decimal("0.01")), Decimal("0.012"))
            self.assertEqual(journal_spend(Path(tmp) / "missing", Decimal("0.01")), Decimal(0))


if __name__ == "__main__":
    unittest.main()
