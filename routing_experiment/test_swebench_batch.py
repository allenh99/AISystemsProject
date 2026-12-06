import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from routing_experiment import swebench_batch as batch

FAKE = """
import json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output-dir") + 1]); out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps({"error": None, "billing": {"total_cost_usd": "0.10"}}))
"""


def fake_command(args, iid, arm, out):
    return [sys.executable, "-c", FAKE, "--output-dir", str(out)]


class BatchTest(unittest.TestCase):
    def run_batch(self, root: Path, *extra: str) -> list[dict]:
        argv = ["--instances", "pytest-dev__pytest-5840", "django__django-13212", "--arms", "a=fixed:x/y",
                "b=router:cfg.json", "--output-dir", str(root), "--per-run-cap-usd", "0.25",
                "--env-file", "none", "--concurrency", "2", *extra]
        out = io.StringIO()
        with mock.patch.object(batch, "command", fake_command), redirect_stdout(out):
            batch.main(argv)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_arm_strategy_option(self):
        self.assertEqual(batch.parse_arm("m=fixed:morph/fp8"), ("m", "fixed", "morph/fp8", "pi-default"))
        self.assertEqual(batch.parse_arm("l=fixed:morph/fp8,strategy=ledger-code"),
                         ("l", "fixed", "morph/fp8", "ledger-code"))
        for bad in ("l=fixed:morph/fp8,strategy=nope", "l=fixed:morph/fp8,mode=x", "l=other:x"):
            with self.assertRaises(Exception):
                batch.parse_arm(bad)
        args = batch.main.__globals__["argparse"].Namespace(
            model="m", per_run_cap_usd=0.2, env_file="e", context_window=16384, reserve_tokens=4500,
            max_requests=1000, timeout=3600, swebench_python="py", summary_max_words=1500, keep_recent_tokens=0, max_output_tokens=16384)
        cmd = batch.command(args, "r1/pytest-dev__pytest-5840", ("l", "fixed", "morph/fp8", "truncate-task"), Path("o"))
        self.assertEqual(cmd[cmd.index("--compaction-strategy") + 1], "truncate-task")
        self.assertEqual(cmd[cmd.index("--keep-recent-tokens") + 1], "0")
        self.assertEqual(cmd[cmd.index("--max-output-tokens") + 1], "16384")
        self.assertEqual(cmd[cmd.index("--gateway-provider") + 1], "morph/fp8")

    def test_arm_order_rotates_per_instance(self):
        arms = [("a", "fixed", "x"), ("b", "router", "y")]
        self.assertEqual([(i, a[0]) for i, a in batch.jobs(["i1", "i2"], arms)],
                         [("i1", "a"), ("i1", "b"), ("i2", "b"), ("i2", "a")])

    def test_repeats_get_their_own_folders_and_keep_rotating(self):
        arms = [("a", "fixed", "x"), ("b", "router", "y")]
        self.assertEqual([(i, a[0]) for i, a in batch.jobs(["i1"], arms, repeats=2)],
                         [("r1/i1", "a"), ("r1/i1", "b"), ("r2/i1", "b"), ("r2/i1", "a")])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.run_batch(root, "--total-cap-usd", "5", "--repeats", "2")
            self.assertTrue((root / "r2" / "django__django-13212" / "b" / "summary.json").exists())
            with (root / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)
            self.assertEqual({r["repeat"] for r in rows}, {"r1", "r2"})
            self.assertEqual({r["instance"] for r in rows}, {"pytest-dev__pytest-5840", "django__django-13212"})

    def test_total_cap_counts_reservations_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # $0.50 cap, $0.25 per-run caps, $0.10 per run: two start; the third only once both finish
            # (0.20 + 0.25 <= 0.50); the fourth would need 0.30 + 0.25 > 0.50.
            events = self.run_batch(root, "--total-cap-usd", "0.50")
            self.assertEqual(sum("start" in e for e in events), 3)
            self.assertEqual(events[-1]["not_run_budget"], ["django__django-13212/a"])
            with (root / "results.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)
            # Resume with a bigger cap: only the missing job runs; finished spend is counted.
            events = self.run_batch(root, "--total-cap-usd", "1.00")
            self.assertEqual([e["start"] for e in events if "start" in e], ["django__django-13212/a"])
            self.assertEqual(events[0]["spent_usd"], "0.30")

    def test_agent_error_halts_new_runs(self):
        failing = FAKE.replace('"error": None', '"error": "agent_error"')
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(batch, "command",
                                  lambda args, iid, arm, out: [sys.executable, "-c", failing, "--output-dir", str(out)]):
            out = io.StringIO()
            with redirect_stdout(out):
                batch.main(["--instances", "pytest-dev__pytest-5840", "django__django-13212", "--arms", "a=fixed:x/y",
                            "--output-dir", tmp, "--per-run-cap-usd", "0.25", "--env-file", "none",
                            "--concurrency", "1", "--total-cap-usd", "5"])
            events = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(sum("start" in e for e in events), 1)
        self.assertTrue(events[-1]["halted_on_agent_error"])
        self.assertEqual(events[-1]["not_run_halted"], ["django__django-13212/a"])

    def test_interrupted_folder_is_set_aside_and_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pytest-dev__pytest-5840" / "a").mkdir(parents=True)
            self.run_batch(root, "--total-cap-usd", "5")
            self.assertTrue((root / "pytest-dev__pytest-5840" / "a.interrupted-1").is_dir())
            self.assertTrue((root / "pytest-dev__pytest-5840" / "a" / "summary.json").exists())


class RunSpendTest(unittest.TestCase):
    def test_null_total_falls_back_to_journal(self):
        import tempfile
        from decimal import Decimal
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "journals").mkdir()
            (folder / "journals" / "gateway.jsonl").write_text(
                json.dumps({"event": "request_started", "request_id": "a"}) + "\n"
                + json.dumps({"event": "request_finished", "request_id": "a", "inline_cost_usd": "0.03"}) + "\n")
            (folder / "summary.json").write_text(json.dumps({"billing": {"total_cost_usd": None}}))
            self.assertEqual(batch.run_spend(folder), Decimal("0.03"))
            (folder / "summary.json").write_text(json.dumps({"billing": {"total_cost_usd": "0.05"}}))
            self.assertEqual(batch.run_spend(folder), Decimal("0.05"))

if __name__ == "__main__":
    unittest.main()
