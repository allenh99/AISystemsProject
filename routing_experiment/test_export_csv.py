"""Offline checks for the tidy CSV exports. Standard library only."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from .export_csv import ARM_COLUMNS, PENALTY_COLUMNS, READ_COLUMNS, export, main

ARM = {"requested_provider": "a/fp8", "actual_provider": "A", "actual_model": "m", "status": "completed",
       "prompt_tokens": 1000, "cached_tokens": 250, "cache_write_tokens": None, "uncached_tokens": 750,
       "completion_tokens": 3, "cost_usd": "0.00075", "billing_status": "resolved",
       "upstream_to_first_delta_s": 0.3, "response_time_s": 0.5}


def phase1_summary() -> dict:
    def rep(i, order, problems=()):
        return {"repeat": i, "repeat_id": f"r{i:02d}-x", "order": order,
                "prime": {"requests": 2, "cost_usd": "0.0001"}, "warm": {"requests": 3, "cost_usd": "0.003"},
                "compaction": {"tokens_before": 5000, "estimated_tokens_after": 2000, "summary_chars": 800,
                               "requests": 1, "cost_usd": "0.001"},
                "arms": {"post_switch_B": {**ARM, "cost_usd": None, "billing_status": "pending"},
                         "pre_stay_A": ARM, "pre_switch_B": ARM, "post_stay_A": ARM},
                "switch_penalty": {"pre": {"cost_usd": "0.004", "uncached_tokens": "4000", "cached_tokens": "-4000"},
                                   "post": {"cost_usd": None, "uncached_tokens": "500", "cached_tokens": "-500"},
                                   "post_minus_pre_cost_usd": None},
                "h1": {"post_stay_cached_fraction": 0.25, "pre_stay_cached_tokens": 4000,
                       "post_stay_cached_tokens": 250},
                "problems": list(problems)}
    return {"aggregate": {}, "failed_repeats": [], "repeats": [
        rep(1, ["pre_switch_B", "pre_stay_A", "compact", "post_switch_B", "post_stay_A"], ["post_switch_B: x"]),
        rep(0, ["pre_stay_A", "pre_switch_B", "compact", "post_stay_A", "post_switch_B"]),
    ]}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class Phase1ExportTests(unittest.TestCase):
    def test_arms_and_penalties_are_tidy_with_na_for_unknowns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "summary.json").write_text(json.dumps(phase1_summary()))
            (run / "repeats.jsonl").write_text("")
            export(run)
            arms = read(run / "phase1_arms.csv")
            self.assertEqual(list(arms[0]), ARM_COLUMNS)
            self.assertEqual(len(arms), 8)
            self.assertEqual([r["repeat_index"] for r in arms], ["0"] * 4 + ["1"] * 4)  # sorted
            first = arms[0]
            self.assertEqual((first["arm"], first["stage"], first["route"]), ("pre_stay_A", "pre", "stay"))
            self.assertEqual(first["cached_fraction"], "0.25")
            self.assertEqual(first["cache_write_tokens"], "")  # unknown stays empty, never 0
            self.assertEqual(first["repeat_has_problems"], "FALSE")
            switch_b = next(r for r in arms if r["repeat_index"] == "1" and r["arm"] == "post_switch_B")
            self.assertEqual((switch_b["cost_usd"], switch_b["run_position"], switch_b["repeat_has_problems"]),
                             ("", "3", "TRUE"))
            pen = read(run / "phase1_penalties.csv")
            self.assertEqual(list(pen[0]), PENALTY_COLUMNS)
            self.assertEqual(len(pen), 2)
            self.assertEqual((pen[0]["pre_penalty_cost_usd"], pen[0]["post_penalty_cost_usd"]), ("0.004", ""))
            self.assertEqual((pen[1]["pre_first_arm"], pen[1]["problems"]), ("pre_switch_B", "post_switch_B: x"))

    def test_reconciled_summary_wins_and_reexport_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "summary.json").write_text(json.dumps(phase1_summary()))
            fixed = phase1_summary()
            fixed["repeats"] = fixed["repeats"][1:]
            (run / "summary-reconciled.json").write_text(json.dumps(fixed))
            self.assertEqual(export(run)["source"], "summary-reconciled.json")
            self.assertEqual(len(read(run / "phase1_penalties.csv")), 1)
            export(run)  # derived files are rewritten, not refused
            self.assertEqual(len(read(run / "phase1_arms.csv")), 4)


class MatrixExportTests(unittest.TestCase):
    def test_reads_flatten_and_errors_split_out(self) -> None:
        report = {"results": [
            {"case_id": "c1", "family": "buried_constraint", "difficulty": "medium", "strategy": "ledger",
             "compactor_model": "or/a", "summary_model": "or/a", "cycles": [
                 {"cycle": 0, "n_turns": 40, "n_probes": 5, "tokens_before": 6000, "estimated_tokens_after": 900,
                  "summary_chars": 3000, "agent_cost_usd": "0.01", "compaction_cost_usd": "0.002", "reads": [
                      {"reader_model": "or/a", "score": 0.8, "failed_batches": 0,
                       "probe_results": [{}] * 5, "reader_cost_usd": "0.001"},
                      {"reader_model": "or/b", "score": None, "failed_batches": 1,
                       "probe_results": [], "reader_cost_usd": None}]}]},
            {"case_id": "c2", "strategy": "truncate", "error": "Pi compact failed: x"}]}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "report.json").write_text(json.dumps(report))
            main([str(folder)])
            reads = read(folder / "matrix_reads.csv")
            self.assertEqual(list(reads[0]), READ_COLUMNS)
            self.assertEqual([(r["reader_model"], r["score"], r["probes_scored"]) for r in reads],
                             [("or/a", "0.8", "5"), ("or/b", "", "0")])
            self.assertEqual(reads[0]["family"], "buried_constraint")
            errors = read(folder / "matrix_errors.csv")
            self.assertEqual([(e["case_id"], e["strategy"]) for e in errors], [("c2", "truncate")])

    def test_unknown_folder_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                export(Path(tmp))


if __name__ == "__main__":
    unittest.main()
