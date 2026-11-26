# Experiment results

Each run writes to its own new folder here. The tools refuse to overwrite an
existing output, so number runs instead of reusing names. Run commands from the
repository root; default paths are relative to the current directory.

## What is tracked

Git tracks only the small files that describe a run and its outcome. Raw logs,
Pi session copies, and per-arm Pi config stay on the machine that ran them
(`*.jsonl` is ignored everywhere in the repo).

| Tracked file | Written by | Contents |
| --- | --- | --- |
| `manifest.json` | feasibility, phase1 | Run settings, versions, model/endpoints, capture time |
| `endpoint-snapshot.json` | feasibility | Raw OpenRouter endpoint list and prices on the run date |
| `summary.json` | feasibility, phase1 | Checks or per-arm results, switch penalties, totals, problems |
| `summary-reconciled.json` | `phase1 --summarize` | Summary recomputed after late billing reconciliation |
| `report.json` | compaction_matrix, compactbench_pi | Per-case/strategy scores and costs (name `--output` `report.json`) |

Keep the raw folders until the analysis is final: `summary.json` can be
recomputed from them, but not the other way round. Back them up outside git if
they matter (for example, a zip of the run folder in shared storage).

## Folder names

| Run | Command flag | Folder |
| --- | --- | --- |
| Endpoint discovery | `--output-dir` | `results/discovery-NN/` |
| Provider feasibility | `--output-dir` | `results/feasibility-NN/` |
| Phase 1 paired continuations | `--output-dir` | `results/phase1-NN/` |
| Compaction matrix | `--output` | `results/matrix-NN/report.json` |
| Gateway runs (manual or Phase 2) | `--journal` | `results/<task>-<policy>-NN/journal.jsonl` (raw, untracked) |

## Before committing

- Run `git status results/` and check that only the files above are staged.
- Results are evidence, not code: commit them in their own commit, and never edit
  a tracked summary by hand. Recompute it from the raw folder instead.
- Manifests and summaries contain no prompts, answers, keys, or gateway tokens.
  Error messages in `failed_repeats` can include local Pi stderr, so skim them.
