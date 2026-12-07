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
| `manifest.json` | feasibility, phase1, calibration | Run settings, model/endpoints, task hashes, capture time |
| `endpoint-snapshot.json` | feasibility | Raw OpenRouter endpoint list and prices on the run date |
| `summary.json` | feasibility, phase1, calibration | Checks or per-arm results, switch penalties, task outcome, charges |
| `summary-reconciled.json` | `phase1 --summarize` | Summary recomputed after late billing reconciliation |
| `report.json` | compaction_matrix, compactbench_pi | Per-case/strategy scores and costs (name `--output` `report.json`) |
| `*.csv` | `export_csv` | Tidy tables for plotting, derived from the summaries above |

Keep the raw folders until the analysis is final: `summary.json` can be
recomputed from them, but not the other way round. Back them up outside git if
they matter (for example, a zip of the run folder in shared storage).

## Plotting

The JSON summaries are nested. Flatten them into tidy CSV files, one row per
observation, with:

```sh
python3 -m routing_experiment.export_csv results/phase1-01 results/matrix-01
```

| File | One row per | Typical plot |
| --- | --- | --- |
| `phase1_arms.csv` | arm x repeat (`stage` pre/post, `route` stay/switch) | Cached vs uncached tokens per arm; cost per arm |
| `phase1_penalties.csv` | repeat | Slope plot of `pre_penalty_*` vs `post_penalty_*` (H2); `post_stay_cached_fraction` (H1) |
| `matrix_reads.csv` | case x strategy x cycle x reader | Score vs `cycle` by strategy; score vs cost; strategy x family heatmap |
| `matrix_errors.csv` | failed case x strategy | Check before plotting; failed rows are not in `matrix_reads.csv` |

Exports read only tracked files, so anyone with the repo can rerun them. Phase 1
prefers `summary-reconciled.json` when it exists. Empty cells mean unknown (NA in
R and pandas), never zero; drop or flag them deliberately. Costs keep their exact
decimal text and parse as numbers. In R:

```r
library(ggplot2)
pen <- read.csv("results/phase1-01/phase1_penalties.csv")
long <- rbind(data.frame(repeat_id = pen$repeat_id, stage = "pre", usd = pen$pre_penalty_cost_usd),
              data.frame(repeat_id = pen$repeat_id, stage = "post", usd = pen$post_penalty_cost_usd))
long$stage <- factor(long$stage, c("pre", "post"))
ggplot(long, aes(stage, usd, group = repeat_id)) + geom_line() + geom_point() +
  labs(y = "Switch penalty (USD, switch - stay)")
```

The plan's cost-versus-wall-time figure needs Phase 2 task runs; nothing exports it yet.

## Folder names

| Run | Command flag | Folder |
| --- | --- | --- |
| Endpoint discovery | `--output-dir` | `results/discovery-NN/` |
| Provider feasibility | `--output-dir` | `results/feasibility-NN/` |
| Phase 1 paired continuations | `--output-dir` | `results/phase1-NN/` |
| Fixed-provider coding-task calibration | `--output-dir` | `results/calibration-NN/` |
| Compaction matrix | `--output` | `results/matrix-NN/report.json` |
| Gateway runs (manual or Phase 2) | `--journal` | `results/<task>-<policy>-NN/journal.jsonl` (raw, untracked) |

## Before committing

- Run `git status results/` and check that only the files above are staged.
- Results are evidence, not code: commit them in their own commit, and never edit
  a tracked summary by hand. Recompute it from the raw folder instead.
- Manifests and summaries contain no prompts, answers, keys, or gateway tokens.
  Error messages in `failed_repeats` can include local Pi stderr, so skim them.
