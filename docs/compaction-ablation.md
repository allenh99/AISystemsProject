# Compaction-strategy ablation: plan and commands

Budget: **$2.40 hard ceiling** of the $2.50 allowed. CompactBench is capped at $0.60
and SWE-bench at $1.80. Each harness enforces its own cap before every dispatch.
Planned with Codex (gpt-6-astra, high effort) on Dec 5, 2026, with two changes:
the no-summary floor keeps the task (`truncate-task`), and the ledger has coding
sections (`ledger-code`).

## Question

How does the compaction strategy change (a) what survives a compaction, (b) the
agent's cost, time and success, and (c) compaction's share of the work, and with
it how much a compaction-aware router can gain? From the report's formula, the
router's advantage is compaction's share of the cost gap minus its share of the time gap.

## Strategies (Pi extensions in `routing_experiment/pi_strategies/`)

| Strategy | Model call | What it is |
|---|---|---|
| `pi-default` | yes (Pi's own, about 2 calls) | Pi's built-in structured summary with file tracking (the baseline) |
| `truncate-task` | none | Drops history; the "summary" is only the original task. This is the no-summary floor for a coding agent |
| `ledger-code` | yes | A typed work ledger (task, files, findings, commands, decisions, next steps), updated in place |
| `ledger` | yes | The same representation with CompactBench's sections (people, rules, values) |
| `full-replace` | yes | One free-form summary, with no template and no file tracking |
| `extractive` | none | Keeps regex-selected "state" sentences (the CompactBench baseline) |
| `truncate` | none | Drops history and keeps the last 2k tokens (CompactBench only) |

Fixed for every strategy: `keepRecentTokens` 0 (except `truncate`), reserve 4,500,
and the 1,500-word summary instruction. Every strategy has the same output limit
(`PI_SUMMARY_MAX_TOKENS` = 8,192).

## Integrity fixes this needed

- **Summary calls from strategies.** These calls (`modelRegistry.complete`) bypass
  Pi's `before_provider_headers` hook. The gateway would then have rejected them
  and invalidated the run. Now the bridge hands its acknowledged compaction
  headers to the strategy through `globalThis`. The bridge loads before the
  strategy, and a strategy fails if no compaction is open.
- **Partial summaries.** A summary whose stop reason is `length`, `error` or
  `aborted` is rejected, and the compaction is cancelled. After 3 failed
  compactions in a row the run is aborted, labelled `agent_aborted` and still graded.
- **CompactBench billing.** CompactBench runs through the gateway: one gateway
  and bridge per Pi process, every request pinned to Morph, and a shared total
  cap read before every dispatch. Billed costs come from the journals, and Pi
  gets no host configuration.

## Run order (stop on any sync error, wrong provider, or missing billing)

1. **CompactBench**: 8 cases × 4 cycles × 5 strategies, $0.80 total for CompactBench.

   First attempt (`compactbench-01`, stopped after case 1, plus a one-case check;
   $0.062 together): `ledger-code` and `ledger` spent the whole 8,192-token
   output limit reasoning and never finished a summary. Two fixes: strategy
   summary calls now send Pi's own summarization system prompt (they sent none),
   and the output limit is 16,384 for every strategy, `pi-default` included.
   `ledger` (CompactBench's sections) was dropped to fit the budget; at
   about $0.08 per case, the earlier $0.54 estimate was too low.

   ```bash
   python -m routing_experiment.compaction_matrix \
     --compactor-model openrouter/deepseek/deepseek-v4.1-flash-1017 \
     --strategies truncate extractive pi-default ledger-code full-replace \
     --max-output-tokens 16384 \
     --gateway-provider morph/fp8 --total-cap-usd 0.73 --env-file ../.env \
     --raw-dir ../swebench-runs/compactbench-02 --output results/compactbench-02/report.json --execute
   ```

2. **SWE-bench smoke test**: 1 instance × 3 strategies at 16k on fixed Morph, $0.60 cap.

   ```bash
   python -m routing_experiment.swebench_batch --instances pytest-dev__pytest-5787 \
     --arms pidefault=fixed:morph/fp8 truncate=fixed:morph/fp8,strategy=truncate-task \
            ledger=fixed:morph/fp8,strategy=ledger-code \
     --context-window 16384 --output-dir ../swebench-runs/strategy-16k-smoke \
     --total-cap-usd 0.60 --per-run-cap-usd 0.20 --concurrency 3 \
     --env-file ../.env --swebench-python ../.venv-swebench/bin/python
   ```

3. **SWE-bench main batch**: the other 9 predeclared instances, with the cap set
   to $1.80 minus the smoke test's spend.

   ```bash
   python -m routing_experiment.swebench_batch \
     --instances pytest-dev__pytest-5840 django__django-13128 django__django-13212 django__django-13344 \
                 django__django-13346 django__django-13401 sympy__sympy-13852 sympy__sympy-13877 sympy__sympy-13974 \
     --arms pidefault=fixed:morph/fp8 truncate=fixed:morph/fp8,strategy=truncate-task \
            ledger=fixed:morph/fp8,strategy=ledger-code \
     --context-window 16384 --output-dir ../swebench-runs/strategy-16k-01 \
     --total-cap-usd <1.80 - smoke spend> --per-run-cap-usd 0.20 --concurrency 6 \
     --env-file ../.env --swebench-python ../.venv-swebench/bin/python
   ```

4. **Analysis**

   ```bash
   python -m routing_experiment.strategy_analysis \
     --swebench ../swebench-runs/strategy-16k-smoke ../swebench-runs/strategy-16k-01 \
     --compactbench results/compactbench-01/report.json --output results/strategy-ablation-01/report.json
   ```

## What can and cannot be claimed

- 10 SWE-bench pairs detect only differences of roughly 25–30% or more in cost
  or time; resolve counts are descriptive (1 task = 10 points).
- The router advantage per strategy is **modelled** from each strategy's own
  calls, under fixed DeepInfra speed regimes. These runs measure no new routing.
  Validation: on the existing 16k Morph runs the model gives +15% (slow regime)
  and +35% (fast). The measured estimates were +18% and +32%.
- `truncate-task` has no compaction calls, so its routing advantage is 0 by construction.
- CompactBench here is the repository's Pi adaptation (transcripts pasted as
  data, readers in Pi sessions), not the official leaderboard protocol.

## Results: CompactBench (`compactbench-02`, Dec 6, 2026)

8 cases (one per family) × 4 cycles, one reader (the compactor model), all 693
requests on Morph, none failed, no errors. Billed $0.4205 (plus $0.0618 for the
stopped first attempt, so $0.48 in all). Report: `results/compactbench-02/report.json`;
summary: `results/compactbench-02/analysis.json`.

| Strategy | Mean recall | Cycle 1 → 4 | Weakest family | Compaction calls | Summary output tokens (median / max) | Compaction cost |
|---|---|---|---|---|---|---|
| `pi-default` | **0.94** | 0.96 → 0.90 | reference_resolution 0.83 | 64 (2 per compaction) | 2,218 / 7,062 | $0.099 |
| `ledger-code` | 0.86 | 0.88 → 0.83 | entity_confusion 0.16 | 32 | 4,963 / 9,764 | $0.102 |
| `full-replace` | 0.85 | 1.00 → 0.74 | provenance_authority 0.58 | 32 | 4,795 / 6,820 | $0.093 |
| `extractive` | 0.59 | 0.57 → 0.57 | reference_resolution 0.08 | 0 | — | $0 |
| `truncate` | 0.25 | 0.25 → 0.21 | reference_resolution 0.04 | 0 | — | $0 |

Output tokens include reasoning. `ledger-code` peaked at 9,764 output tokens,
above the old 8,192 limit. With one case per family, family scores rest on a
single transcript each; read them as descriptive.

## Results: SWE-bench smoke (`strategy-16k-smoke`, pytest-5787, Dec 6, 2026)

16k window, 16,384 output limit, all requests on Morph, no gateway rejections. $0.235 in all.

| Arm | Outcome | Requests | Compactions (ok / failed) | Cost |
|---|---|---|---|---|
| `pi-default` | resolved | 53 | 8 / 0 | $0.029 |
| `ledger-code` | `agent_output_truncated` (not graded) | 17 | 3 / 1 | $0.016 |
| `truncate-task` | resolved, but stopped at the $0.20 per-run cap | 710 | 177 / 0 | $0.190 |

- `truncate-task` thrashes: with no memory of its work, the agent re-explores,
  refills the window and compacts again about every 4 requests. It resolved only
  because its edits stay on disk across compactions.
- `ledger-code`'s run ended on an agent request whose prompt (30,500 tokens) was
  larger than the 16k window, the same failure that ended 15 of 45 earlier 16k
  Morph runs; it is not strategy-specific. Its first compaction was cancelled
  (no summary text) and the next one succeeded.

## Results: SWE-bench (`strategy-16k-smoke` + `strategy-16k-01`, 10 instances × 3 strategies, Dec 6, 2026)

16k window, 16,384 output limit, fixed Morph, $0.10 per-run cap (the smoke run had
$0.20). Main batch billed $1.392, which includes $0.242 for 6 runs that were cut off
and re-run after a spend-accounting fix (a summary whose total was null because
a charge was pending had been counted as $0; it now falls back to the journal).
Analysis: `results/strategy-ablation-01/report.json`.

| Strategy | Resolved | Ended by | Cost | Model time | Requests | Compaction share of cost | Summary tokens (median) |
|---|---|---|---|---|---|---|---|
| `pi-default` | 5/10 | 3 truncated, 1 cost cap | $0.369 | 46 min | 536 | 43% | 2,743 |
| `ledger-code` | 1/10 | 7 truncated (none with a patch) | $0.277 | 33 min | 347 | 50% | 3,523 |
| `truncate-task` | 3/10 | 5 cost cap, 4 truncated | $0.756 | 66 min | 2,501 | 0% | — |

Paired with `pi-default` (bootstrap over the 10 instances):
- `truncate-task`: cost ×2.05 [1.29, 3.43], model time ×1.43 [0.91, 2.41].
- `ledger-code`: cost ×0.75 [0.39, 1.62], model time ×0.71 [0.41, 1.43]. It costs
  less mainly because its runs ended early, so this is not an efficiency gain.

Modelled router advantage (agent on Morph, compaction calls on DeepInfra flex):

| Strategy | Slow regime | Fast regime |
|---|---|---|
| `pi-default` | +16% [13, 21] | +25% [18, 35] |
| `ledger-code` | +19% [15, 27] | +29% [20, 57] |
| `truncate-task` | 0 (no compaction calls) | 0 |

"Truncated" (`agent_output_truncated`) has two forms at a 16k window: the agent's
reasoning used up the room left in the window (prompt + output ≈ 11–13k), or a
tool result pushed the prompt past the window (25–39k prompts, 1 output token).
All 7 `ledger-code` truncations ended without a patch; one more ledger
compaction timed out. With 10 instances, the 1 vs 5 resolve gap is descriptive,
not significant.
