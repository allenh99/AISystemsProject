# Preliminary results: compaction-aware routing (2026-12-01)

**Pair:** A = `crusoe/fp8` (where every run starts), B = `deepinfra/fp8/flex`. Both serve the same dated model, `deepseek/deepseek-v4.1-flash-20261017` (confirmed in feasibility-06).

**List prices per million tokens:**

| | Input | Cache read | Output |
|---|---|---|---|
| A (Crusoe) | $0.1885 | $0.00455 | $0.78 |
| B (DeepInfra flex) | $0.0784 | $0.00235 | $0.235 |

B is 2.4× cheaper on input and 3.3× cheaper on output.

**Spend:** about $0.43 of the $1.00 cap. The pipeline's running total says $0.457 because it counts the stuck calibration-11 attempt at a conservative $0.03; that attempt's real cost was $0.0039.

| Step | Spend |
|---|---|
| feasibility | $0.007 |
| calibration-10 | $0.027 |
| comparison-01 | $0.090 |
| calibration-11 (aborted) | $0.016 |
| calibration-12 | $0.059 |
| comparison-02 | $0.232 |

**Two tasks, each run the same way:**
1. Calibrate (3 repeats per provider).
2. Derive this pair's compaction-aware config from that calibration only.
3. Compare 5 policies × 5 repeats, rotating the policy order each repeat.

The tasks are `config_limit_split` (comparison-01) and `exercism_parsing` (comparison-02).

## Headline

| | config_limit_split | exercism_parsing |
|---|---|---|
| Compaction-aware vs fixed A, median cost | **−39%** (cheaper in 5/5 pairs) | **−40%** (cheaper in 4/4 valid pairs) |
| Quality, compaction-aware | 5/5 solved, 5/5 tests untouched | 4/5 solved; the failure was an A-side rate limit before any routing decision (see below) |
| Switch-at-request vs fixed A | −61% (switched after 2 agent requests) | −57% (switched after 4 agent requests) |
| Fixed B vs fixed A | −71% | −76% |
| Wall time, fixed A → compaction-aware → fixed B | 25 s → 38 s → 48 s | 37 s → 116 s → 144 s |

**The claim that holds on both tasks:** starting on A and switching to B at the first compaction cuts spend by about 40% compared with staying on A, at the same success rate. The policy decided to switch in every run that reached a compaction.

**The claim that doesn't hold yet:** that the compaction boundary is the best moment to switch. Switching earlier was cheaper on both tasks, and B alone was cheaper still. See "Timing" below.

## Comparison-01: config_limit_split, 25 runs

| Policy | Success | Tests unchanged | Median cost | vs fixed A | Cost range | Median wall | Switched |
|---|---|---|---|---|---|---|---|
| fixed A | 5/5 | 5/5 | $0.00604 | — | $0.00522–0.00677 | 25 s | 0/5 |
| **compaction-aware** | 5/5 | 5/5 | **$0.00368** | **−39%** | $0.00355–0.00387 | 38 s | 5/5, all at the compaction boundary |
| switch-at-request (after 2) | 5/5 | 5/5 | $0.00232 | −61% | $0.00206–0.00279 | 47 s | 5/5 |
| sticky (OpenRouter chooses) | 5/5 | 5/5 | $0.00298 | −51% | $0.00179–0.00691 | 41 s | provider changed mid-run in 1/5 |
| fixed B | 5/5 | 5/5 | $0.00178 | −71% | $0.00172–0.00210 | 48 s | 0/5 |

**Paired by repeat (compaction-aware minus baseline):**
- vs fixed A: −$0.00242, cheaper in 5/5 (p=0.062, the floor for n=5).
- vs switch-at-request: +$0.00147, dearer in 5/5.
- vs fixed B: dearer in 5/5.

**Forecast:** savings at the decision point were forecast at $0.0020; the realised median was $0.0024.

## Comparison-02: exercism_parsing, 25 runs

| Policy | Success | Tests unchanged | Median cost | vs fixed A | Cost range | Median wall | Compactions | Requests |
|---|---|---|---|---|---|---|---|---|
| fixed A | 5/5 | 5/5 | $0.01425 | — | $0.01150–0.01910 | 37 s | 3 | 22 |
| **compaction-aware** | 4/5* | 5/5 | **$0.00861** (valid runs only: $0.00873) | **−40%** | $0.00671–0.01020 (valid runs) | 116 s | 3 | 26 |
| switch-at-request (after 4) | 5/5 | 5/5 | $0.00613 | −57% | $0.00508–0.00745 | 151 s | 3 | 19 |
| sticky | 5/5 | 5/5 | $0.01343 | −6% | $0.00451–0.03023 | 106 s | 3 | 23 |
| fixed B | 5/5 | 5/5 | $0.00346 | −76% | $0.00329–0.00462 | 144 s | 3 | 23 |

\* **About the failed run (r04 compaction-aware):**
- Crusoe returned HTTP 429 (rate limited) on 5 of its first 11 requests. Pi gave up (`RuntimeError`) before the first compaction, so the policy never made a decision.
- That makes it an infrastructure failure on the starting provider, not a policy failure. Fixed A would have hit the same thing.
- Across all 556 requests in comparison-02 there were 6 failures, all Crusoe 429s.
- The summary script counts this run as "cheaper than fixed A" because it stopped early. Ignore that: drop repeat 4 and the paired result is 4/4.

**Paired by repeat (repeats 0–3, compaction-aware minus baseline):**
- vs fixed A: cheaper in 4/4.
- vs switch-at-request: dearer in 4/4.
- vs fixed B: dearer in 4/4.

**Forecast:** savings at the decision point were forecast at $0.0043 (range $0.0039–0.0051). That is conservative compared with the roughly $0.0055–0.009 gap to fixed A, the same direction as in comparison-01.

## Timing: why switching earlier keeps winning

- **The cost of switching depends on how big the context is at that moment.** Losing A's warm cache costs about (context tokens) × ($0.0784 − $0.00235)/M on B's first request: roughly $0.0004 at 5k tokens.
- **Every request that stays on A pays a large premium instead:** 2.4× on input and 3.3× on output.
- With a gap that size, the one-time cache loss is small next to staying on A even a few more requests. So "switch as early as possible" wins, and "start on B" wins most of all.
- **The comparison-02 timing control was meant to be late but wasn't.**
  - I set it to switch one agent request before the earliest first compaction seen in calibration-12, which came out to 4.
  - In the comparison runs, compaction-aware hit its first compaction much later: its switch landed at routing decision 6, 11, 12 and 10.
  - So the control again switched earlier than compaction-aware. It did not test switching just before compaction, when the context is largest.
- **A fair timing test has to be relative to each run's own compaction.** For example: switch when the estimated context reaches 90% of the compaction trigger, measured with the same byte-based estimate the policy already uses.
- **Where compaction-aware logic should matter is a small price gap.** With the earlier DeepInfra→Pearl pair, near break-even, the calibrated policy correctly chose not to switch. The gateway's pricing is the same in both cases; whether switching pays depends on the gap.

## The real trade-off is latency (and reliability)

- **DeepInfra flex is much slower:** 2× the wall time on config_limit_split and about 4× on Exercism (144 s vs 37 s).
- **Compaction-aware sits in between on both tasks.** It is not dominated: it is cheaper than A and faster than B.
- **For this pair, the argument for compaction-aware is:** "start on the fast, expensive provider, and move to the cheap, slow one once compaction gives a cheap moment to switch." It is not "cheapest overall."
- **Sticky (OpenRouter's own choice) is unpredictable:**
  - It ran entirely on one provider or the other, or changed provider mid-run; on Exercism it ranged from $0.0045 to $0.030.
  - Its median was barely below fixed A on Exercism.
  - It is the worst for planning a budget.
- **Crusoe rate-limited us (429).** DeepInfra flex refused requests outright (HTTP 521) in the overnight run. Both cost retries, and one run died.

## Fixes made during this round

- **Failed requests with no generation ID were counted as "pending billing" forever.** This is the bug that killed the first Exercism attempt.
  - They are now counted as `unbilled_failed_request_count`.
  - Calibration no longer invalidates attempts over them.
  - There is a regression test.
  - **Unverified assumption:** OpenRouter does not bill refused requests (521/429) that have no generation.
- **Billing doesn't need a wait at all.** Every OpenRouter response already carries the exact cost (`usage.cost`), which matches the delayed billing lookup on 306/306 agent calls in comparison-01 (difference under $1e-9).
  - **Implemented after these runs** (commit 60513f4). Comparisons now use the inline cost and skip the billing wait (`--no-inline-cost` restores it). Calibration still waits for the lookup, because only the lookup confirms the provider and model. It now does one lookup pass at the end instead of waiting after every attempt (commit 504f7e8).
  - Not yet seen live: whether compaction responses carry the same field, and whether responses name the provider. Where either is missing, the code falls back to the lookup.
- **Other speedups since these runs (504f7e8):** Pi retries up to 6 times instead of 3, so short bursts of 429s don't end a run. `compare.py --concurrency N` runs attempts in parallel. None of these produced the results above.

## Caveats

- **n=5 per policy per task** (4 valid pairs on Exercism). p=0.062 is the best a 5-run sign test can give. Treat these results as descriptive.
- **Quality is at its ceiling:** every run that didn't crash solved the task. "Same performance" means both solved easy tasks. Partial scoring is still not built.
- **The Exercism task may be contaminated** (it is public). Our 16k context window and compaction trigger at about 6.4k tokens make compaction far more frequent than in production.
- **Trajectories vary a lot between runs** (15–35 requests on Exercism). Some of every paired difference is trajectory noise, not policy.

## Suggested next steps

1. A **context-relative late control**: switch at about 90% of the compaction trigger. This is the real test of the timing claim. Cost about $0.10 for both tasks.
2. Let compaction-aware also **decide at request 0** from its forecast, and at every compaction. Without that it can never match "start on B" when B is simply cheaper.
3. Run a **near-break-even pair** (small price gap), where waiting for compaction should actually beat switching immediately. That is the scenario that argues for this policy.
4. Do the next live run with the new speedups (inline costs, end-of-run calibration billing, `--concurrency 2-3`), and confirm that compaction responses carry `usage.cost`.

Data: `results/comparison-01`, `results/comparison-02`, `results/calibration-10`, `results/calibration-12`, logs `results/overnight-2026-12-01.log` and `results/exercism-rerun-2026-12-01.log`. Regenerate the tables with `python3 -m routing_experiment.compare_summary results/comparison-01 results/comparison-02`.
