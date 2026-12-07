# SWE-bench paired comparison: compaction-aware router vs fixed providers

December 2–3, 2026. Total spend $4.16 (two batches, $1.45 + $2.60, plus a $0.11 single router run).

## Question

Does the compaction-aware router (switching or routing only at Pi compactions)
reach a better cost/speed trade than any static use of two providers serving
the same model?

## Setup

| Item | Value |
|---|---|
| Model | `deepseek/deepseek-v4.1-flash-1017` via OpenRouter, fp8 endpoints only |
| Agent | Pi 1.6.0, thinking off, tools `bash`, `read`, `edit`, `write` sandboxed in the SWE-bench Docker image (amd64, emulated on arm64) |
| Context | 32,768-token window, 4,500 reserve → compaction at 28,268 tokens; `keepRecentTokens` 0 |
| Output limit | `maxTokens` 8,192 (Pi also uses it for compaction summaries) |
| Limits per run | $0.40 dollar cap, 1,000 requests, 3,600 s |
| Grading | Official SWE-bench harness on the final working-tree diff; a fix left in `git stash` is saved and graded separately as a diagnostic only (never happened in these batches) |
| Instances | 15 SWE-bench Verified tasks: pytest-5787, 5840; django-13128, 13212, 13344, 13346, 13401, 13449, 13513, 13837; sympy-13852, 13877, 13974, 14248, 14531 |
| Arms | **A** fixed `morph/fp8`; **B** fixed `deepinfra/fp8/flex`; **router** `router_configs/morph-deepinfra-32k.json` |
| Pairing | The three arms of an instance run concurrently (same provider conditions); arm order rotates per instance; 6 runs at a time |
| Batches | `paired-01`: 15 instances × 3 arms. `paired-02`: 2 repeats under a $3 cap, of which 20 instance-repeats completed before the cap reservation stopped new runs |
| Summary cap (paired-02 only) | The gateway appends `Additional focus: Keep the entire summary under 1500 words…` to compaction requests, the same form Pi uses for its own `customInstructions` (auto-compaction never sets them). Applied to all arms |

Router config (exported from the simulator, `results/simulate-02`): starts on
Morph; at each compaction it routes the summary call by forecast cost + λ·time
(λ = 1e-5 $/s, live latency residuals with τ = 600 s), and on the first
post-compaction request picks the next segment's provider the same way. It never
switches mid-segment.

Prices ($/M tokens, input / cached / output): Morph 0.059 / 0.005 / 0.52,
DeepInfra flex 0.0784 / 0.00235 / 0.235.

Commands (from the repo root):

```bash
python -m routing_experiment.swebench_batch --repeats 2 --summary-max-words 1500 \
  --instances <15 ids> --arms morph=fixed:morph/fp8 deepinfra=fixed:deepinfra/fp8/flex \
  router=router:routing_experiment/router_configs/morph-deepinfra-32k.json \
  --output-dir ../swebench-runs/paired-02 --total-cap-usd 3.00 --per-run-cap-usd 0.40 \
  --concurrency 6 --env-file ../.env --swebench-python ../.venv-swebench/bin/python
python -m routing_experiment.paired_analysis ../swebench-runs/paired-01 ../swebench-runs/paired-02
```

Per-run tables: `results/swebench-paired-01/results.csv`,
`results/swebench-paired-02/results.csv`; analysis output:
`results/swebench-paired-02/report.json`. Raw journals and sessions stay in
`../swebench-runs/`.

## Results

### Whole runs (35 instance pairs)

| Arm | Resolved | Cost | Model time | Requests | Compactions | Compaction share of cost |
|---|---|---|---|---|---|---|
| Fixed Morph | 23/35 | $1.66 | 210 min | 3,028 | 145 | 22% |
| Fixed DeepInfra | 20/35 | $0.88 | 567 min | 2,906 | 130 | 26% |
| Router | 20/35 | $1.52 | 287 min | 2,867 | 139 | 15% |

Per request relative to Morph: DeepInfra 0.55× cost, 2.8× time; router 0.97×
cost, 1.45× time. These whole-run numbers are not a reliable estimate of the
routing effect: total cost and time vary by about ±30% between runs of the same
instance because the agent's trajectory varies, even under identical routing.
The router looked 32% cheaper than Morph in `paired-01` and 3% more expensive in
`paired-02`, although in `paired-02` every router agent request went to Morph,
exactly as in the Morph arm.

### Within-run counterfactual (the precise estimate)

The router's agent requests are treated like the Morph arm's (all but 4 of
2,867 stayed on Morph; one agent switch in 35 runs). Its causal effect is
therefore where its compaction calls went. Each compaction call it sent to
DeepInfra was compared with the same call on Morph (Morph prices; compaction
calls are cold on both; Morph's measured compaction speed of 0.69 s to first
token and 211 tok/s). Failed DeepInfra attempts count as added time.

| Effect of the router's compaction routing vs the same runs on all-Morph | 95% CI (bootstrap over runs) |
|---|---|
| Cost **−7.2%** ($0.119 over 35 runs) | −8.9% to −5.3% |
| Model time **+27.7%** (+62 min) | +20.6% to +36.9% |

131 compaction calls went to DeepInfra (plus 26 failed attempts, 17%), 8 stayed on Morph.

### Against the static line

The straight line between all-Morph and all-DeepInfra trades about 25% of cost
per 100% of added time. The router traded 26% per 100%: the same as a static
mix of the two providers. **No gain over the static frontier was detected.** The
simulator had predicted +2.9% cost / +15% time gain for this pair.

### Correctness

No effect of routing: all arms serve the same fp8 model, and the router's agent
requests were treated like Morph's. The differences in resolved counts are
trajectory variance.

### Summary length

Compaction summaries grow each round. Without a cap (`paired-01`), 10 of 45
runs stopped because an output (9 of them a summary) hit 8,192 tokens. With the
1,500-word instruction (`paired-02`), truncated runs fell to 4 of 60 and the
90th-percentile summary from 7,600 to 6,200 tokens, but the median stayed at
about 3,460 tokens: the model mostly ignores the target.

## Why the router cannot beat the line here

- It can only change compaction calls, which are 15–26% of cost at a 32k window on SWE-bench.
- With Morph and DeepInfra, compaction calls and agent requests have about the
  same cost-per-time trade between the providers, so moving only the compaction
  calls lands on the same line as mixing whole runs.
- DeepInfra is slow on long outputs (49 s per summary vs 18 s on Morph) and failed 17% of compaction attempts.

## Lessons for the next experiment

- Whole-run paired comparisons need far more than 35 pairs to resolve effects
  under about 10%. Measure the routing effect call by call instead. Better still,
  send each compaction request to both providers and compare directly.
- The router beats the line only where compaction calls trade cost for time
  differently from agent requests. That depends on the provider pair (for example,
  how the cheap provider's prices and latency split between cached input,
  uncached input, output, time to first token and decode speed) and on the
  workload (compaction share).

## Follow-up: can a different provider pair break the line? (offline, Dec 3)

`routing_experiment/pair_frontier.py` scores every pair of fp8 endpoints
(uptime ≥ 99%, tool support) from the Dec 3 endpoint snapshot
(`results/endpoint-survey-2026-12-03/`), using the token totals actually
recorded in these SWE-bench runs. The model is additive:

- cost = token totals × each endpoint's prices;
- time = requests × time to first token + output tokens ÷ throughput, from OpenRouter's 30-minute medians.

For each pair it puts agent requests on one endpoint and compaction calls on
the other. **Advantage** is the share of the fast endpoint's time saving the mix
captures minus the share of its extra cost the mix pays. It is 0 on the static
line and 1 for all of the speed at none of the cost. Equivalently, it is
compaction's share of the time difference minus its share of the cost
difference. Only pairs where one side is at least 1.25× faster and the other at
least 1.25× cheaper are ranked. Output: `results/pair-frontier-2026-12-03/`.

**Validation.** With our measured latencies, the model predicts Morph →
DeepInfra flex at −7.7% cost / +42% time against all-Morph (live: −7.2% /
+28%), and an advantage of 2.4% (live: about 0).

**Workload matters more than the pair.**

| Workload | Compaction share of cost | Best advantage, any fp8 pair | Morph → DeepInfra flex |
|---|---|---|---|
| SWE-bench, 32k window (these runs) | 22–24% | 8.8% (tenstorrent → mistral; +2% time gain) | 3.8% |
| Exercism, 6k window (earlier runs) | 55–60% | 25.2% (Morph → DeepInfra flex: +7% cost, +7% time gain) | 25.2% (22% with measured latency: +7% cost, +19% time gain) |

On SWE-bench at 32k, no pair gives more than single-digit gains. With
compaction calls about a fifth of the cost, they can't carry a large share of
either difference. On a compaction-heavy workload, the pair we already tested
reaches an advantage of 20–25%.

Caveats: OpenRouter's latency medians differ from our measurements by up to
2.6× and changed 10× for DeepInfra flex within two days, so rankings among
endpoints we haven't measured are only a rough guide. The model has no prefill
term for large uncached compaction prompts. The model assumes every endpoint
gets the cache hit rate we recorded on Morph and DeepInfra.

## 16k-window test (Dec 3): aborted, no data

`router_configs/morph-deepinfra-16k.json` is the 32k config with
`threshold_tokens` = 11,884 (16,384 − 4,500); nothing else changed. The batch
(15 instances × router and fixed Morph, $2 cap) started, but the OpenRouter
account had used its $10 of credit. Every run stopped within about a minute on
a 402 `in_flight_budget_exhausted` error, having spent $0.045 in total. The runs
are set aside in `../swebench-runs/window16k-01-aborted-no-credit/`. None of the
106 earlier sessions hit this error.

Harness fixes from this:
- A run where Pi stops on an API error is now labelled `agent_error` instead of
  `error: null`.
- `swebench_batch.py` stops starting new runs after an `agent_error`.

Rerun the same command once the account has credit; the 16k window's
post-compaction context (median about 5,300 tokens) leaves about 4,000–6,000
tokens of work per segment.

## 16k-window rerun (Dec 3, after top-up): `window16k-02`

Same 15 instances, router (`morph-deepinfra-16k.json`) and fixed Morph, $1.21
spent. Per-run table: `results/swebench-window16k-02/results.csv`.

| Arm | Resolved | Cost | Model time | Requests | Compactions | Compaction share of cost | Truncated runs |
|---|---|---|---|---|---|---|---|
| Fixed Morph | 6/15 | $0.74 | 99 min | 979 | 173 | 49% | 6 |
| Router | 6/15 | $0.47 | 87 min | 914 | 144 | 36% | 6 |

Halving the window doubled compaction's share of Morph's cost (22% → 49%).
Correctness was the same in both arms: 6/15, with 13 of 15 instances agreeing.
Both windows resolve fewer tasks at 16k than at 32k (6/15 vs about 9/15).

**Call by call**, the router cost 20.3% less than all-Morph on the same runs
(95% CI 17.7–22.7%). It took 12.1% more model time (CI 10.2–14.5%) at today's
DeepInfra speed.

**DeepInfra was about twice as fast today** as on the 32k days: 1.0 s vs 2.7 s
to first token, 176 vs 84 tok/s decode, and no failed attempts against 17%.
To separate the window from the provider's day, both windows were recomputed
under one DeepInfra speed at a time. Costs are measured; Morph times are
measured where the call ran on Morph; DeepInfra times are modelled from the
stated speeds. Advantage is the share of Morph's speed the router keeps minus
the share of Morph's extra cost it pays (0 = on the static line):

| Window | DeepInfra speed | Router vs all-Morph | All-DeepInfra vs all-Morph | Advantage (95% CI) |
|---|---|---|---|---|
| 32k | slow (32k days) | −6.9% cost, +29% time | 0.67× cost, 2.56× time | +1.8% (+0.3, +3.5) |
| 32k | fast (today) | −6.9% cost, +4% time | 0.67× cost, 1.15× time | −7.6% (−38, +4) |
| 16k | slow | −20.3% cost, +82% time | 0.69× cost, 2.69× time | **+16.4% (+12, +20)** |
| 16k | fast | −20.3% cost, +12% time | 0.69× cost, 1.22× time | +10.1% (−10, +21) |

**Conclusion.** The compaction-heavy workload moves the router off the static
line: about +16 points at a fixed DeepInfra speed, against about +2 at 32k.
This matches the offline model's direction, though it is smaller than its
25%. When DeepInfra is fast, the two providers are close in speed, the line is
short, and the advantage is not distinguishable from zero.

Caveats:
- The window itself costs correctness here.
- The all-DeepInfra end of the line is modelled from speeds, not measured with a
  same-day fixed-DeepInfra arm.

### Same-day fixed-DeepInfra arm at 16k: `window16k-02-deepinfra`

The same 15 instances on fixed `deepinfra/fp8/flex`, run right after the
router batch; $0.40. Per-run table: `results/swebench-window16k-02-deepinfra/results.csv`.

- **Resolved:** 6/15, the same as both other arms.
- **Truncated runs:** 9/15 (Morph 6, router 6). At 16k none of the truncated
  runs reached the 8,192-token output limit; their longest outputs were
  3,000–7,400 tokens. The summary or agent turn runs out of room in the 16k
  context window itself. This is a cost of the tight window, not of routing.
- **Measured DeepInfra speed today:** agent requests 1.23 s to first token and
  158 tok/s; compaction calls 0.89 s and 185 tok/s. This is close to the "fast"
  assumption above.

**Router vs the static line with measured same-day speeds** (costs measured;
the router's own calls at their actual times; the other provider's time
modelled from the measured speeds; 95% CI by bootstrap over runs):

| | Value |
|---|---|
| Router vs all-Morph | −20.5% cost (−22.7, −17.7), +12.2% time (+10.2, +14.5) |
| All-DeepInfra vs all-Morph | 0.68× cost, 1.25× time |
| Share of Morph's speed advantage kept | 51% (36, 63) |
| Share of Morph's extra cost paid | 35% (28, 45) |
| **Advantage** | **+16.2% (−3.1, +28.1)** |

Whole-run check, per request relative to Morph: DeepInfra 0.55× cost and 1.15×
time; router 0.69× cost and 0.94× time. The router looks faster than Morph per
request, but that is run-to-run noise, as at 32k.

**Bottom line for the 16k test.** The router's advantage over the static line
is about +16 points both with DeepInfra's slow-day speed (CI +12 to +20) and
with today's measured speed. Today's interval just reaches zero (−3 to +28),
because the two providers were only 1.25× apart in speed. At 32k the same
measure is about +2. A workload where compaction is about half the cost is what
moves the router off the line.

## 16k repeat with all three arms concurrent (Dec 3): `window16k-03`

The same 15 instances with fixed Morph, fixed DeepInfra flex and the router
running concurrently per instance; $1.77, every run completed. Tables:
`results/swebench-window16k-03/results.csv`; advantage estimates:
`results/swebench-window16k-03/report.json`.

| Arm | Resolved | Cost | Model time | Requests | Compactions | Compaction share | Truncated runs |
|---|---|---|---|---|---|---|---|
| Fixed Morph | 5/15 | $0.75 | 101 min | 1,220 | 183 | 48% | 8 |
| Fixed DeepInfra | 7/15 | $0.49 | 134 min | 1,196 | 188 | 48% | 5 |
| Router | 2/15 | $0.56 | 90 min | 897 | 172 | 37% | 10 |

Same-day speeds: Morph agent requests 0.57 s to first token and 176 tok/s.
DeepInfra agent requests 1.21 s and 168 tok/s; DeepInfra compaction calls
0.94 s and 202 tok/s. DeepInfra also had 45 failed attempts in its fixed arm,
mostly retried successfully.

### Router advantage over the static line, all batches, one method

Costs are measured. The router's own calls are at their actual times. The
other provider's time is modelled from that batch's same-day speeds, measured
in the fixed arms. 95% CI by bootstrap over runs.

| Batch | Router vs all-Morph | All-DeepInfra vs all-Morph | Keeps of Morph's speed | Pays of Morph's extra cost | Advantage |
|---|---|---|---|---|---|
| 32k (35 runs) | −7.2% cost, +28.0% time | 0.66× cost, 2.54× time | 82% | 79% | +3.2% (−0.1, +5.6) |
| 16k-02 (15) | −20.5% cost, +13.0% time | 0.68× cost, 1.26× time | 50% | 35% | +15.1% (−3.5, +26.8) |
| 16k-03 (15) | −21.3% cost, +2.0% time | 0.66× cost, 1.19× time | 89% | 37% | +52.5% (+28.2, +67.7) |
| **16k pooled (30)** | **−20.9% cost, +7.1% time** | 0.67× cost, 1.22× time | 68% | 36% | **+31.7% (+16.1, +44.9)** |

Same-day DeepInfra was only about 1.2× slower than Morph at 16k, so the line
is short and per-batch estimates are noisy. Under one fixed DeepInfra speed
(the 32k days': 3.26 s / 81 tok/s for agent requests, 2.77 s / 88 tok/s for
compaction calls) the 16k advantage is +18.9% (16k-02), +17.2% (16k-03) and
**+18.0% pooled (CI +15.6 to +20.4)**, with the router about 76% slower than
all-Morph.

**Correctness at 16k, pooled:** Morph 11/30, DeepInfra 13/30, router 8/30.
Neither difference is significant (Fisher exact p = 0.58 against Morph,
p = 0.28 against DeepInfra). The router's agent requests are treated like
Morph's. Its compaction summaries come from DeepInfra, but the fixed-DeepInfra
arm, whose summaries also all come from DeepInfra, resolved the most.

## Headline

- **32k, standard SWE-bench:** compaction is about 22% of cost. Routing
  compactions saves 7% for +28% model time, which is on the static line
  (advantage +3%, CI −0.1 to +5.6).
- **16k:** compaction is about 48% of cost. The router saves 21% for +7% model
  time at same-day speeds. Its advantage over any static mix of the two
  providers is +32% (CI +16 to +45), or +18% (CI +16 to +20) at a fixed slower
  DeepInfra speed.
- **No detectable effect on correctness.** The smaller window lowers
  correctness for every arm.

Total spend across all of these experiments: about $7.60.
