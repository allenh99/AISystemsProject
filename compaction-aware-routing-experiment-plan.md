# Experiment plan: cost of switching providers after Pi compaction

**Status:** proposed protocol, not an implemented or measured result.
**Scope:** the separate Compaction-Aware Provider Switching project proposal. This file does not change the InferenceBench serving engine or its submission.

## Question and hypotheses

The proposal asks whether coordinating a coding agent's compaction with provider routing can reduce task cost without making tasks slower or less successful. The primary outcome here is **actual dollars billed per completed task**. Wall time and correctness are constraints and secondary outcomes, rather than co-equal optimization targets.

Two distinct things can “survive” compaction:

1. **Provider prompt-cache reuse:** the first request after compaction can still match a prefix cached at the current provider. Stable system instructions and tool schemas may remain even when older conversation messages are summarized. Compaction is therefore a *possible* reduction in switching penalty, not a cache reset.
2. **Agent memory:** the summary plus retained recent messages may or may not preserve facts the agent needs. This is a correctness question, not a cache-hit question. Test it separately so a fact-recall probe does not change the cost of a coding-task run.

Pre-register these hypotheses before running the main comparison:

- **H1:** On the same provider, first-post-compaction cached input tokens are usually greater than zero, but lower than immediately before compaction in absolute terms. Measure the distribution; do not assume this direction for every task.
- **H2:** The extra cost of switching from warm provider A to cold provider B is smaller immediately after compaction than before it, conditional on the post-compaction prompt being shorter. It is not necessarily zero.
- **H3:** A cost-first switch rule lowers mean billed dollars per successful task relative to native sticky routing and the cheaper fixed-provider baseline, subject to comparable task success. If a fixed provider wins, report that plainly; a routing policy need not win.

## Stack and one-time feasibility check

I interpret “PyDev” as **Pi at pi.dev**, the agent named in the proposal. Pi supports OpenRouter as a provider, emits JSON compaction events, and exposes compaction hooks through extensions. OpenRouter supports per-request provider selection and reports generation-level provider, cost, and cache usage. [Pi providers](https://pi.dev/docs/latest/providers), [Pi JSON events](https://pi.dev/docs/latest/json), [Pi compaction reference](https://pi.dev/docs/latest/compaction), [OpenRouter provider routing](https://openrouter.ai/docs/guides/routing/provider-selection), [OpenRouter generation metadata](https://openrouter.ai/docs/api/api-reference/generations/get-generation).

Before building the experiment, choose one exact model ID with **two OpenRouter endpoints** that both support tool calls, the needed context window, compatible model settings, and observable cache usage. Query the model's [endpoint list](https://openrouter.ai/docs/api/api-reference/endpoints/list-endpoints) on the run date and save the provider slugs, prices, cache-read/write prices, context limits, and timestamp in a run manifest. Do not hard-code today's prices in analysis. Verify with a small, repeated-prefix request to each endpoint that `cached_tokens` is populated and that the requested provider is the one actually used. If no suitable pair exists, stop the same-model comparison and document the limitation before trying a different model pair.

Use Pi's built-in OpenRouter connection for a smoke test. For controlled experiments, put a small **local OpenAI-compatible gateway** between Pi and OpenRouter, as the proposal suggests. It should forward requests unchanged except for `session_id` and the chosen `provider` routing fields; stream responses back; timestamp request, first token, and final token; and log metadata. First verify that Pi can make a tool call and complete a compaction through this path. A Pi extension or JSON event listener should mark `compaction_start` and successful `compaction_end`, including `tokensBefore`, `estimatedTokensAfter`, and the compaction call's usage. The gateway must also recognize and bill the summarization request. Implement with existing runtime facilities first; any new dependency is a separate implementation choice to review.

For controlled provider arms, pin one endpoint with `provider.order: [slug]` and `provider.allow_fallbacks: false`, then confirm the returned `provider_name`. OpenRouter says manual `provider.order` takes precedence over its automatic sticky routing; do not label a manually pinned run “OpenRouter sticky.” A separate native-sticky baseline can omit `provider.order` and use one stable `session_id` per task run. Record actual provider changes and exclusions. [OpenRouter caching and sticky routing](https://openrouter.ai/docs/guides/best-practices/prompt-caching), [OpenRouter provider routing](https://openrouter.ai/docs/guides/routing/provider-selection).

## Phase 1: small cache and compaction characterization

Use a synthetic repository and a deterministic sequence of Pi prompts/tool outputs that creates a stable prefix and forces one compaction at a known boundary. Keep model, prompts, tool definitions, cache settings, and inter-request timing fixed. A manual `/compact` is acceptable for this phase; record that it is manual and keep the same compaction settings across arms. Run 3–5 independent repeats, alternating provider order and keeping each repeat within the provider's cache lifetime. Use fresh run/session IDs **and a fixed-length, run-unique marker in the early prompt** so prior repeats cannot warm the same prefix; paired continuations share their marker.

At the same pre-compaction checkpoint, compare these continuations:

| Arm | Route | Purpose |
| --- | --- | --- |
| Warm A, no compaction | Continue on A | Measure normal warm-cache reuse before the boundary. |
| Warm A, compact, stay A | Compact on A, then continue on A | Measure what cache reuse survives compaction. |
| Warm A, compact, switch B | Use the *same compacted session state*, then send the next request to B | Measure the cold-switch cost after compaction. |
| Warm A, switch B before compaction | Switch before the boundary, then compact | Estimate the larger pre-compaction switching penalty. |

Ideally fork a saved Pi session at the checkpoint so the two post-compaction continuations use the same summary and retained messages. Generate the summary **once** per paired checkpoint, copy that state, and route only the subsequent request differently. If the harness cannot fork at that point, use matched scripted runs and label the comparison less controlled. Keep cache-warming traffic sequential per provider; concurrent arms can interfere with cache measurements.

For every request, record input/output tokens, cached-read tokens, cache-write tokens when available, actual `total_cost`, provider, model, first-token time, final-token time, and whether a retry or fallback occurred. Keep the compaction generation as its own billed row. OpenRouter documents `usage.prompt_tokens_details.cached_tokens` and `cache_write_tokens`; its generation record includes provider and `total_cost`. Treat missing cache fields as **unknown**, not zero. [OpenRouter cache usage](https://openrouter.ai/docs/guides/best-practices/prompt-caching), [generation metadata](https://openrouter.ai/docs/api/api-reference/generations/get-generation).

Report both `cached_tokens / prompt_tokens` for the **first** post-compaction request and the absolute cached-token count before versus after compaction. Also compare the serialized pre/post request's longest common prefix in tokens if the model tokenizer is available; otherwise report a clearly labeled text/byte proxy. This is an upper-bound *prompt similarity* estimate, not proof that the upstream provider cached exactly those tokens. Compare observed cache reads to that bound. A smaller post-compaction cache-read count can reflect the shorter prompt, changed prefix, cache expiry, or provider behavior; inspect these separately.

### Separate agent-memory probe

Place 8–12 task-relevant, checkable facts early in the synthetic task (for example, a target filename, a required constant, and a specified test command). In separate copies of the session, ask for those facts before and after compaction with tools disabled and score exact or pre-specified acceptable answers. Report fact recall by whether the fact was summarized, retained as a recent message, or absent from the rebuilt context. **Do not include these probes in task-cost runs.** Pi's compaction replaces older context with a summary and keeps recent messages; the original session record can remain available outside the model context. [Pi compaction reference](https://pi.dev/docs/latest/compaction), [Pi session format](https://pi.dev/docs/latest/session-format).

## Phase 2: cost-first coding-task comparison

Select 4–6 small, reproducible repository tasks that each require several tool/model turns and at least one compaction under a fixed Pi configuration. Use isolated repository snapshots, identical task instructions, the same exact model, fixed sampling settings, fixed tool permissions, and a fixed maximum wall time. Define a task-specific success check (tests plus a simple outcome rubric) before any run. Compaction must happen naturally in this phase; if a task does not compact, keep it as a non-compaction control or replace it under the pre-set selection rule. Run each task/policy combination 3–5 times, randomize policy order, and interleave baselines within the same time window to limit price and latency drift.

| Policy | Decision rule |
| --- | --- |
| Fixed A | Use A for the entire task. |
| Fixed B | Use B for the entire task; this is the crucial cheapest-fixed comparator if B's effective price is lower. |
| Native sticky | Let OpenRouter choose the initial provider, keep one `session_id`, and use no manual provider order. Log any provider drift. |
| Request-level price | Choose the endpoint with the lowest estimated cost for each request, ignoring cache-switching penalty. |
| Compaction-aware cost-first | Stay on A during ordinary turns; reconsider once at successful compaction, using the rule below. |

Keep native sticky distinct from fixed A/B because the provider chosen initially may vary. A latency-sorted arm is optional after the cost comparison; the proposal mentions latency, but it is not needed to test the cost hypothesis.

The proposed switch rule estimates remaining spend on each provider from pilot measurements, current endpoint prices, the shortened post-compaction prompt, expected cache reads/writes, expected output tokens, and the expected number of remaining turns. For each candidate provider `p`, estimate:

`remaining_cost(p) = uncached_input*p_input + cached_read*p_read + cache_write*p_write + output*p_output`, summed over the projected remaining calls.

At a compaction boundary, switch to B only when `estimated_remaining_cost(A) - estimated_remaining_cost(B) > margin`, where `margin` is set from pilot estimate error **before** main runs. Include B's first cold request and any cache-write premium. Use one fixed horizon estimator, such as the pilot median number of remaining calls for that task class; do not use future information from the live run. Avoid latency in the decision score unless a predeclared maximum acceptable wall time is breached. Log estimated stay/switch costs, margin, chosen action, and eventual realized costs so prediction errors are visible.

## Outcomes and analysis

**Primary:** billed dollars per task attempt, including all agent calls, compaction, retries, failed attempts, and any gateway call that reaches a provider. Also report total dollars divided by the number of successful tasks as a descriptive “cost per success”; with few repeats, do not claim a precise success-adjusted effect.

**Guardrail:** task success rate and test results. A cheaper run that fails is not a win. With only 3–5 repeats, success-rate differences are descriptive; a strong non-inferiority claim would need more trials.

**Secondary:** task wall time, TTFT distribution, first-post-compaction cache-read fraction, cache writes, cumulative cached-read tokens, number/timing of switches, and first-request switch penalty. Plot each run's **cost versus wall time**, with success and policy marked; provide per-task paired differences before an aggregate. Report median and spread/uncertainty, plus the raw run table. Recalculate the billing sum from generation records and reconcile it with the OpenRouter usage ledger. Do not infer actual savings solely from posted token prices.

For the central claim, compare the compaction-aware policy with **both** native sticky routing and the cheaper of fixed A/B. If it only beats a deliberately expensive A baseline, the conclusion is limited. If the first post-compaction same-provider request still has substantial cached reads, explain how much of the theoretical switching penalty remained and whether the cost rule accounted for it. Report negative and inconclusive results.

## Data contract and implementation order

Store a metadata-only JSONL row per generation with: `run_id`, `task_id`, `policy`, `event_index`, `model`, requested/actual provider, compaction phase/reason, timestamp, status/retry, prompt/completion/cache-read/cache-write tokens, billed cost, TTFT, total response time, and OpenRouter generation ID. Store a run manifest with Pi version, gateway commit, endpoint/pricing snapshot, compaction settings, model settings, repository snapshot, and task/checker versions. Keep API keys and source/prompt text out of ordinary logs; use a synthetic repository for detailed prefix inspection.

1. **Feasibility:** verify two endpoint slugs, matching model/tool behavior, cache fields, actual provider attribution, and billed cost with a few requests. Record the exact API shapes observed rather than assuming all endpoints populate every field.
2. **Instrumentation:** implement the Pi compaction event listener and the minimal forwarding gateway; reconcile one manually inspected run end to end.
3. **Cache pilot:** execute Phase 1, calculate post-compaction surviving cache reuse, and validate that the switch cost really changes at the boundary.
4. **Freeze decisions:** choose tasks, provider pair, pricing snapshot procedure, routing margin, success checks, and a total spend cap before main runs.
5. **Main comparison:** execute randomized, interleaved Phase 2 runs; audit missing/fallback generations; produce the cost-versus-time figure and per-task table.

**Go/no-go:** If compaction does not materially change the cost of switching, report that result and use the simpler fixed/sticky policy. If cache metadata are absent or endpoint attribution is unreliable, do not present a causal cache-retention claim; report only observable total cost and timing.
