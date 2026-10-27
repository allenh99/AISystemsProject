# Compaction routing experiment skeleton

This package implements **request replay** and cost analysis for the [experiment plan](../compaction-aware-routing-experiment-plan.md). It does not yet drive Pi, create a real compaction, stream for TTFT, or grade coding-task success. A `post_compaction` step is a supplied prompt snapshot with a phase label; the example is only a shape check and is too short to demonstrate a prompt-cache hit.

`Candidate(model_id, provider_slug)` supports either two different models or the same model pinned to two provider endpoints. Keep the model identical when the causal question is provider switching; changing models also changes capability and task quality. The `Transport` protocol is the seam for a future Pi gateway.

## Use

From the repository root, validate inputs without sending requests:

```sh
python3 -m routing_experiment \
  --scenarios routing_experiment/example_scenarios.json \
  --model-a AUTHOR/MODEL_A --model-b AUTHOR/MODEL_B \
  --repeats 3 --output /tmp/routing-results.json
```

To execute, set `OPENROUTER_API_KEY` in your environment and add `--execute`. Set `--provider-a` and `--provider-b` to pin endpoints for a same-model provider comparison. Omit a provider option to let OpenRouter route that candidate. The CLI uses only Python's standard library and makes sequential, non-streaming requests. It never retries a POST automatically. OpenRouter generation metadata supplies actual billed cost and provider identity; if metadata is missing, the report leaves cost unknown. Each completed request is written to a sibling `.jsonl` journal before the next request, so partial results survive an interrupted run. The CLI refuses to overwrite an existing report or journal.

## Code entry points

- `ExperimentRunner.run_baseline(candidate, scenarios, repeats)`: execute one candidate.
- `calculate_baseline(runs)`: compute mean billed cost, response time, and cache reuse independently of execution.
- `calculate_cache_boundary(run)`: compare provider-reported cache reads on the adjacent pre/post compaction requests. Its volume ratio does not prove the same cache entry survived.
- `ExperimentRunner.compare_two_models(a, b, scenarios, repeats)`: run an interleaved A/B comparison and report B minus A.
- `choose_after_compaction(...)`: pure cost-first switch decision from candidate-specific token forecasts and price snapshots.
- `OpenRouterTransport`: injectable live transport using Chat Completions and generation metadata.

Every repeat adds a unique marker at the start of the first message, stable across its requests and shared by paired A/B runs. This reduces cache contamination between repeats. The exported JSON omits prompt and response text. `task_success` remains null until a task-specific scorer is provided. The cost total includes every replay step, including any step labeled `compaction` that you explicitly supply.

## Next integration step

Build a Pi adapter that captures actual pre/post compaction requests and the summary-generation call. Feed those request snapshots through this runner for controlled replay, then connect an agent harness and task checker to measure live task success. Use longer stable prefixes than the tiny example and verify both endpoints expose cache-read and billed-cost metadata before drawing a conclusion.

## Small CompactBench pilot through Pi

`compactbench_pi.py` adds a **separate**, executable pilot using two bundled
public CompactBench starter cases. It serializes each historical transcript as
quoted data in a Pi prompt, sends one more turn, triggers Pi's manual `compact`
RPC command, then asks one exact-substring recall question. It records Pi's
pre/post cache-read usage, compaction token estimates, recall result, and Pi's
estimated total model cost. This is an **adaptation** of CompactBench, not its
official scoring harness or a coding-task success test. The very short starter
cases may be below a provider's prompt-cache minimum, so a zero cache read is
not evidence that compaction flushed a cache. The companion
[`compactbench_cases/README.md`](compactbench_cases/README.md) records case
provenance and how to generate alternatives.

Inspect the plan without Pi or API keys:

```sh
python3 -m routing_experiment.compactbench_pi
```

To run later, install/configure Pi, set `OPENROUTER_API_KEY`, and use an exact
model ID listed by `pi --list-models`:

```sh
python3 -m routing_experiment.compactbench_pi \
  --execute --provider openrouter --model YOUR_MODEL_ID \
  --output /tmp/compactbench-pi-pilot.json
```

The pilot starts Pi with tools and discovered resources disabled, and uses a
temporary project setting of `keepRecentTokens=0` to make the manual boundary
observable. The number of post-compaction tokens remains an observation, not
an exact setting. A run makes three agent requests and one summarization
request per case. It does not save keys or overwrite an existing report. A
`.jsonl` companion file saves each completed case before the next starts.

**Before the provider-switching cost study:** reconcile Pi's cost estimate with
actual OpenRouter generation charges; add a controlled A/B provider route at
the same compacted state; and use longer sessions that actually qualify for
prompt caching. The original replay runner still handles configurable model
comparisons, while this pilot validates real Pi compaction and recall.

API references: [OpenRouter chat completion](https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request), [generation metadata](https://openrouter.ai/docs/api/api-reference/generations/get-generation), [provider routing](https://openrouter.ai/docs/guides/routing/provider-selection), [prompt caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching).
