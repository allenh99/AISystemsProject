# Compaction routing experiments

This package implements **request replay**, endpoint feasibility checks, a **streaming local gateway**, and a separate Pi compaction pilot for the [experiment plan](../compaction-aware-routing-experiment-plan.md). The replay runner itself does not drive Pi or create compaction: a `post_compaction` step is a supplied prompt snapshot with a phase label. Its tiny example is only a shape check. Live compaction-aware switching and coding-task grading remain future work.

`Candidate(label, model_id, provider_slug)` supports either two different models or the same model pinned to two provider endpoints. Keep the model identical when the causal question is provider switching; changing models also changes capability and task quality. The replay `Transport` and the HTTP gateway share `OpenRouterClient` billing/discovery facilities; the gateway does not replay snapshots.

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

## Provider feasibility check

Requires Python 3.10+ and no additional packages. Set `OPENROUTER_API_KEY` in
your environment. Discover endpoints without making generation requests:

```sh
python3 -m routing_experiment.feasibility \
  --model AUTHOR/MODEL --output-dir results/discovery-01
```

Choose two exact `tag` values from the saved endpoint snapshot. Base slugs
that also match variants are rejected. Inspect context/output limits,
supported parameters, quantization, pricing (including cache prices when
reported), and caching requirements before choosing the pair. These are
provider declarations; the probes establish observed behavior.

```sh
python3 -m routing_experiment.feasibility \
  --model AUTHOR/MODEL --provider-a EXACT_A --provider-b EXACT_B \
  --min-context 32768 --prefix-chars 40000 --max-tokens 256 \
  --repeats 3 --cache-requests 3 \
  --execute --output-dir results/feasibility-01
```

The command makes one tool-call request and, if valid, one tool-result
continuation per endpoint, followed by `repeats * cache-requests` requests.
The example plans at most **22 billable requests**. Output tokens are capped;
this is not a dollar spend cap. Without `--execute`, only discovery runs.
Use a fresh output directory each time; existing outputs are never overwritten.

The tool probe asks for `add(17, 25)`, supplies the local result, and checks
the continuation. The cache probe uses generated synthetic repository data,
a stable prefix within each sequence, a unique early marker per repeat,
and a varying final question. Calls are sequential. `--prefix-chars` measures
characters, **not tokens**; tune it for the chosen model's cache minimum and
context limit. Inspect actual prompt-token counts in the journal.

For an endpoint requiring explicit cache markers, pass `--cache-control`
with a JSON file containing its supported marker object (for example,
`{"type":"ephemeral"}`). The same configuration is used for both endpoints.
Do not enable markers unsupported by either endpoint. Automatic-caching
endpoints need no marker file.

Output files:

| File | Contents |
| --- | --- |
| `endpoint-snapshot.json` | Unmodified endpoint API response, including raw prices |
| `manifest.json` | Capture time, exact model/endpoints, compatibility checks, probe settings |
| `probe-results.jsonl` | Durable request start/finish and billing events; no prompts or answers |
| `summary.json` | Tool, provider, cache, billing checks and total observed charge |

Missing context/parameter/pricing information prevents `--execute` until
resolved. Zero or missing repeated cache reads are **unknown**, not a pass or
proof of no caching. `ready_for_cache_study` requires successful tools,
matching provider names and exact model IDs, positive repeated cache reads, and complete billing.
An executed check that does not meet those conditions exits with status 1.
Provider names confirm the provider, not a specific region/variant; requested
endpoint tags and the discovery snapshot remain part of the evidence.
Cache-write counts and cache prices may remain unknown and must not be filled
with zeros. Check quantization equivalence separately when selecting endpoints.

For completely offline discovery, provide `--endpoint-snapshot FILE` without
`--execute`. When executing from a snapshot, its source is recorded but its
freshness is your responsibility. Live discovery is preferred on the run date.

## Streaming gateway and Pi setup

The gateway serves `GET /health` and `POST /v1/chat/completions` on
`127.0.0.1`. Start one process per task run, with a unique run ID and journal.
Set `OPENROUTER_API_KEY` and a separate `ROUTING_GATEWAY_TOKEN` in the server
environment; Pi must receive the same gateway token.

```sh
python3 -m routing_experiment.gateway \
  --model AUTHOR/MODEL --provider EXACT_A \
  --run-id task1-fixed-a-01 --journal results/task1-fixed-a-01.jsonl
```

Use `--native-sticky` instead of `--provider` to omit manual provider routing.
`--port` defaults to 8787; `--timeout-seconds` defaults to 180 and controls
socket inactivity, not the total task wall-time limit. Starting the gateway
does not send model requests; requests from Pi through it are billable.

The gateway assigns `session_id=run_id` and replaces incoming provider routing
with `order`, `only`, and `allow_fallbacks=false` for fixed runs. It preserves
the request's messages, tool schemas, sampling options, and cache markers.
Only the configured model is accepted. Overlapping generations are rejected
with HTTP 409 because this gateway represents one sequential agent run.
Non-streaming JSON and streaming SSE bytes are relayed without rewriting
responses. The gateway never retries generation POSTs. Pi or another client
may still retry; each received attempt gets a separate journal entry.

For an isolated Pi configuration, copy `pi-models.example.json` into a new
config directory as `models.json` and point Pi at it:

```sh
mkdir -p results/pi-gateway-config
cp routing_experiment/pi-models.example.json results/pi-gateway-config/models.json
export PI_CODING_AGENT_DIR="$PWD/results/pi-gateway-config"
pi --list-models
pi --provider openrouter --model AUTHOR/MODEL
```

Run those commands from the repository root, then launch Pi in the synthetic
task repository using the same absolute `PI_CODING_AGENT_DIR`. Keep the
gateway running in another terminal. Change the example's URL if using a
different port. The override retains Pi's OpenRouter model catalog and sets
Chat Completions, the local token, and OpenRouter-specific reasoning/max-token
compatibility. Use a model listed by your installed Pi version. Model-level
API/base URL overrides take precedence; verify your selected model reaches
the gateway by checking its journal before a full experiment. Pi's own cost
display is an estimate; use generation billing records for the experiment.

This configuration follows Pi's [models configuration](https://docs.pi.dev/latest/models-configuration)
and [config-directory environment variable](https://docs.pi.dev/latest/environment-variables).
The gateway supports Chat Completions only, not Responses or Anthropic Messages.
No personal Pi configuration is modified by the implementation.

For a live smoke test, use Pi to read a small file, make a specified edit,
and run its test; then repeat with a fresh gateway/run ID pinned to B.
Confirm successful tool use, the requested model, actual provider identity,
and resolved charges in both logs. Live Pi/OpenRouter compatibility must be
checked on the installed versions; offline tests do not establish it.

## Gateway measurements and billing recovery

The append-only journal records `request_started`, `generation_identified`
(when first observed in a stream), `request_finished`, and asynchronous
`billing` events. Join them by `request_id`, not line adjacency. A billing
lookup can finish after the next request starts. Ordinary logs contain no
prompt, response, tool arguments, or credentials.

`request_finished` records HTTP/outcome status, input/output/cache counts,
and monotonic times measured from gateway request handling:

- `dispatch_s`: upstream dispatch, after the start event was persisted.
- `first_byte_s`: first response-body bytes, possibly a keepalive.
- `first_delta_s`: first nonempty generated text, reasoning, or tool delta.
- `first_text_s`, `first_reasoning_s`, `first_tool_s`: separate first-output timings.
- `last_delta_s`: last observed generated delta.
- `response_time_s`: forwarding completion, excluding billing lookup.

For an upstream-dispatch-to-first-output proxy, subtract `dispatch_s` from
`first_delta_s`. These are chunk-observed timings, not internal token timestamps.
Keepalive comments and role-only deltas do not count as generated output.
Non-streaming requests have no first-delta measurement. Stream errors,
malformed events, missing `[DONE]`, and client disconnections are recorded.
On a detected disconnect the upstream connection is closed; while the
upstream is silent, disconnect detection can wait until data or a socket timeout.
Charges may still apply.

Generation IDs are persisted before asynchronous metadata lookup. Failed
lookups remain pending rather than becoming zero-dollar requests. Retry
only the read-only metadata lookup later:

```sh
python3 -m routing_experiment.reconcile \
  --journals results/task1-fixed-a-01.jsonl \
  --output results/task1-fixed-a-01-billing.jsonl
```

Include previous billing journals in `--journals` on later passes so resolved
charges are skipped. Requests interrupted before a generation ID was observed
remain unresolved and require a usage-ledger audit. Sum one resolved charge
per request, never all event rows. Ctrl-C drains active request handlers and
billing work; hard termination can leave pending records for reconciliation.

The gateway currently has no Pi compaction-event listener, automatic switching,
summary classification, checkpoint forking, task grading, or task wall-time
limit. A compaction request routed through it is forwarded and billed like any
other request, but is not yet labeled as compaction.

## Offline verification

```sh
python3 -m unittest discover -s routing_experiment -t . -v
```

Tests use local fake HTTP servers and require permission to bind localhost;
they make no external API requests. They cover endpoint selection, tool
round trips, cache isolation, billing recovery, fragmented SSE/tool streams,
incremental delivery, asynchronous billing, native sticky routing, upstream
errors, truncated streams, disconnects, and preservation of metadata-only logs.
