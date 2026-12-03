# Compaction routing experiments

This package implements **request replay**, endpoint feasibility checks, a **streaming local gateway**, compaction-event integration, routing baselines, a Pi coding-task harness, a forecast-based compaction-aware policy, and a separate Pi compaction pilot for the [experiment plan](../compaction-aware-routing-experiment-plan.md). The replay runner itself does not drive Pi or create compaction: a `post_compaction` step is a supplied prompt snapshot with a phase label. Its tiny example is only a shape check. The original no-switch adaptive placeholder remains available.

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

## Replay integration context

The replay runner uses supplied prompt snapshots. The live coding-task harness below measures task success and automatic Pi compaction separately. Use longer stable prefixes than the tiny example and verify both endpoints expose cache-read and billed-cost metadata before drawing a conclusion.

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
Only the configured model is accepted. A new request waits up to one second
for the previous completed stream to finish journaling; genuinely overlapping
generations are rejected with HTTP 409 because this gateway represents one
sequential agent run.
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

With the Pi extension below, the gateway labels compaction calls and the first
request after successful compaction. It does not fork checkpoints, grade
coding tasks, or enforce a task wall-time limit. The separate coding-task
harness below handles task grading and full-task timing.

## Compaction integration and routing policies

Policy implementations live in `policy.py`; `GatewayServer.route_request()`
calls `policy.choose(RequestInfo, RoutingState)` and applies its decision.
`compaction.py` owns event ordering and boundary tracking. The existing
forecast/cost helper functions are used by the adaptive policy; the placeholder
remains available unchanged. No new Python dependencies are required.

| CLI selection | Implementation | Behavior |
| --- | --- | --- |
| `--provider EXACT_A` or `--policy fixed --provider EXACT_A` | `FixedPolicy` | Always pin A; use B for the other fixed baseline |
| `--native-sticky` or `--policy native-sticky` | `NativeStickyPolicy` | Omit manual routing; keep one stable OpenRouter session ID |
| `--policy native-sticky --allowed-providers A,B` | `NativeStickyPolicy(("A","B"))` | Let OpenRouter route and stick, but only between A and B (`provider.only`, no `order`) |
| `--policy request-price --pricing-manifest FILE` | `RequestPricePolicy` | Choose the lowest forecast cost on every request, including summary requests |
| `--policy recent-latency --allowed-providers A,B [--latency-window 5] [--latency-prior A=SECONDS]` | `RecentLatencyPolicy` | Choose the lowest median TTFT over each endpoint's recent completed requests |
| `--policy compaction-aware --initial-provider EXACT_A --adaptive-config FILE` | `CompactionAwarePolicy` | Compare frozen remaining-cost forecasts at the first agent request after compaction |
| `--policy compaction-aware-placeholder --initial-provider EXACT_A` | `CompactionAwarePlaceholder` | Stay on A, including after successful compaction |

The price baseline reads the selected endpoint list from the feasibility
`manifest.json`, whose model must match `--model`. It freezes flat input,
output, and per-request prices at startup; the journal records those prices
and the manifest SHA-256. Missing/invalid prices and ambiguous endpoint tag
prefixes are rejected. It uses the same forecast for all endpoints:

```text
input estimate = ceil(UTF-8 byte length of serialized messages/tools/response_format / 4)
output estimate = min(configured expected output, any supplied output cap)
request estimate = input estimate * input price + output estimate * output price + request fee
```

This byte-based input proxy is **not a tokenizer or measured usage**. The output
forecast defaults to 256; set `--expected-output-tokens` from a pilot before
main runs. Choose flat-price endpoints and text coding workloads; the baseline
does not model multimodal charges or context-dependent price tiers. It ignores
cached reads/writes and future switching penalties by design. Ties are broken
by endpoint tag. It may always pick the same provider. Final cost still comes
from generation billing, not this estimate.

**Sticky restricted to A and B.** Plain `native-sticky` lets OpenRouter pick
any endpoint for the model, which can include a third provider and makes the
comparison with a two-provider policy unfair. `--allowed-providers A,B` sends
`provider: {"only": [A, B]}` with the run's `session_id`. OpenRouter's docs say
sticky routing is disabled by `provider.order`; they do not say whether `only`
affects it, so the gateway deliberately omits `order`. **Whether sticky routing
stays active under `only` is unverified until a live run shows a stable
`actual_provider` with cache reads.** OpenRouter, not the gateway, picks the
first endpoint, so `requested_provider` is empty; use billing's actual provider.

**Recent-latency baseline.** TTFT is `first_delta_s - dispatch_s` from
completed requests only (errors, timeouts, and truncated streams add no
sample). Endpoints without a sample are tried first, in `--allowed-providers`
order, so a fresh run explores A, then B. `--latency-prior TAG=SECONDS` adds a
frozen starting sample (for example from a calibration pilot) and skips that
exploration. Ties go to the earlier tag. This is a naive baseline by design:
TTFT also depends on prompt length and cache warmth, which it does not
normalize, and it ignores price, so it may switch often. Observations come from
the same run only; a fresh gateway starts empty. The journal records each
decision's medians and sample counts.

Example price baseline:

```sh
python3 -m routing_experiment.gateway \
  --model AUTHOR/MODEL --policy request-price \
  --pricing-manifest results/feasibility-01/manifest.json \
  --expected-output-tokens 256 --require-compaction-events \
  --run-id task1-price-01 --journal results/task1-price-01.jsonl
```

The compaction-aware policy reads a separate JSON file frozen before the task
run. At the first post-compaction agent request, it measures the exact UTF-8
byte size of the request's messages, tools, and response format. It multiplies
that size by the pre-registered `tokens_per_byte` ratio and rounds up to
estimate the first prompt's tokens. The provider's actual input-token count
arrives only after routing, so the decision cannot use it. Pi's post-compaction
token estimate is logged for comparison but does not replace the request-size
estimate.

Each `turns` entry forecasts a future call relative to that first prompt.
`input_delta_tokens` is the pre-registered change in prompt size; output and
stay/switch cache fractions are also frozen before the run. The first entry
must have delta zero. Later deltas may be negative; if one would produce a
negative prompt estimate, the policy stays on A and logs `forecast_out_of_range`.
Cache-read and cache-write fractions for each route must
sum to at most one; the remainder is uncached input. A switch forecast should
reflect B's cold first call and any cache-write premium.

`cache_write` is the full per-token charge for the write bucket, not an
increment added to `uncached_input`. Convert an incremental write premium to
a full write rate before placing it in this config. The `request` price is
charged once per forecast turn.

The [primary config for `config_limit`](task_cases/config_limit/adaptive.primary.json)
is a runnable starting point. Its inputs are provisional until the coding-task
calibration is complete.

| Input | Source |
| --- | --- |
| Model, endpoint tags, input/output/cache-read prices | [Saved feasibility snapshot](../results/feasibility-05/manifest.json), captured 2026-11-29 UTC. The snapshot has no request fee or cache-write rate. The config assumes zero request fee and uses the uncached rate for writes as a placeholder because both forecast write fractions are zero. |
| One remaining call, 70 output tokens, 64.6% stay cache reads | The local `calibration-01` A attempt recorded one post-compaction call with 1,536 cached tokens out of 2,378. A later Pi runtime error invalidated the attempt for calibration. |
| Zero first-call switch cache reads and zero writes | Median across the three matched B switch calls and observed zero writes in both post-compaction arms. [Phase 1 summary](../results/phase1-01/summary.json) |
| 0.25 tokens per byte | Starter heuristic of four bytes per token. Calibrate it from paired request byte counts and provider prompt tokens. |
| $0.00008 minimum savings | The largest absolute deviation from the median Phase 1 post-compaction switch penalty was $0.000071911, rounded up to $0.00008. This is a provisional threshold based on observed spread. Use held-out forecast error once valid paired pilot data are available. |

Start the gateway from the repository root with this config.

```sh
python3 -m routing_experiment.gateway \
  --model deepseek/deepseek-v4.1-flash-1017 --policy compaction-aware \
  --initial-provider deepinfra/fp8/flex \
  --adaptive-config routing_experiment/task_cases/config_limit/adaptive.primary.json \
  --run-id task1-adaptive-01 --journal results/task1-adaptive-01.jsonl
```

**Caveat on the primary config.** Its single-turn forecast cannot produce a
switch at any prompt size: B's first call after a switch is cold, so one call
never repays it. Checked offline from 1k to 65k estimated tokens, it always
returns `savings_below_margin`. Under it, the policy behaves like fixed A.

**Calibrated config for `config_limit_split`.**
[`adaptive.calibrated.json`](task_cases/config_limit_split/adaptive.calibrated.json)
is derived from `calibration-04` (10 valid fixed-provider attempts) by
`derive_adaptive_config.py`, which reads only summaries:

```sh
python3 -m routing_experiment.derive_adaptive_config \
  --calibration results/calibration-04 \
  --feasibility-manifest results/feasibility-05/manifest.json \
  --from-provider deepinfra/fp8/flex --to-provider pearl-research/fp8 \
  --tokens-per-byte 0.269 --margin-usd 0.00008 \
  --output routing_experiment/task_cases/config_limit_split/adaptive.calibrated.json
```

- **Turns:** 9, the median number of agent calls from the first post-compaction
  request to the end. Prompt deltas and outputs are medians by position. Cached
  shares are means, so B's occasional mid-run cache misses count as expected
  cost. B's first call after a switch is forecast cold (0% cached).
- **tokens_per_byte = 0.269:** measured, not assumed. The gateway now logs each
  request's `prompt_bytes`, using the same measure as the policy. An offline
  run against `mock_llm_server` gave 6,276 bytes for this task's first request,
  which billing reports as 1,685–1,688 tokens in every live attempt. The
  Exercism tasks give 0.271. Post-compaction requests are mostly text and may
  differ; pair logged `prompt_bytes` with billed `prompt_tokens` to check.
- **Backtest against billing:** with each attempt's actual first-call size, the
  forecast of post-compaction agent cost has near-zero bias (mean error
  −$0.000007 on A, +$0.000016 on B). Individual runs are off by ±$0.00013–0.00017
  (about ±15%). The $0.00008 margin is below that run-level error.
- **Decision on this task:** at real post-compaction sizes (about 3.6–6k
  tokens), it stays on A. The forecast says switching costs about $0.00004–0.00005
  more, because B's cheaper uncached input is offset by its higher cache-read and
  output prices, its cache misses, and the cold first call. Billing agrees that
  the two are near break-even: B's warm post-compaction calls cost about 5% less,
  roughly what the cold call costs. Expect this policy to match fixed A on this
  task. A switch needs a longer post-compaction horizon or a larger price gap.

It rejects a model or initial-provider mismatch, missing or invalid forecasts,
and nonfinite or negative prices or margin. The gateway requires the Pi bridge
and pins summary calls to the current provider. It considers a switch only at
the first successful compaction boundary, then keeps the selected provider for
the rest of the run. The decision journal records the measured byte count,
token estimate, projected stay/switch token buckets and costs, margin, and
chosen route; the startup journal records the config SHA-256. Actual cost
still comes from billing. If prompt sizing fails, it stays on A and records
`prompt_size_unavailable`; missing required prices reject the config at startup.
No latency term is included in this version.

### Multi-boundary compaction-aware routing

`compaction-aware-multi` re-evaluates the route at every first agent request
after a successful compaction. It can switch in either direction, and an
optional `max_switches` cap limits route churn. Each decision forecasts only
the segment through the next compaction (or the end of the run), because the
next post-compaction boundary starts a fresh comparison. Requests between
boundaries, including compaction requests, remain on the current provider.

Its `compaction_aware_multi/v1` JSON config names two ordered `providers`, an
`initial_provider`, prices, `tokens_per_byte`, `margin_usd`, nullable
`max_switches`, and a nonempty `boundaries` array. Each boundary contains an
`attempts` count and `turns`; each turn records `kind`, relative input and
output tokens, plus `cached_fraction` and `cache_write_fraction` objects keyed
by both provider tags. Boundary entries beyond the calibrated list reuse its
last forecast.

Derive a config from fixed-provider calibration summaries with:

```sh
python3 -m routing_experiment.derive_multi_boundary_config \
  --calibration results/calibration-04 \
  --feasibility-manifest results/feasibility-05/manifest.json \
  --providers deepinfra/fp8/flex pearl-research/fp8 \
  --tokens-per-byte 0.269 --margin-usd 0.00008 \
  --min-attempts 2 --output multi-boundary.json
```

Run it with `--policy compaction-aware-multi --initial-provider PROVIDER_A
--multi-config multi-boundary.json`.

To run the adaptive placeholder, start the gateway in one terminal:

```sh
python3 -m routing_experiment.gateway \
  --model AUTHOR/MODEL --policy compaction-aware-placeholder \
  --initial-provider EXACT_A \
  --run-id task1-placeholder-01 --journal results/task1-placeholder-01.jsonl
```

Use the isolated Pi `models.json` configuration described above. In the Pi
terminal, set the same `ROUTING_GATEWAY_TOKEN`, set the matching run ID, and
load the extension (use an absolute extension path if Pi runs in another repo):

```sh
export ROUTING_RUN_ID=task1-placeholder-01
export ROUTING_GATEWAY_URL=http://127.0.0.1:8787
pi --provider openrouter --model AUTHOR/MODEL \
  -e "$PWD/routing_experiment/pi-compaction.ts"
```

The extension observes `session_before_compact`, `session_compact`, and
`session_compact_failed`. It does not generate or modify summaries, change
compaction thresholds, or trigger compaction. Use `/compact` for a smoke test;
normal Pi automatic compaction uses the same hooks. Do not disable extensions
for this integration; the existing CompactBench pilot's `--no-extensions`
mode is a separate diagnostic and does not load this bridge automatically.

`pi-compaction.ts` uses Pi's documented
[compaction and provider-header hooks](https://docs.pi.dev/latest/extensions).
It registers with authenticated `POST /events`, then awaits acknowledgement
of every start/success/failure notification. Notifications include unique run,
bridge, and compaction IDs, the reason (`manual`, `threshold`, or `overflow`),
available token estimates, and retry/cancellation flags. Summary text and
error message text are not transmitted. The post-compaction context count
comes from Pi's `getContextUsage()` and remains an estimate.

The `before_provider_headers` hook marks each call as `agent` or `compaction`.
The gateway checks those headers against its acknowledged state and does not
forward the experiment headers upstream. This detects missing terminal events
instead of silently treating a normal request as a summarization request.
The installed Pi version must support these hooks for both ordinary and
summary calls. Unsupported/missing hooks cause requests to be rejected, not
silently treated as valid experimental data.

Both compaction-aware policies require bridge registration before accepting
requests. For baseline runs, add `--require-compaction-events` to enforce the
same requirement. Legacy fixed/sticky commands still work without the bridge;
once a bridge registers, its phase headers are mandatory for that run.

Event behavior:

- Start: summary requests are tagged `kind=compaction` with their compaction ID.
- Success: the next accepted model request is tagged `first_post_compaction=true`.
- Failure/cancellation: return to ordinary requests without creating a boundary.
- Exact duplicate events: acknowledged without applying the transition again.
- Conflicting/out-of-order events or mismatched request phases: invalidate the
  run and reject further generations; start a fresh gateway/run ID.

The first-post marker refers to the first accepted request attempt, even if
that attempt later fails. Client retries remain separately billed attempts
and do not recreate the boundary. The gateway can process multiple compactions
in a run, with at least one post-compaction request between successful ones.
An event waits for an active handler to finish journaling before changing state.
Billing lookup is independent of these transitions.

The extension aborts the current Pi activity and marks future request headers
invalid when synchronization fails. Stop that experiment and restart with a
new run ID. Use one Pi session per gateway process; reload, fork, or session
replacement requires a new gateway. Events are acknowledged, not automatically
retried by the extension; an uncertain delivery is treated as a failed run.

Every generation gets a `routing_decision` event with policy, requested/previous
provider, selection-change flag, reason, forecast details, compaction ID, and
phase. Actual provider attribution still comes from billing. The first
selection from no endpoint is not counted as a switch.

The placeholder logs `policy=compaction_aware_placeholder` and
`implemented=false`; at the boundary its reason is
`adaptive_policy_not_implemented`. **Do not label placeholder runs as results
from the adaptive algorithm.** The implemented `CompactionAwarePolicy` has a
separate CLI selection and never falls back to the placeholder.

## Offline verification

```sh
python3 -m unittest discover -s routing_experiment -t . -v
node --experimental-strip-types --test routing_experiment/test_pi_compaction.mjs
```

Tests use local fake HTTP servers and require permission to bind localhost;
they make no external API requests. They cover endpoint selection, tool
round trips, cache isolation, billing recovery, fragmented SSE/tool streams,
incremental delivery, asynchronous billing, native sticky routing, upstream
errors, truncated streams, disconnects, compaction success/failure/duplicates,
boundary routing, and preservation of metadata-only logs. The extension tests
use fake Pi hooks and fake HTTP responses (Node 22.6+ with type stripping);
they do not require Pi, install packages, or make network requests. Live Pi
and OpenRouter integration still requires a smoke test on the selected versions.

## Phase 1 paired continuations (`phase1.py`)

This measures hypotheses H1 and H2 from the experiment plan: how much provider
cache reuse survives compaction, and whether switching from warm provider A to
cold provider B costs less right after compaction than before it. It drives real
Pi through real gateways (in-process `GatewayServer`, one per Pi process, each
with its own journal), so every request has the gateway's usual metadata and
billing rows.

Each repeat:

1. **Prime.** A tiny separate Pi session is sent to A and to B so Pi's shared
   system prompt is equally warm on both. Without this, the first request B
   ever sees also pays for that shared prefix and inflates whichever switch arm
   runs first. `--no-prime` disables it.
2. **Warm.** One Pi session on a gateway pinned to A receives `--warm-turns`
   prompts of synthetic repository data (`--chunk-chars` each). A fixed-length,
   run-unique marker appears in **every** turn, so neither the summary nor the
   kept recent messages can match an earlier repeat's cached prefix.
3. **Pre checkpoint.** The session file is copied. `pre_stay_A` and
   `pre_switch_B` each resume a copy through a fresh gateway pinned to A or B
   and send the same continuation prompt (one request each).
4. **Compact once on A** (manual RPC `compact`, auto-compaction off, fixed
   `--keep-recent-tokens`). Summary requests are identified by their position
   in the warm journal, so the Pi bridge extension is not required.
5. **Post checkpoint.** The compacted session is copied. `post_stay_A` and
   `post_switch_B` resume copies of the *same* summary, as in step 3.

Pair order alternates between repeats. Pi never receives `OPENROUTER_API_KEY`;
it reaches OpenRouter only through the gateway token.

```sh
# Plan and list-price upper bound (no requests):
python3 -m routing_experiment.phase1 --model AUTHOR/MODEL \
  --provider-a EXACT_A --provider-b EXACT_B \
  --pricing-manifest results/feasibility-01/manifest.json

# Execute (billable); needs OPENROUTER_API_KEY and Pi on PATH or --pi-bin:
python3 -m routing_experiment.phase1 --model AUTHOR/MODEL \
  --provider-a EXACT_A --provider-b EXACT_B --repeats 3 \
  --execute --output-dir results/phase1-01
```

Run the feasibility check first and choose a pair with `ready_for_cache_study`.
Size `--chunk-chars` and `--warm-turns` so the warm prompt is well above both
providers' minimum cacheable prefix and below the context limit.

Outputs (the directory must not exist). Git tracks only `manifest.json` and the
summaries; see [results/README.md](../results/README.md) for what is shared:

| Path | Contents |
| --- | --- |
| `manifest.json` | Pi version, harness commit, configuration, compaction settings, continuation prompt |
| `journals/<run_id>.jsonl` | Gateway journals: primes, warm + compaction, and one per arm (metadata only) |
| `sessions/` | Pi session checkpoints and per-arm copies (synthetic data only), for audit |
| `repeats.jsonl` | Per-repeat record: marker, order, run IDs, compaction token estimates |
| `billing/auto-01.jsonl` | Automatic read-only lookups for charges still pending after the run |
| `summary.json` | Per-arm usage, cost, provider; switch penalties; H1 fields; problems |

Per repeat, `switch_penalty.pre` and `.post` are `switch - stay` for cost,
uncached input tokens, and cached tokens. `post_minus_pre_cost_usd < 0` supports
H2. The dollar penalty mixes the cache effect with any A/B price difference;
the uncached-token penalty does not. `h1` reports the first post-compaction
cached fraction on A and absolute cached tokens before vs after. Unknown cache
counts or charges stay `null`, and a missing charge makes totals `null`.
`problems` lists arms with no single completed request, failed status, or an
unresolved actual provider.

If charges are still pending, run `reconcile.py` later with
`--journals results/phase1-01/journals/*.jsonl --output results/phase1-01/billing/manual-01.jsonl`,
then `python3 -m routing_experiment.phase1 --summarize results/phase1-01`,
which writes `summary-reconciled.json` and makes no requests.

For plotting, `python3 -m routing_experiment.export_csv results/phase1-01` writes
`phase1_arms.csv` and `phase1_penalties.csv`; it also exports a compaction-matrix
`report.json`. See [results/README.md](../results/README.md#plotting).

Known limits:

- Pi runs with `--no-tools`, so each prompt is exactly one request and the shared
  prefix is only Pi's system prompt (about 600 tokens), which may be below a
  provider's minimum cacheable length. Coding-task prefixes with tool schemas are
  Phase 2's job.
- No serialized-prompt longest-common-prefix bound is computed; the gateway
  deliberately does not log prompts.
- The offline end-to-end test uses a fake OpenRouter whose prefix cache is
  message-granular. It checks the harness and the expected pattern, not real
  provider behavior.

## Pi coding-task harness and fixed-provider calibration

`task_harness.py` copies a versioned task seed into a fresh work directory,
starts an isolated Pi RPC session through the streaming gateway, runs the task's
checker, and joins gateway calls to resolved OpenRouter charges. The first
fixture, `task_cases/config_limit`, asks Pi to fix configuration precedence and
preserve zero as a valid limit. Its test fails on the seed and passes after the
fix. `PROJECT_CONTEXT.md` contains synthetic history long enough to exercise
automatic compaction. That first fixture failed calibration (`calibration-01`):
the agent read all of `PROJECT_CONTEXT.md` in one tool call, about 13k tokens.
Pi compacted mid-turn but kept that in-progress read, so the post-compaction
prompt was 16,351 of 16,384 tokens and the model stopped after one output token.
`task_cases/config_limit_split` has the same code, tests, and fix, but splits
about 7k tokens of history into five files of about 1.4k tokens each, listed in
`PROJECT_CONTEXT.md`, and asks for one file per read call. No single read can
fill the window, and compaction triggers between reads. Pass it with
`--task routing_experiment/task_cases/config_limit_split/task.json`.
Every attempt uses Pi's native `pi-default` compaction
with `keepRecentTokens=0`, the same model and tools, and a fresh workspace.

`calibration.py` runs that task once on each fixed provider by default. It
requires a feasibility report with passing tool, provider, cache, and billing
checks. It alternates provider order on additional repeats and records task
success, actual model/provider, compactions, remaining calls after the first
compaction, cache reads, output tokens, resolved cost, and wall time. The
calibration command exercises only fixed-provider arms; the separate adaptive
policy requires frozen forecasts from a valid pilot.

`python3 -m routing_experiment.ab_summary results/calibration-04` summarizes a
finished calibration run without making requests: per-arm cost, wall time,
first-delta latency, output, compactions, compaction cost share, cache share,
and mid-run cache misses, plus paired B−A differences with an exact sign test.
`calibration-04` (5 repeats per arm, split task) found B cheaper and faster in
4 of 5 pairs (p = 0.375). A's costliest runs were its two 3-compaction runs.

Inspect the plan and fixture without sending model requests:

```sh
python3 -m routing_experiment.calibration \
  --model deepseek/deepseek-v4.1-flash-1017 \
  --provider-a deepinfra/fp8/flex --provider-b pearl-research/fp8 \
  --feasibility-manifest results/feasibility-05/manifest.json \
  --feasibility-report results/feasibility-05/summary-reconciled.json \
  --output-dir results/calibration-01
```

When a Pi binary and an OpenRouter key are available, add `--pi-bin PATH`,
`--env-file .env`, and `--execute` to run the billable pilot. The defaults
allow at most 18 model requests and 180 seconds per attempt, and stop between
attempts at a $0.20 resolved-cost budget. The printed uncached list-price
estimate is a planning estimate, not a guaranteed spend cap. Use a new output
directory for each run. Pi session data, task copies, and journals stay local;
`manifest.json` and `summary.json` are the shareable metadata files. A pilot
needs both tasks to pass, at least one compaction in each attempt, resolved
billing, correct providers, and the same actual model revision before it is
valid for comparison.

## Policy comparisons (`compare.py`) and hidden-test quality

`compare.py` runs one task under fixed-a, fixed-b, compaction-aware,
switch-at-request (a timing control that switches after `--switch-after` agent
requests) and sticky, for `--repeats` rounds with rotated order, under a hard
`--max-usd` cap with a reserve. `--concurrency N` runs attempts in parallel
(each with its own task marker; the budget reserves money for every attempt in
flight). Costs come from `usage.cost` in each response, so there is no billing
wait (`--no-inline-cost` restores the delayed lookup). `--context-window`,
`--reserve-tokens` and `--max-output-tokens` set Pi's window; compaction starts
at window minus reserve (6,384 tokens at the 16k default, 22,768 at 32k).
`python3 -m routing_experiment.compare_summary results/comparison-01` prints
per-policy tables and paired sign tests.

`task_cases/exercism_hidden` measures quality instead of pass/fail. It bundles
12 exercises from Aider's polyglot (hardest-Exercism) Python set. The agent
sees each exercise's instructions, stub and a few example tests
(`<module>_examples_test.py`, about 20% of the cases). The full test files
(208 tests) live in `hidden/` beside the seed, are never copied into the
workspace, and are overlaid into a scratch copy only for grading. `task.json`
declares `hidden_tests` and `score_tests`; `check_task` then also returns a
per-file score (tests passed, exercises fully solved, per-exercise mean), each
file run in its own subprocess with a timeout, so a hang or import error only
costs that exercise. Scores appear in calibration and comparison rows
(`score_*`) and in a quality table in `compare_summary`. See
`task_cases/exercism_hidden/SOURCE.json` for selection, provenance and the
one documentation change. Twelve exercises are about three times longer than
the four-exercise tasks, so allow more requests (for example
`--max-requests 120`), and use `--context-window 32768` to get compactions
that are rarer and larger.

## Pipelines and feasibility reconciliation

`pipeline.py` chains calibration, config derivation and a policy comparison
into one command (the orchestration behind the overnight run and Tests A/B).
It is a dry run by default and prints the planned commands and budget. With
`--execute` it runs each step from the repo root, skips steps whose output
already exists (rerun the same command to resume after a stop), stops if
calibration lacks a valid run on both providers, and refuses to start if the
step caps exceed `--total-cap`. With the timing control in `--policies`, it
derives the switch point from calibration (`--switch-rule late|half`) unless
`--switch-after` is given. See the module docstring for a full example.

`reconcile_feasibility.py` turns a feasibility run into the
`summary-reconciled.json` that calibration and comparisons require. It only
does read-only billing lookups, and retries for up to `--max-wait` seconds
because OpenRouter's billing records lag a few minutes:
`python3 -m routing_experiment.reconcile_feasibility results/feasibility-11 --env-file .env`.

## Running on another machine (for example a Mac mini)

Everything except the API key and raw run data travels through git. The
harness is standard-library Python; the agent is the Pi CLI.

1. Install Python 3.13 and Node 22, then the Pi version these results used:
   `npm install -g @earendil-works/pi-coding-agent@1.6.0` (check with `pi --version`).
   The results were produced on Python 3.13. The harness is standard library
   only, so newer versions (Homebrew may install 3.15) should work; if a test
   fails only there, rerun it with `python3.13` (`brew install python@3.13`).
2. Clone the branch and move into it; every command below runs from the repo root:
   `git clone -b routing-baselines https://github.com/allenh99/AISystemsProject.git`, then
   `cd AISystemsProject`.
3. Copy `.env` (one line, `OPENROUTER_API_KEY=...`) into the repo root by hand,
   for example with AirDrop or a password manager. It is gitignored; never commit it.
4. Check the install offline (no requests, about 10 seconds), from the repo root:
   `python3 -m unittest discover -s routing_experiment -t .`
   It should end with `OK (skipped=3)`. If it says
   `Start directory is not importable: 'routing_experiment'`, you are not in the
   repo root: `cd` into `AISystemsProject` and run it again.
5. Dry-run first, then add `--execute`. Keep long runs alive across sleep and
   disconnects: start a `tmux` session, and run the pipeline under
   `caffeinate -i` so the Mac does not sleep mid-run.

Only summaries and manifests are committed. Raw journals, Pi sessions and
logs stay on the machine that ran them; copy `results/` with `rsync` if you
need them elsewhere. Pi's bash tool is not sandboxed, so the agent could read
files outside its workspace (including hidden tests); comparison rows count
such references in `outside_access_mentions`. Running the agent in a container
would prevent it rather than detect it.

## Compaction strategy x model matrix (`compaction_matrix.py`)

This answers: *for two arbitrary models, which Pi compaction strategy preserves
the most task state, and at what cost?* For each CompactBench v0.3 case and each
strategy, one Pi RPC session runs on the **compactor model** (A). Each cycle's
turns are pasted as quoted data (in ~1.5k-token prompts, so Pi has message
boundaries to cut at), and Pi's `compact` command runs with the strategy's
extension and settings. The persisted session file is then **copied**. Each
**reader model** (A, B, ...) opens its own copy in a separate Pi process and
answers that cycle's probes. Readers therefore see byte-identical compacted
state, and the main session never sees the probes. Questions and scores come
from CompactBench's own `render_question`/`score_probe`.

### Strategies

Pi has two native control surfaces: settings (`compaction.keepRecentTokens`,
`reserveTokens`, `modelOverrides`, `enabled`) with `/compact [instructions]`,
and the `session_before_compact` extension hook, which can replace or cancel
any compaction. The strategies below cover both. Every extension **cancels**
compaction on failure instead of silently falling back to Pi's default, which
would mislabel results.

| Name | Mechanism | Summary LLM call |
| --- | --- | --- |
| `pi-default` | Built-in structured summary (Goal/Progress/Decisions/...), `keepRecentTokens=0` | compactor model, 2 calls/cycle (history + split-turn prefix) |
| `pi-default-keep2k` | Built-in summary + last ~2k tokens verbatim | compactor model |
| `pi-focused` | Built-in + `compact` `customInstructions` that preserve exact values and statuses | compactor model |
| `cross-model` | `pi_strategies/cross-model.ts`: Pi's own exported `compact()` (identical prompts) on `--summary-model` | **summary model** |
| `full-replace` | `pi_strategies/full-replace.ts`: Pi's custom-compaction example, one free-form summary | compactor model |
| `ledger` | `pi_strategies/ledger.ts`: typed state ledger with explicit CURRENT/SUPERSEDED/REJECTED statuses, updated in place | compactor model |
| `extractive` | `pi_strategies/extractive.ts`: port of CompactBench's regex extractive baseline | none |
| `truncate` | `pi_strategies/truncate.ts`: drop history, keep last ~2k tokens | none (floor) |

Not used: branch summarization (`/tree` navigation, not context compaction) and
overflow recovery (the same summarizer, triggered by a provider error).

### Run

`compaction_matrix.py` needs the optional `compactbench==0.3.0` package for
case parsing and scoring. Install it in a virtualenv, not the system Python:

```sh
python3 -m venv .venv && .venv/bin/pip install compactbench==0.3.0
npm install -g @earendil-works/pi-coding-agent   # Pi CLI, 1.6.0 tested
# Dry run with an itemized estimate (no requests):
.venv/bin/python -m routing_experiment.compaction_matrix \
  --compactor-model openrouter/anthropic/claude-sonnet-5.5 \
  --reader-models openrouter/anthropic/claude-sonnet-5.5 openrouter/openai/gpt-6.1-sol \
  --summary-model openrouter/anthropic/claude-haiku-5.5 \
  --price-snapshot routing_experiment/price_snapshots/openrouter_2026-11-20.json
# Cheap pilot first, then add --execute --output results/matrix.json
```

Model IDs are `provider/modelId` as Pi names them (`pi --list-models`).
OpenRouter IDs keep their own slash: `openrouter/anthropic/claude-haiku-5.5`.

### Offline end-to-end test

`mock_llm_server.py` is a stdlib OpenAI-compatible fake. With a real Pi binary,
the test drives actual Pi compaction for all 8 strategies against it. It makes
no network or billable calls and checks that each strategy called the intended
summarizer and that both readers scored:

```sh
PI_BIN_FOR_TESTS=$(which pi) .venv/bin/python -m unittest routing_experiment.test_compaction_matrix -v
```

### Known limits

- The reader is a Pi session holding summary plus kept messages, not
  CompactBench's bare-artifact reader. Scores are not leaderboard-comparable.
- Mock answers only check the plumbing. Real recall numbers require `--execute`.
- Costs come from Pi's usage estimates. Reconcile them with OpenRouter generation metadata.
- The estimator assumes list prices with no cache discount. Offline, it matched
  measured call counts exactly and overstated input tokens by about 30%.
