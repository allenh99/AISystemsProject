# System overview

This project studies whether switching LLM providers immediately after context
compaction can reduce the cost of a coding-agent task without reducing task
success. The experiment should use the same exact model at both providers so
that provider routing, rather than model capability, is the main variable.

The repository currently supplies provider checks, a live routing gateway,
compaction instrumentation, baseline policies, and a small coding-task harness.
**The adaptive policy can make a forecast-based boundary decision, but its
forecasts still need calibration and the repeated coding-task comparison has
not yet been automated.**

See the [experiment plan](../compaction-aware-routing-experiment-plan.md) for
the study protocol and the [routing README](../routing_experiment/README.md)
for commands, configuration, and operational limits.

## Architecture

```mermaid
flowchart LR
    Task["Coding task and repository"] --> Pi["Pi coding agent"]
    Pi --> Gateway["Local gateway"]
    Extension["Pi compaction extension"] -->|"Acknowledged lifecycle events"| Gateway
    Gateway --> Policy["Routing policy"]
    Policy -->|"Selected endpoint"| Gateway
    Gateway --> OpenRouter["OpenRouter"]
    OpenRouter --> A["Provider A"]
    OpenRouter --> B["Provider B"]
    Gateway --> Journal["Metadata journal"]
```

Pi performs the coding work: reading files, calling tools, editing code, running
tests, and managing its conversation. The gateway chooses where inference
requests go and measures their outcomes. The Pi extension reports compaction;
it does not replace Pi's summarizer or change when compaction happens.

One gateway process represents one task attempt with one run ID. Both providers
receive requests for the configured model. The Python components use the
standard library; the small TypeScript extension runs inside Pi.

## Main components

| Component | Responsibility |
| --- | --- |
| [feasibility.py](../routing_experiment/feasibility.py) | Discover endpoints, save prices/capabilities, and optionally test tools, cache reads, provider identity, and billing |
| [gateway.py](../routing_experiment/gateway.py) | Accept Pi requests, apply routing decisions, stream responses, and record measurements |
| [policy.py](../routing_experiment/policy.py) | Define the routing interface, baseline policies, forecast-based adaptive policy, and placeholder |
| [pi-compaction.ts](../routing_experiment/pi-compaction.ts) | Report Pi compaction events and attach request-phase headers |
| [compaction.py](../routing_experiment/compaction.py) | Validate event ordering and track active compaction and the next routing boundary |
| [openrouter.py](../routing_experiment/openrouter.py) | Share discovery, generation metadata, and non-streaming replay transport |
| [telemetry.py](../routing_experiment/telemetry.py) | Write append-only journals and normalize usage/billing fields |
| [reconcile.py](../routing_experiment/reconcile.py) | Recover pending charges without replaying inference requests |
| [task_harness.py](../routing_experiment/task_harness.py) | Run Pi on a fresh task snapshot, check success, and reconcile attempt costs |
| [calibration.py](../routing_experiment/calibration.py) | Plan and run a bounded A/B fixed-provider coding-task pilot |

## What happens during a run

1. **Check the provider pair.** The feasibility command saves an endpoint and
   pricing snapshot. With `--execute`, it performs a tool round trip and sends
   repeated synthetic prefixes to look for cache reads. Missing or zero cache
   reads are inconclusive; missing charges are not treated as free requests.
2. **Start the gateway and Pi.** Pi uses the gateway as its OpenRouter endpoint.
   For instrumented runs, the extension registers its bridge ID and run ID.
   Both compaction-aware policies require registration; other policies can require
   it with `--require-compaction-events`.
3. **Receive a model request.** The gateway checks the model and request phase,
   then constructs `RequestInfo` and `RoutingState` for the selected policy.
4. **Apply the decision.** The policy returns a `RoutingDecision` containing the
   endpoint, policy name, reason, and any estimates. The gateway sets the stable
   session ID and routing fields while preserving messages, tools, and settings.
5. **Forward and measure.** Responses stream back to Pi. The gateway observes
   timing, usage, generation ID, and errors without logging response text.
6. **Resolve billing.** A background worker retrieves the actual provider and
   charge. This lookup does not delay model output. Pending charges can be
   reconciled later using the saved generation IDs.

The gateway never automatically retries generation POSTs. A retry by Pi is a
separate request attempt and gets its own record. Only one generation is active
at a time per gateway process.

## How compaction becomes an experimental boundary

The extension observes Pi's `session_before_compact`, `session_compact`, and
`session_compact_failed` hooks. It sends authenticated events to `POST /events`
and waits for acknowledgement before proceeding.

| Event or request | Gateway behavior |
| --- | --- |
| Compaction starts | Save the compaction ID and enter the compaction phase |
| Summary request | Label it `kind=compaction` and account for its usage and charge |
| Compaction succeeds | Mark a pending routing boundary |
| Next accepted model request | Set `first_post_compaction=true`, ask the policy for a decision, and consume the boundary |
| Compaction fails or is cancelled | Clear the active phase without creating a successful boundary |

Pi also attaches phase headers to requests. The gateway checks that those
headers agree with the acknowledged event state, then strips them by forwarding
only its own upstream headers. A missed success notification therefore cannot
silently turn a normal agent request into a mislabeled summary request.

Exact duplicate events do not repeat state transitions. Conflicting events or
phase mismatches invalidate the run. The first-post marker identifies the first
accepted attempt, even if that attempt subsequently fails; retries do not
recreate the boundary. Multiple compactions are supported, with a post-compaction
request between successful compactions. Session replacement requires a new run.

## Where policies are implemented

All live policies implement `choose(RequestInfo, RoutingState)` in
[policy.py](../routing_experiment/policy.py). The gateway applies their results;
policy implementations do not perform HTTP requests or rewrite prompts. A
policy that learns from the run (currently only `RecentLatencyPolicy`) also
defines `observe(provider, outcome)`, which the gateway calls after each
request with its status and timing, before the next request is routed.

| Policy | Current behavior | Role in the study |
| --- | --- | --- |
| `FixedPolicy` | Always select the configured endpoint | Run once with A and once with B as fixed-provider baselines |
| `NativeStickyPolicy` | Return no manually selected endpoint, optionally restricted to A and B | Let OpenRouter manage routing and stickiness with a stable session ID |
| `RequestPricePolicy` | Select the lowest estimated current-request cost | Baseline that ignores cache reuse and switching penalties |
| `RecentLatencyPolicy` | Select the lowest recent median TTFT, exploring unmeasured endpoints first | Naive latency baseline from the proposal; ignores price and cache |
| `CompactionAwarePolicy` | Compare frozen remaining-cost forecasts at the first request after compaction | Proposed boundary decision; needs calibrated inputs |
| `CompactionAwarePlaceholder` | Stay on the current endpoint at every turn | Preserve the original no-switch integration control |

The request-price baseline freezes prices from a feasibility manifest. It uses
one common forecast for all endpoints: serialized context bytes divided by four
as an input-token proxy, plus a configured expected output count bounded by the
request's output cap. It includes input/output prices and the request fee.
This is an approximation for text workloads with flat prices, not measured
token usage. Its predictions never replace billed charges in the analysis.

`CompactionAwarePolicy.choose()` inspects the first post-compaction request,
estimates its input tokens from its measured serialized byte size and a frozen
calibration ratio, then applies per-turn growth, output, and cache forecasts.
It switches only when projected savings exceed a pre-registered margin. The
gateway marks the decision as made so later compactions cannot trigger another
switch. Provider token prices and the alternative's cold first request are in
the frozen config. The placeholder
remains available separately; it always retains `state.current_provider` and
records `implemented=false`. Placeholder runs must not be presented as results
from the adaptive algorithm.

The existing `choose_after_compaction()` helper compares forecast remaining
costs for offline analysis. Remaining-turn, token, and cache forecasts still
need to be calibrated and validated before using the live policy in the study.

## What the experiment records

The journal contains routing decisions, Pi events, request starts/finishes,
generation IDs, and billing events. Join request-related records by `request_id`;
asynchronous billing records need not appear beside the corresponding request.
Use compaction IDs to connect summary requests and the first continuation.

Measurements include requested and actual provider, input/output tokens, cache
reads/writes, first generated text/reasoning/tool timing, response duration,
request status, and actual charges. First response bytes may be keepalives and
are recorded separately from generated output. Non-streaming responses have
no first-delta timing. Logs omit prompts, summaries, answers, and credentials.

Count one resolved charge per request. Keep unknown charges visible and include
compaction, retries, and failed attempts in task cost. Gateway response durations
exclude tool execution. The coding-task harness measures total wall time separately.

## Supporting diagnostics and remaining work

The older [request replay runner](../routing_experiment/core.py) compares supplied
request snapshots across candidates. Its `post_compaction` label does not create
a real compaction. It remains useful for controlled replay comparisons.

The [CompactBench pilot](../routing_experiment/compactbench_pi.py) separately
drives manual Pi compaction and scores recall on two small public transcripts.
It checks retained information, not coding-task success or provider-switching
savings. Its existing configuration disables extensions and does not automatically
load the compaction bridge.

The [coding-task harness](../routing_experiment/task_harness.py) runs Pi against
a fresh synthetic repository snapshot and checks whether its tests pass. The
[calibration command](../routing_experiment/calibration.py) runs one task on
each fixed provider with native automatic `pi-default` compaction and resolved
generation charges. This pilot is a small calibration check, not the repeated
adaptive-policy comparison.

To complete the experiment, the remaining work is to:

- Finish a valid two-provider coding-task calibration pilot.
- Calibrate the adaptive policy's frozen forecasts and margin.
- Add more representative coding tasks and validate their outcome checks.
- Run repeated, randomized policy comparisons and analyze cost, success, cache
  behavior, and completion time against both sticky and cheaper fixed routing.

Offline tests cover the protocol, state transitions, routing, streaming, and
billing behavior using fake servers and Pi hooks. They establish implementation
behavior, not live provider compatibility or evidence that the proposed policy
saves money. Test commands and live setup instructions are in the
[routing README](../routing_experiment/README.md#offline-verification).
