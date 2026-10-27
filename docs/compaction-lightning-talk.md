# Lightning talk: Compaction-aware provider switching

**Format:** 3 slides. **Target:** about 3 minutes at a normal speaking pace,
leaving roughly 1 minute under the strict 4-minute limit. **Status:** proposed
experiment and offline-tested pilot; no live results yet.

## Slide 1 — The cost question (about 50 seconds)

**On slide**

- Long coding sessions repeatedly send growing context to a model.
- Prompt caching reduces that cost, but switching providers can lose cache reuse.
- **Question:** Is the moment after compaction a cheaper time to switch?

**Say:** “Our project is about the cost of a coding agent's long sessions.
As the conversation grows, each model call can resend a lot of context.
Providers may discount input they have cached, which makes switching providers
potentially expensive. Pi periodically compacts older history into a summary,
so the next request is shorter. Our hypothesis is that this may create a point
where switching to a cheaper provider saves money. We need to test that, because
compaction does not necessarily erase every cached prefix.”

## Slide 2 — How we will test it (about 70 seconds)

**On slide**

`Pi session → manual compaction → stay on A or switch to B`

- **Pilot:** public CompactBench transcripts and recall questions.
- **Main comparison:** fixed A, fixed B, sticky routing, and switch after
  compaction on the same tasks and exact model.
- Candidate real coding tasks: a small SWE-EVO subset.

**Say:** “We have a small pilot using two public CompactBench cases. Each case
provides a transcript and a question with a known answer. Our runner is set up
to feed that transcript to Pi, trigger manual compaction, and check whether the
answer survives. That checks the memory side of the experiment. For the cost question,
we need longer coding sessions that produce meaningful prompt-cache activity.
We will run matched tasks with the same model and compare staying on one
provider with switching immediately after compaction. Fixed and sticky routing
are necessary baselines: if one fixed provider is cheapest, the switching rule
has not earned its complexity.”

## Slide 3 — What we will measure and where we are (about 65 seconds)

**On slide**

| Primary outcome | Supporting measurements |
| --- | --- |
| **Actual billed dollars per successful task** | Cached input tokens before/after compaction; recall and task success; task time |

- Working code: request replay, A/B cost comparison, and offline-tested Pi pilot.
- Next gate: verify live cache and billing fields; then run longer paired tasks.
- **No experimental result yet.**

**Say:** “Cost is the main metric, including the compaction call, retries, and
failed attempts. We will also check that tasks still succeed, because a cheaper
failed run is not useful. Cached-token counts before and after compaction help
explain the bill; recall questions check that Pi kept important information.
The current code supports request replay and A/B comparisons, and the Pi pilot
has passed offline tests. We have not run a live provider comparison yet. The
next step is to verify that both endpoints report actual charges and cache
reads, then run longer paired tasks.”

## Sources for notes

- [CompactBench public repository](https://github.com/compactbench/compactbench)
- [SWE-EVO dataset](https://huggingface.co/datasets/Fsoft-AIC/SWE-EVO)
- [Pi compaction reference](https://pi.dev/docs/latest/compaction)
- [OpenRouter prompt caching and usage fields](https://openrouter.ai/docs/guides/best-practices/prompt-caching)
