# Lightning talk: Compaction-aware provider switching

**Length:** five slides, about 2–3 minutes. **Status:** proposal and working
pilot code; no live cost or accuracy results yet.

## Slide 1 — Research question and value

**On slide**

- Can a coding agent switch providers after compaction and spend less per task?
- Cost is the primary outcome; correct task completion is required.

**Say:** “Long coding sessions repeatedly send growing context to a model.
Prompt caching can lower that bill, but switching providers may lose the
discount. We want to test whether compaction, which shortens the context,
creates a cheaper point to switch.”

## Slide 2 — What happens at compaction

**On slide**

`long conversation → Pi summary + retained recent turns → next model request`

- Some stable prompt prefix may still be cached.
- Remembered facts and cached tokens are different measurements.

**Say:** “Pi summarizes older history and keeps some recent turns. A provider
cache is separate: it stores reusable prompt prefixes. We will measure the
cache actually read after compaction, not assume that compaction resets it.”

## Slide 3 — Benchmarks and experiment

**On slide**

- **Pilot:** two public CompactBench cases, manual Pi compaction, recall probe.
- **Main study:** longer coding tasks; compare fixed A, fixed B, sticky routing,
  and a switch immediately after compaction.
- Same task and exact model across provider arms.

**Say:** “CompactBench gives us reproducible transcripts and questions with
known answers. Our pilot feeds a small subset through Pi to verify the
compaction boundary and recall logging. We then need longer coding sessions to
test provider-cache savings, because these short cases may not qualify for
prompt caching.”

## Slide 4 — Measurements

**On slide**

| Main outcome | Checks and explanation |
| --- | --- |
| Actual dollars per successful task | Task success, compaction cost, retries |
| Cache reads before/after compaction | Cached input tokens and share of prompt |
| Time | Total task time and first-token delay |

**Say:** “The main comparison is actual billed cost, including the
summarization call. We will also report task success and time so a cheaper but
failed run is not treated as a win. Cached-token counts explain where any
savings came from.”

## Slide 5 — Current status and next decisions

**On slide**

- Built request replay, cost summaries, and configurable A/B comparison.
- Added an offline-tested Pi/CompactBench pilot; live API run is pending keys.
- Next: verify endpoint cache telemetry, run longer paired tasks, then test the
  compaction-aware switch rule.

**Say:** “We have code to compare candidates and a pilot that calls Pi's real
manual compaction. We have not measured the hypothesis yet. The next gate is
checking that both provider endpoints report cache reads and actual charges;
then we can run paired task comparisons.”

## Sources for notes

- [CompactBench public repository](https://github.com/compactbench/compactbench)
- [Pi compaction reference](https://pi.dev/docs/latest/compaction)
- [OpenRouter prompt caching and usage fields](https://openrouter.ai/docs/guides/best-practices/prompt-caching)
