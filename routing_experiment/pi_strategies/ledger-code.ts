/**
 * Strategy "ledger-code": the "ledger" representation (one fact per line with
 * an explicit status, previous ledger UPDATED in place) with sections for a
 * coding agent instead of CompactBench's project chatter: the task, files,
 * findings, commands and test results, decisions, next steps.
 *
 * Compared with Pi's default (Goal / Progress / Decisions prose template plus
 * automatic read/modified file lists), this changes the summary's
 * representation and length; it is a representation ablation, not a test of
 * incremental updating (Pi's default also updates the previous summary).
 *
 * Summarizer: PI_COMPACTOR_MODEL if set, otherwise the session model.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import { cancelCompaction, compactionSucceeded, summarize } from "./_common.ts";

export const CODE_LEDGER_INSTRUCTIONS = `Write a WORK LEDGER that will completely replace the conversation for the coding agent that continues this task.

Use exactly these sections, one fact per line, newest information winning:

## Task
- The issue to resolve, with its exact error messages, expected behaviour, and any constraints given (for example "do not modify tests").
## Files
- <path>: [READ|MODIFIED|CREATED] <what it contains or what was changed, with function/class names>
## Findings
- [CONFIRMED|REJECTED|OPEN] <hypothesis or fact about the cause, with the evidence>
## Commands and results
- \`<exact command>\` -> <result: pass/fail counts, error, or key output>   (keep only the latest run of each command)
## Decisions
- [CURRENT|SUPERSEDED by <x>] <approach chosen and why>
## Next steps
- <the immediate next actions, in order>

Rules: copy paths, identifiers, error text, and numbers exactly. Never invent
facts. Omit tool output that no longer matters. Output only the ledger.`;

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } =
			event.preparation;
		try {
			const conversationText = serializeConversation(convertToLlm([...messagesToSummarize, ...turnPrefixMessages]));
			const previous = previousSummary
				? `<previous-ledger>\n${previousSummary}\n</previous-ledger>\n\nUpdate the previous ledger with the NEW messages below. Change statuses when a finding is confirmed or rejected or a decision is replaced; keep every line that is still valid.\n\n`
				: "";
			const focus = event.customInstructions ? `\n\nAdditional focus: ${event.customInstructions}` : "";
			const text = `${previous}<conversation>\n${conversationText}\n</conversation>\n\n${CODE_LEDGER_INSTRUCTIONS}${focus}`;
			const { summary, usage, compactorModel } = await summarize(ctx, event.signal, text);
			compactionSucceeded();
			return {
				compaction: {
					summary,
					firstKeptEntryId,
					tokensBefore,
					usage,
					details: { strategy: "ledger-code", compactorModel },
				},
			};
		} catch (error) {
			return cancelCompaction(ctx, "ledger-code", error);
		}
	});
}
