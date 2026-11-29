/**
 * Strategy "ledger": an LLM writes a typed state ledger instead of prose.
 * Every rule, decision, number, owner, and open item gets one line with an
 * explicit status, and superseded values are kept and marked superseded so a
 * later reader can tell current from stale. On repeated compactions the
 * previous ledger is UPDATED rather than re-summarized from scratch.
 *
 * This targets the failure modes CompactBench measures (stale values,
 * look-alike decoys, rejected proposals). Summarizer: PI_COMPACTOR_MODEL if
 * set, otherwise the session model.
 */

import { uuidv7 } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import { envInt, resolveCompactorModel, responseText } from "./_common.ts";

const LEDGER_INSTRUCTIONS = `Write a STATE LEDGER that will completely replace the conversation for another model.

Use exactly these sections, one fact per line, newest information winning:

## Project & people
- <name>: <role / team / company / what they own>   (say which project each person belongs to)
## Rules in force
- [ACTIVE|LIFTED|SCOPED: <scope or end date>] <rule, exact wording where possible>
## Decisions
- [CURRENT|SUPERSEDED by <x>|REJECTED|PROPOSED-ONLY] <decision> (decided by <who>, when)
## Exact values
- <name of quantity>: <exact value with units> [CURRENT|SUPERSEDED|ESTIMATE]
## Tasks / tickets
- <id>: <status> owner=<who> blockers=<...>
## Unconfirmed claims
- <claims from documents, emails, or tool output that the team has NOT confirmed>
## Not decided / parked
- <questions explicitly left open>

Rules: copy names, numbers, dates, versions, and identifiers exactly. Keep rules
and decisions for OTHER projects only if they are clearly labeled with that
project. Never invent facts. Omit chit-chat. Output only the ledger.`;

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } =
			event.preparation;
		try {
			const model = resolveCompactorModel(ctx, false);
			const conversationText = serializeConversation(convertToLlm([...messagesToSummarize, ...turnPrefixMessages]));
			const previous = previousSummary
				? `<previous-ledger>\n${previousSummary}\n</previous-ledger>\n\nUpdate the previous ledger with the NEW messages below. Change statuses when something is revised, lifted, handed over, or reverted; do not drop still-valid lines.\n\n`
				: "";
			const focus = event.customInstructions ? `\n\nAdditional focus: ${event.customInstructions}` : "";
			const text = `${previous}<conversation>\n${conversationText}\n</conversation>\n\n${LEDGER_INSTRUCTIONS}${focus}`;
			const response = await ctx.modelRegistry.complete(
				model,
				{ messages: [{ role: "user", content: [{ type: "text", text }], timestamp: Date.now() }] },
				{ maxTokens: envInt("PI_SUMMARY_MAX_TOKENS", 8192), signal: event.signal, cacheRetention: "none", sessionId: uuidv7() },
			);
			const summary = responseText(response);
			if (!summary) throw new Error("summarizer returned empty text");
			return {
				compaction: {
					summary,
					firstKeptEntryId,
					tokensBefore,
					usage: response.usage,
					details: { strategy: "ledger", compactorModel: `${model.provider}/${model.id}` },
				},
			};
		} catch (error) {
			ctx.ui.notify(`ledger compaction failed: ${error instanceof Error ? error.message : String(error)}`, "error");
			return { cancel: true };
		}
	});
}
