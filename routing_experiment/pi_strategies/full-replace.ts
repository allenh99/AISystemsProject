/**
 * Strategy "full-replace": adapted from Pi's examples/extensions/custom-compaction.ts.
 * One free-form "comprehensive summary" call over messagesToSummarize plus the
 * split-turn prefix, with the previous summary as context. Unlike Pi's default
 * it does not use the fixed Goal/Progress/Decisions template, does not run a
 * separate turn-prefix summary, and does not track read/modified files.
 *
 * Summarizer: PI_COMPACTOR_MODEL if set, otherwise the session model.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import { cancelCompaction, compactionSucceeded, summarize } from "./_common.ts";

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } =
			event.preparation;
		try {
			const conversationText = serializeConversation(convertToLlm([...messagesToSummarize, ...turnPrefixMessages]));
			const previousContext = previousSummary ? `\n\nPrevious session summary for context:\n${previousSummary}` : "";
			const focus = event.customInstructions ? `\n\nAdditional focus: ${event.customInstructions}` : "";
			const text = `You are a conversation summarizer. Create a comprehensive summary of this conversation that captures:${previousContext}

1. The main goals and objectives discussed
2. Key decisions made and their rationale
3. Important code changes, file modifications, or technical details
4. Current state of any ongoing work
5. Any blockers, issues, or open questions
6. Next steps that were planned or suggested

Be thorough but concise. The summary will replace the ENTIRE conversation history, so include all information needed to continue the work effectively.${focus}

Format the summary as structured markdown with clear sections.

<conversation>
${conversationText}
</conversation>`;
			const { summary, usage, compactorModel } = await summarize(ctx, event.signal, text);
			compactionSucceeded();
			return {
				compaction: {
					summary,
					firstKeptEntryId,
					tokensBefore,
					usage,
					details: { strategy: "full-replace", compactorModel },
				},
			};
		} catch (error) {
			return cancelCompaction(ctx, "full-replace", error);
		}
	});
}
