/**
 * Strategy "truncate-task": NO model call. Older history is dropped and the
 * "summary" is only the session's original task (its first user message),
 * carried unchanged through every later compaction. Anything the agent learned
 * survives only in the files it changed (and the kept recent window, if
 * keepRecentTokens > 0).
 *
 * This is the no-summary floor for a coding agent. Plain "truncate" with
 * keepRecentTokens 0 would also drop the task itself, and the agent could no
 * longer know what it was doing; that measures nothing useful and can loop
 * until the run's dollar cap.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { cancelCompaction, compactionSucceeded } from "./_common.ts";

export const TASK_HEADER = "(Earlier conversation history was removed without a summary. The original task follows.)";

type Block = { type: string; text?: string };
type Message = { role?: string; content?: string | Block[] };

/** Text of the first user message, or undefined. */
export function firstUserText(messages: Message[]): string | undefined {
	for (const message of messages) {
		if (message?.role !== "user") continue;
		const content = message.content;
		const text =
			typeof content === "string"
				? content
				: Array.isArray(content)
					? content.filter((b) => b.type === "text" && typeof b.text === "string").map((b) => b.text).join("\n")
					: "";
		if (text.trim()) return text.trim();
	}
	return undefined;
}

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } =
			event.preparation;
		try {
			let summary: string;
			if (previousSummary) {
				if (!previousSummary.startsWith(TASK_HEADER)) throw new Error("previous summary was not written by truncate-task");
				summary = previousSummary; // the task, unchanged
			} else {
				const task = firstUserText([...(messagesToSummarize as Message[]), ...(turnPrefixMessages as Message[])]);
				if (!task) throw new Error("no user message to carry as the task");
				summary = `${TASK_HEADER}\n\n${task}`;
			}
			compactionSucceeded();
			return { compaction: { summary, firstKeptEntryId, tokensBefore, details: { strategy: "truncate-task" } } };
		} catch (error) {
			return cancelCompaction(ctx, "truncate-task", error);
		}
	});
}
