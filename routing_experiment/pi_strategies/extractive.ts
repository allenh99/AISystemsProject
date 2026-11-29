/**
 * Strategy "extractive": NO model call. Keeps sentences that carry a state
 * signal (decision, rule, owner, status, date, amount, identifier), appended
 * to the previous summary's lines; when over budget the OLDEST lines go first.
 *
 * Ported from CompactBench's extractive baseline (compactors/extractive.py,
 * Apache-2.0) so results are comparable. Zero summarization cost; shows how far
 * pattern matching gets without understanding.
 *
 * Budget: PI_EXTRACTIVE_MAX_CHARS (default 24000 characters ~ 6k tokens).
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import { envInt } from "./_common.ts";

const SIGNAL = new RegExp(
	String.raw`\b(decid\w*|decision|final|going with|we'll use|switch\w*|replac\w*|revert\w*|` +
		String.raw`instead of|approv\w*|reject\w*|owns?|owner|taking over|handover|assign\w*|` +
		String.raw`blocked|unblocked|in review|in progress|done|reopen\w*|rule|must|never|always|` +
		String.raw`without|until|freeze|cap(ped)?|limit|at most|no more than|deadline|contract|` +
		String.raw`budget|lifted|no longer|applies|covers?|exception|carve-out|confirmed|correction)\b` +
		String.raw`|\$\d|\d{4}-\d{2}-\d{2}|\b[A-Z]{2,}-\d+\b|\bv?\d+\.\d+(\.\d+)?\b`,
	"i",
);
const SENTENCE = /(?<=[.!?])\s+|\n+/;
const MAX_LINE = 300;

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } =
			event.preparation;
		try {
			const budget = envInt("PI_EXTRACTIVE_MAX_CHARS", 24000);
			const lines = previousSummary ? previousSummary.split("\n").filter((l) => l.trim()) : [];
			const seen = new Set(lines);
			const text = serializeConversation(convertToLlm([...messagesToSummarize, ...turnPrefixMessages]));
			for (const raw of text.split(SENTENCE)) {
				// Drop serializer role prefixes such as "[User]: " but keep the content.
				const sentence = raw.replace(/^\[(User|Assistant|Assistant tool calls|Tool result)\]:\s*/, "");
				const line = sentence.split(/\s+/).join(" ").trim().slice(0, MAX_LINE);
				if (line.length < 12 || seen.has(line) || !SIGNAL.test(line)) continue;
				seen.add(line);
				lines.push(line);
			}
			let dropped = 0;
			while (lines.length && lines.join("\n").length > budget) {
				lines.shift();
				dropped++;
			}
			const summary = lines.join("\n") || "(no state-bearing sentences found)";
			return {
				compaction: {
					summary,
					firstKeptEntryId,
					tokensBefore,
					details: { strategy: "extractive", droppedLines: dropped, keptLines: lines.length },
				},
			};
		} catch (error) {
			ctx.ui.notify(`extractive compaction failed: ${error instanceof Error ? error.message : String(error)}`, "error");
			return { cancel: true };
		}
	});
}
