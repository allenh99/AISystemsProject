/**
 * Strategy "truncate": NO model call and NO summary. Older history is simply
 * dropped; only the kept recent window (keepRecentTokens) survives. This is the
 * floor every real strategy must beat, and the cheapest possible compaction.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event) => {
		const { tokensBefore, firstKeptEntryId } = event.preparation;
		return {
			compaction: {
				summary: "(Earlier conversation history was removed without a summary.)",
				firstKeptEntryId,
				tokensBefore,
				details: { strategy: "truncate" },
			},
		};
	});
}
