/**
 * Strategy "cross-model": Pi's own built-in summarizer (same prompts, same
 * split-turn and iterative-update logic, same file tracking) but run on a
 * DIFFERENT model than the agent, set by PI_COMPACTOR_MODEL=provider/modelId.
 *
 * This isolates "which model writes the summary" from "how the summary is
 * written": compare it with the no-extension pi-default strategy.
 *
 *   PI_COMPACTOR_MODEL=openrouter/google/gemini-2.5-flash pi -ne -e ./cross-model.ts
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { compact } from "@earendil-works/pi-coding-agent";
import { resolveCompactorModel, routingHeaders } from "./_common.ts";

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		try {
			const model = resolveCompactorModel(ctx, true);
			const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
			if (!auth.ok) throw new Error(`no credentials for ${model.provider}: ${auth.error}`);
			const result = await compact(
				event.preparation,
				model,
				auth.apiKey,
				{ ...(auth.headers ?? {}), ...(routingHeaders() ?? {}) }, // gateway runs need the bridge's headers
				event.customInstructions,
				event.signal,
				undefined, // thinking level: provider default
				undefined, // stream function: Pi default
				auth.env,
			);
			return { compaction: { ...result, details: { ...(result.details as object), strategy: "cross-model", compactorModel: `${model.provider}/${model.id}` } } };
		} catch (error) {
			ctx.ui.notify(`cross-model compaction failed: ${error instanceof Error ? error.message : String(error)}`, "error");
			return { cancel: true };
		}
	});
}
