/**
 * Shared helpers for the compaction-strategy extensions in this folder.
 *
 * Policy for every strategy here: if the strategy cannot run as specified, it
 * CANCELS compaction instead of silently falling back to Pi's default. A
 * silent fallback would mislabel the result in a strategy comparison.
 */

import type { ExtensionContext } from "@earendil-works/pi-coding-agent";

/** Resolve PI_COMPACTOR_MODEL ("provider/modelId") or fall back to the session model. */
export function resolveCompactorModel(ctx: ExtensionContext, required: boolean) {
	const spec = process.env.PI_COMPACTOR_MODEL?.trim();
	if (!spec) {
		if (required) throw new Error("PI_COMPACTOR_MODEL must be set to provider/modelId");
		if (!ctx.model) throw new Error("no active session model to summarize with");
		return ctx.model;
	}
	const slash = spec.indexOf("/");
	if (slash <= 0 || slash === spec.length - 1) {
		throw new Error(`PI_COMPACTOR_MODEL must look like provider/modelId, got: ${spec}`);
	}
	// Only the first slash separates the provider; OpenRouter model IDs contain slashes.
	const provider = spec.slice(0, slash);
	const modelId = spec.slice(slash + 1);
	const model = ctx.modelRegistry.find(provider, modelId);
	if (!model) throw new Error(`compactor model not found in Pi's registry: ${spec}`);
	return model;
}

/** Concatenate the text blocks of an assistant response. */
export function responseText(response: { content: Array<{ type: string; text?: string }> }): string {
	return response.content
		.filter((block) => block.type === "text" && typeof block.text === "string")
		.map((block) => block.text as string)
		.join("\n")
		.trim();
}

/** Positive integer from an environment variable, with a default. */
export function envInt(name: string, fallback: number): number {
	const raw = process.env[name];
	if (raw === undefined || raw.trim() === "") return fallback;
	const value = Number(raw);
	if (!Number.isSafeInteger(value) || value <= 0) throw new Error(`${name} must be a positive integer`);
	return value;
}
