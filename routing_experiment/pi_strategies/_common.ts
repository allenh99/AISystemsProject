/**
 * Shared helpers for the compaction-strategy extensions in this folder.
 *
 * Policy for every strategy here: if the strategy cannot run as specified, it
 * CANCELS compaction instead of silently falling back to Pi's default. A
 * silent fallback would mislabel the result in a strategy comparison.
 *
 * Under the routing gateway (ROUTING_RUN_ID set), load the compaction bridge
 * (pi-compaction.ts) BEFORE the strategy: the strategy's own summary call must
 * carry the bridge's acknowledged compaction headers, or the gateway rejects it.
 */

import { randomUUID } from "node:crypto";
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

/** Headers for a strategy's own summary call: the bridge's under the gateway, none otherwise. */
export function routingHeaders(): Record<string, string> | undefined {
	if (!process.env.ROUTING_RUN_ID) return undefined;
	const bridge = (globalThis as Record<symbol, unknown>)[Symbol.for("routing_experiment.compactionBridge")] as
		| { compactionHeaders(): Record<string, string> }
		| undefined;
	if (!bridge) throw new Error("gateway run without the compaction bridge loaded before this strategy");
	return bridge.compactionHeaders();
}

/**
 * Pi 1.6.0's SUMMARIZATION_SYSTEM_PROMPT (core/compaction/utils.js), copied so
 * every strategy's summary call matches Pi's default except for the
 * instructions. Without it, DeepSeek v4.1 Flash spent the whole 8,192-token
 * output limit reasoning about the transcript and never wrote a summary.
 */
export const SUMMARIZATION_SYSTEM_PROMPT = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.`;

/**
 * One summary call. Rejects anything but a normal finish: a summary cut off at
 * maxTokens ("length"), an error, or an abort would otherwise be persisted as
 * if it were complete.
 */
export async function summarize(ctx: ExtensionContext, signal: AbortSignal | undefined, text: string) {
	const model = resolveCompactorModel(ctx, false);
	const headers = routingHeaders();
	const response = await ctx.modelRegistry.complete(
		model,
		{ systemPrompt: SUMMARIZATION_SYSTEM_PROMPT, messages: [{ role: "user", content: [{ type: "text", text }], timestamp: Date.now() }] },
		{
			maxTokens: envInt("PI_SUMMARY_MAX_TOKENS", 8192),
			signal,
			cacheRetention: "none",
			sessionId: randomUUID(),
			...(headers ? { headers } : {}),
		},
	);
	if (response.stopReason !== "stop") throw new Error(`summary call ended with stopReason=${response.stopReason}`);
	const summary = responseText(response);
	if (!summary) throw new Error("summarizer returned empty text");
	return { summary, usage: response.usage, compactorModel: `${model.provider}/${model.id}` };
}

let consecutiveFailures = 0;

/** A strategy succeeded: reset the failure streak. */
export function compactionSucceeded(): void {
	consecutiveFailures = 0;
}

/**
 * Cancel this compaction. Pi then reports it as failed (session_compact_failed)
 * and retries at the next threshold check, so a strategy that keeps failing
 * would pay for a summary attempt on every turn. After
 * PI_STRATEGY_MAX_FAILED_COMPACTIONS consecutive failures (default 3) the
 * agent run is aborted instead.
 */
export function cancelCompaction(ctx: ExtensionContext, strategy: string, error: unknown) {
	consecutiveFailures += 1;
	ctx.ui.notify(`${strategy} compaction failed: ${error instanceof Error ? error.message : String(error)}`, "error");
	if (consecutiveFailures >= envInt("PI_STRATEGY_MAX_FAILED_COMPACTIONS", 3)) void ctx.abort();
	return { cancel: true as const };
}
