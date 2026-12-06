/** Observe Pi compaction without replacing the summary or changing the prompt. */
import { randomUUID } from "node:crypto";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";

export default function compactionBridge(pi: ExtensionAPI) {
  const runId = process.env.ROUTING_RUN_ID;
  const token = process.env.ROUTING_GATEWAY_TOKEN;
  const base = new URL(process.env.ROUTING_GATEWAY_URL ?? "http://127.0.0.1:8787");
  if (!runId || !token) throw new Error("Set ROUTING_RUN_ID and ROUTING_GATEWAY_TOKEN");
  if (base.protocol !== "http:" || base.hostname !== "127.0.0.1" || base.pathname !== "/" || base.username || base.password || base.search || base.hash) {
    throw new Error("ROUTING_GATEWAY_URL must be a localhost gateway origin");
  }
  const bridgeId = randomUUID();
  let ready = false;
  let poisoned = false;
  let active: { id: string; reason: string } | undefined;

  function fail(ctx: ExtensionContext) {
    poisoned = true;
    // Errors in notification hooks can be swallowed by Pi. Also mark outgoing
    // headers invalid so the gateway refuses subsequent billable requests.
    void ctx.abort();
    if (ctx.hasUI) ctx.ui.notify("Routing synchronization failed. Stop this run and restart its gateway.", "error");
  }

  async function notify(event: Record<string, unknown>, ctx: ExtensionContext): Promise<boolean> {
    if (poisoned) return false;
    try {
      const response = await fetch(new URL("/events", base), {
        method: "POST",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, bridge_id: bridgeId, ...event }),
        signal: AbortSignal.timeout(10000),
      });
      if (!response.ok) throw new Error("Gateway rejected event");
      const ack = await response.json();
      if (ack.run_id !== runId || ack.protocol !== 1 || !["accepted", "duplicate"].includes(ack.status)) {
        throw new Error("Invalid gateway acknowledgement");
      }
      return true;
    } catch {
      fail(ctx);
      return false;
    }
  }

  pi.on("session_start", async (_event, ctx) => {
    // Reload/new/fork/resume must use a fresh experiment run; do not hide a
    // session replacement inside the existing run's cache measurements.
    if (ready) { fail(ctx); return; }
    ready = await notify({ event: "bridge_ready" }, ctx);
  });

  function routingHeaders(): Record<string, string> {
    return {
      "X-Routing-Run-Id": runId!,
      "X-Routing-Bridge-Id": bridgeId,
      "X-Routing-Phase": !ready || poisoned ? "invalid" : active ? "compaction" : "agent",
      "X-Routing-Compaction-Id": active?.id ?? "",
    };
  }

  pi.on("before_provider_headers", (event, ctx) => {
    if (!ready || poisoned) void ctx.abort();
    Object.assign(event.headers, routingHeaders());
  });

  // Compaction strategies in pi_strategies/ make their own summary call with
  // modelRegistry.complete(), which bypasses before_provider_headers. They get
  // the acknowledged compaction headers here instead. Only valid while this
  // bridge has an acknowledged compaction open, so a strategy loaded before the
  // bridge (or called outside a compaction) fails instead of posing as an agent call.
  (globalThis as Record<symbol, unknown>)[Symbol.for("routing_experiment.compactionBridge")] = {
    compactionHeaders(): Record<string, string> {
      if (!ready || poisoned || !active) throw new Error("no acknowledged compaction is open");
      return routingHeaders();
    },
  };

  pi.on("session_before_compact", async (event, ctx) => {
    if (!ready || poisoned || active) { fail(ctx); return { cancel: true }; }
    const attempt = { id: randomUUID(), reason: event.reason };
    const data: Record<string, unknown> = { event: "started", compaction_id: attempt.id,
      reason: attempt.reason, will_retry: event.willRetry };
    if (Number.isInteger(event.preparation.tokensBefore)) data.tokens_before = event.preparation.tokensBefore;
    if (!await notify(data, ctx)) return { cancel: true };
    active = attempt;
  });

  pi.on("session_compact", async (event, ctx) => {
    if (!active) { fail(ctx); return; }
    const data: Record<string, unknown> = { event: "succeeded", compaction_id: active.id,
      reason: event.reason, will_retry: event.willRetry };
    // getContextUsage is an estimate, not the next provider's measured input.
    const tokens = ctx.getContextUsage()?.tokens;
    if (tokens != null && Number.isInteger(tokens) && tokens >= 0) data.estimated_tokens_after = tokens;
    if (await notify(data, ctx)) active = undefined;
  });

  pi.on("session_compact_failed", async (event, ctx) => {
    // Pi can report a failed attempt without invoking before_compact. There
    // was no observed summary phase to end and no successful routing boundary.
    if (!active) return;
    if (await notify({ event: "failed", compaction_id: active.id, reason: event.reason,
      will_retry: event.willRetry, aborted: event.aborted }, ctx)) active = undefined;
  });
}
