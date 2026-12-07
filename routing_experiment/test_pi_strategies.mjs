// node --experimental-strip-types --test routing_experiment/test_pi_strategies.mjs
// Pi-shaped fakes only: no Pi installation, no network.
import test from "node:test";
import assert from "node:assert/strict";
import bridge from "./pi-compaction.ts";
import { SUMMARIZATION_SYSTEM_PROMPT, cancelCompaction, compactionSucceeded, routingHeaders, summarize } from "./pi_strategies/_common.ts";
import truncateTask, { TASK_HEADER, firstUserText } from "./pi_strategies/truncate-task.ts";

const KEY = Symbol.for("routing_experiment.compactionBridge");

function withEnv(t, values) {
  const previous = Object.fromEntries(Object.keys(values).map(k => [k, process.env[k]]));
  for (const [k, v] of Object.entries(values)) { if (v === undefined) delete process.env[k]; else process.env[k] = v; }
  t.after(() => { for (const [k, v] of Object.entries(previous)) { if (v === undefined) delete process.env[k]; else process.env[k] = v; } });
}

function startBridge(t) {
  withEnv(t, { ROUTING_RUN_ID: "run-one", ROUTING_GATEWAY_TOKEN: "tok", ROUTING_GATEWAY_URL: "http://127.0.0.1:8787" });
  const fetch = globalThis.fetch;
  globalThis.fetch = async () => ({ ok: true, async json() { return { status: "accepted", run_id: "run-one", protocol: 1 }; } });
  t.after(() => { globalThis.fetch = fetch; delete globalThis[KEY]; });
  const handlers = new Map();
  const ctx = { hasUI: false, abort() {}, getContextUsage() { return { tokens: 1 }; } };
  bridge({ on(name, handler) { handlers.set(name, handler); } });
  return { emit: (name, event = {}) => handlers.get(name)(event, ctx) };
}

function fakeCtx(response, calls = []) {
  let aborts = 0;
  return {
    calls, aborts: () => aborts,
    ctx: {
      model: { provider: "openrouter", id: "m" },
      modelRegistry: { find() { return undefined; }, async complete(model, context, options) { calls.push({ ...options, context }); return response; } },
      ui: { notify() {} },
      abort() { aborts++; },
    },
  };
}

test("strategy summary calls carry the bridge's compaction headers only while a compaction is open", async t => {
  const b = startBridge(t);
  await b.emit("session_start");
  assert.throws(() => routingHeaders(), /no acknowledged compaction/);
  await b.emit("session_before_compact", { reason: "threshold", willRetry: false, preparation: { tokensBefore: 10 } });
  const { ctx, calls } = fakeCtx({ stopReason: "stop", content: [{ type: "text", text: "summary" }], usage: { input: 1 } });
  const result = await summarize(ctx, undefined, "text");
  assert.equal(result.summary, "summary");
  assert.equal(calls[0].headers["X-Routing-Phase"], "compaction");
  assert.equal(calls[0].headers["X-Routing-Run-Id"], "run-one");
  assert.ok(calls[0].headers["X-Routing-Compaction-Id"]);
  assert.equal(calls[0].cacheRetention, "none");
  assert.equal(calls[0].context.systemPrompt, SUMMARIZATION_SYSTEM_PROMPT);
  await b.emit("session_compact", { reason: "threshold", willRetry: false });
  assert.throws(() => routingHeaders(), /no acknowledged compaction/);
});

test("gateway run without the bridge fails instead of sending an untagged call", async t => {
  withEnv(t, { ROUTING_RUN_ID: "run-one" });
  delete globalThis[KEY];
  const { ctx, calls } = fakeCtx({ stopReason: "stop", content: [{ type: "text", text: "x" }] });
  await assert.rejects(summarize(ctx, undefined, "text"), /bridge/);
  assert.equal(calls.length, 0);
});

test("no gateway: no routing headers are added", async t => {
  withEnv(t, { ROUTING_RUN_ID: undefined });
  const { ctx, calls } = fakeCtx({ stopReason: "stop", content: [{ type: "text", text: "x" }] });
  await summarize(ctx, undefined, "text");
  assert.equal(calls[0].headers, undefined);
});

test("summaries that did not finish normally are rejected", async t => {
  withEnv(t, { ROUTING_RUN_ID: undefined });
  for (const stopReason of ["length", "error", "aborted"]) {
    const { ctx } = fakeCtx({ stopReason, content: [{ type: "text", text: "partial" }] });
    await assert.rejects(summarize(ctx, undefined, "text"), new RegExp(stopReason));
  }
  const { ctx } = fakeCtx({ stopReason: "stop", content: [] });
  await assert.rejects(summarize(ctx, undefined, "text"), /empty/);
});

test("consecutive failed compactions abort the run; a success resets the streak", async t => {
  withEnv(t, { PI_STRATEGY_MAX_FAILED_COMPACTIONS: "3" });
  compactionSucceeded();
  const { ctx, aborts } = fakeCtx({});
  assert.deepEqual(cancelCompaction(ctx, "s", new Error("e")), { cancel: true });
  cancelCompaction(ctx, "s", new Error("e"));
  compactionSucceeded();
  cancelCompaction(ctx, "s", new Error("e"));
  cancelCompaction(ctx, "s", new Error("e"));
  assert.equal(aborts(), 0);
  cancelCompaction(ctx, "s", new Error("e"));
  assert.equal(aborts(), 1);
  compactionSucceeded();
});

test("truncate-task carries the first user message, unchanged across compactions, with no model call", async () => {
  const handlers = new Map();
  truncateTask({ on(name, handler) { handlers.set(name, handler); } });
  const { ctx, calls } = fakeCtx({});
  const first = await handlers.get("session_before_compact")({ preparation: {
    messagesToSummarize: [{ role: "user", content: [{ type: "text", text: "Fix issue 42" }] }, { role: "assistant", content: [] }],
    turnPrefixMessages: [], tokensBefore: 900, firstKeptEntryId: "e1" } }, ctx);
  assert.equal(first.compaction.summary, `${TASK_HEADER}\n\nFix issue 42`);
  assert.equal(first.compaction.firstKeptEntryId, "e1");
  const second = await handlers.get("session_before_compact")({ preparation: {
    messagesToSummarize: [{ role: "user", content: "something later" }], turnPrefixMessages: [],
    tokensBefore: 800, firstKeptEntryId: "e9", previousSummary: first.compaction.summary } }, ctx);
  assert.equal(second.compaction.summary, first.compaction.summary);
  assert.equal(calls.length, 0);
  const foreign = await handlers.get("session_before_compact")({ preparation: {
    messagesToSummarize: [], turnPrefixMessages: [], previousSummary: "a prose summary" } }, ctx);
  assert.deepEqual(foreign, { cancel: true });
  compactionSucceeded();
  assert.equal(firstUserText([{ role: "assistant", content: "x" }, { role: "user", content: "  task  " }]), "task");
});
