import test from "node:test";
import assert from "node:assert/strict";
import bridge from "./pi-compaction.ts";

// Uses Pi-shaped fake hooks and a fake fetch; no Pi installation or network.
function setup(t, responseFactory) {
  const previous = { run: process.env.ROUTING_RUN_ID, token: process.env.ROUTING_GATEWAY_TOKEN,
    url: process.env.ROUTING_GATEWAY_URL, fetch: globalThis.fetch };
  process.env.ROUTING_RUN_ID = "run-one";
  process.env.ROUTING_GATEWAY_TOKEN = "local-test-token";
  process.env.ROUTING_GATEWAY_URL = "http://127.0.0.1:8787";
  const handlers = new Map();
  const rows = [];
  let aborts = 0;
  const ctx = { hasUI: false, abort() { aborts++; }, getContextUsage() { return { tokens: 42 }; } };
  globalThis.fetch = async (url, options) => {
    assert.equal(String(url), "http://127.0.0.1:8787/events");
    assert.equal(options.headers.Authorization, "Bearer local-test-token");
    const row = JSON.parse(options.body);
    rows.push(row);
    if (responseFactory) return responseFactory(row);
    return { ok: true, async json() { return { status: "accepted", run_id: "run-one", protocol: 1 }; } };
  };
  bridge({ on(name, handler) { handlers.set(name, handler); } });
  t.after(() => {
    globalThis.fetch = previous.fetch;
    for (const [key, value] of [["ROUTING_RUN_ID", previous.run], ["ROUTING_GATEWAY_TOKEN", previous.token],
      ["ROUTING_GATEWAY_URL", previous.url]]) {
      if (value === undefined) delete process.env[key]; else process.env[key] = value;
    }
  });
  return { rows, ctx, emit: (name, event = {}) => handlers.get(name)(event, ctx), aborts: () => aborts };
}

test("start and success preserve metadata and phase headers without exposing summaries", async t => {
  const harness = setup(t);
  await harness.emit("session_start");
  await harness.emit("session_before_compact", { reason: "threshold", willRetry: false,
    preparation: { tokensBefore: 1000, messagesToSummarize: "private transcript" } });
  const during = { headers: {} };
  harness.emit("before_provider_headers", during);
  assert.equal(during.headers["X-Routing-Phase"], "compaction");
  assert.equal(during.headers["X-Routing-Compaction-Id"], harness.rows[1].compaction_id);
  await harness.emit("session_compact", { reason: "threshold", willRetry: false,
    compactionEntry: { summary: "private summary" } });
  const after = { headers: {} };
  harness.emit("before_provider_headers", after);
  assert.equal(after.headers["X-Routing-Phase"], "agent");
  assert.equal(after.headers["X-Routing-Compaction-Id"], "");
  assert.equal(harness.rows[2].estimated_tokens_after, 42);
  assert.equal(harness.rows[1].compaction_id, harness.rows[2].compaction_id);
  assert.ok(!JSON.stringify(harness.rows).includes("private"));
  assert.equal(harness.aborts(), 0);
});

test("notification is awaited and start failure cancels compaction", async t => {
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const harness = setup(t, async row => {
    if (row.event === "started") { await gate; return { ok: false }; }
    return { ok: true, async json() { return { status: "accepted", run_id: "run-one", protocol: 1 }; } };
  });
  await harness.emit("session_start");
  let settled = false;
  const started = harness.emit("session_before_compact", { reason: "manual", willRetry: false,
    preparation: { tokensBefore: 500 } }).then(value => { settled = true; return value; });
  await Promise.resolve();
  assert.equal(settled, false);
  release();
  assert.deepEqual(await started, { cancel: true });
  const request = { headers: {} };
  harness.emit("before_provider_headers", request);
  assert.equal(request.headers["X-Routing-Phase"], "invalid");
  assert.ok(harness.aborts() > 0);
});

test("failed or aborted compaction has a terminal failure and returns to agent phase", async t => {
  const harness = setup(t);
  await harness.emit("session_start");
  await harness.emit("session_before_compact", { reason: "overflow", willRetry: true,
    preparation: { tokensBefore: 1000 } });
  await harness.emit("session_compact_failed", { reason: "overflow", aborted: true,
    willRetry: true, errorMessage: "private error" });
  const request = { headers: {} };
  harness.emit("before_provider_headers", request);
  assert.equal(request.headers["X-Routing-Phase"], "agent");
  assert.equal(harness.rows.at(-1).event, "failed");
  assert.equal(harness.rows.at(-1).aborted, true);
  assert.ok(!JSON.stringify(harness.rows).includes("private error"));
});

test("failure delivering success poisons later requests", async t => {
  const harness = setup(t, async row => {
    if (row.event === "succeeded") throw new Error("network failed");
    return { ok: true, async json() { return { status: "accepted", run_id: "run-one", protocol: 1 }; } };
  });
  await harness.emit("session_start");
  await harness.emit("session_before_compact", { reason: "manual", willRetry: false,
    preparation: { tokensBefore: 1000 } });
  await harness.emit("session_compact", { reason: "manual", willRetry: false });
  const request = { headers: {} };
  harness.emit("before_provider_headers", request);
  assert.equal(request.headers["X-Routing-Phase"], "invalid");
});

test("session replacement aborts the run and orphan failure does not invent a boundary", async t => {
  const harness = setup(t);
  await harness.emit("session_start");
  await harness.emit("session_compact_failed", { reason: "manual", aborted: true });
  assert.equal(harness.rows.length, 1);
  await harness.emit("session_start");
  const request = { headers: {} };
  harness.emit("before_provider_headers", request);
  assert.equal(request.headers["X-Routing-Phase"], "invalid");
});
