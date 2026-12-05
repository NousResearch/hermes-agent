// Run the real sidecar and HTTP handlers on a virtual clock, with no cloud SDK traffic.
import http from "node:http";
import { once } from "node:events";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [root, scenario] = process.argv.slice(2);
const epoch = Date.UTC(2026, 0, 1);
let now = 0;
Date.now = () => epoch + now;
Object.defineProperty(globalThis, "performance", { value: { now: () => now } });
const timers = new Set();
function schedule(callback, delay, interval) {
  const timer = { callback, due: now + delay, delay, interval, unref() {} };
  timers.add(timer);
  return timer;
}
globalThis.setTimeout = (fn, ms) => schedule(fn, ms, false);
globalThis.setInterval = (fn, ms) => schedule(fn, ms, true);
globalThis.clearTimeout = (timer) => timers.delete(timer);

async function advance(ms) {
  const end = now + ms;
  for (;;) {
    const next = [...timers].sort((a, b) => a.due - b.due)[0];
    if (!next || next.due > end) break;
    now = next.due;
    if (next.interval) next.due += next.delay;
    else timers.delete(next);
    next.callback();
    await new Promise(setImmediate);
  }
  now = end;
}

let server;
const createServer = http.createServer;
http.createServer = (...args) => (server = createServer(...args));
await import(pathToFileURL(path.join(root, "index.mjs")));
if (!server.listening) await once(server, "listening");
await new Promise(setImmediate);

function post(path) {
  return new Promise((resolve, reject) => {
    const request = http.request({
      hostname: "127.0.0.1", port: server.address().port, path, method: "POST",
      headers: { "x-hermes-sidecar-token": "fixture-token" },
    }, async (response) => {
      const chunks = [];
      for await (const chunk of response) chunks.push(chunk);
      resolve({ status: response.statusCode, body: JSON.parse(Buffer.concat(chunks)) });
    });
    request.on("error", reject);
    request.end();
  });
}

async function frame(channel, value) {
  globalThis.fixtureStreams.get(channel).write(value);
  await new Promise(setImmediate);
}

async function beat(channel) {
  await frame(channel, { heartbeat: {} });
}

const report = (key, value) => console.log(JSON.stringify({ [key]: value }));
process.on("exit", () => report("elapsedMs", now));
if (scenario === "quiet-start" || scenario === "quiet-after-message") {
  if (scenario === "quiet-after-message") {
    await advance(1000);
    await frame("message", { sequence: 1, messageChanged: [{}, { direction: "outbound" }] });
  }
  report("before", (await post("/healthz")).body.stream.staleness);
  for (let n = 0; n < 120; n++) {
    await advance(30_000);
    await beat("message");
    await beat("poll");
  }
  report("after", (await post("/healthz")).body.stream.staleness);
  report("probes", globalThis.fixtureProbeCalls);
} else if (scenario === "missed" || scenario === "never" || scenario === "second-line") {
  report("probe", await post("/probe"));
  if (scenario !== "never") {
    await advance(30_000);
    await beat("message");
    if (scenario === "second-line") await beat("message2");
  }
  report("before", (await post("/healthz")).body.stream.staleness);
  report("start", now);
  // Poll heartbeats (and, for a dedicated project, beats from a second line)
  // must not keep the stalled messages subscription alive.
  for (let n = 0; n < 4; n++) {
    await advance(30_000);
    await beat("poll");
    if (scenario === "second-line") await beat("message2");
  }
  report("after", (await post("/healthz")).body.stream.staleness);
  report("probes", globalThis.fixtureProbeCalls);
} else if (scenario === "bundled-start") {
  await beat("message");
  report("after", (await post("/healthz")).body.stream.staleness);
} else {
  await advance(600_000);
  report("fallback", (await post("/healthz")).body.stream.staleness);
  await advance(100_000);
}
server.close();
