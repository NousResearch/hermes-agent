/**
 * Unit tests for the reconnect scheduling and version resolution guards.
 *
 * Regression tests for the reconnect-wedge trap: startSocket() awaits
 * network I/O (fetchLatestBaileysVersion has no AbortSignal) before it
 * creates a socket, and the close handler used to re-enter it via a bare
 * `setTimeout(startSocket, ...)`. A rejection was unhandled and a stalled
 * fetch left the bridge permanently disconnected while its HTTP server
 * kept answering 503 — observed in the field as a bridge that logged
 * "Reconnecting in 3s..." once and then went silent for 27+ hours.
 *
 * These tests avoid importing bridge.js because that file starts an HTTP
 * server and Baileys socket at module load. Keep the helper module pure.
 */

import { strict as assert } from 'node:assert';

import {
  createReconnectScheduler,
  createVersionResolver,
  fetchWaWebVersionForResolver,
} from './bridge_helpers.js';

const tick = () => new Promise(resolve => setImmediate(resolve));

// -- createReconnectScheduler ---------------------------------------------

// A rejecting start function is caught and rescheduled at the retry delay;
// a subsequent success stops the retry chain.
{
  const timers = [];
  const logs = [];
  let attempts = 0;
  const startFn = async () => {
    attempts += 1;
    if (attempts === 1) throw new Error('boom');
  };

  const schedule = createReconnectScheduler(startFn, {
    retryDelayMs: 5000,
    log: line => logs.push(line),
    setTimeoutFn: (fn, ms) => timers.push({ fn, ms }),
  });

  schedule(3000);
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 3000);

  timers[0].fn();
  await tick();
  await tick();

  assert.equal(attempts, 1);
  assert.equal(logs.length, 1);
  assert.match(logs[0], /boom/);
  assert.equal(timers.length, 2, 'rejection must schedule a retry');
  assert.equal(timers[1].ms, 5000);

  timers[1].fn();
  await tick();
  await tick();

  assert.equal(attempts, 2);
  assert.equal(timers.length, 2, 'success must not schedule another attempt');
  assert.equal(logs.length, 1);
}

// A synchronous throw from the start function is contained the same way as
// an async rejection.
{
  const timers = [];
  const logs = [];
  const schedule = createReconnectScheduler(
    () => { throw new Error('sync boom'); },
    {
      retryDelayMs: 1000,
      log: line => logs.push(line),
      setTimeoutFn: (fn, ms) => timers.push({ fn, ms }),
    },
  );

  schedule(0);
  timers[0].fn();
  await tick();
  await tick();

  assert.equal(logs.length, 1);
  assert.match(logs[0], /sync boom/);
  assert.equal(timers.length, 2);
}

// -- createVersionResolver ------------------------------------------------

// A successful fetch returns and caches the version.
{
  const resolveVersion = createVersionResolver(
    async () => ({ version: [2, 3000, 99] }),
    { log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 99]);
}

// A fetch that never settles resolves within the timeout bound instead of
// pending forever; before any success there is no cache, so the resolver
// yields null (callers fall back to the Baileys default).
{
  const logs = [];
  const resolveVersion = createVersionResolver(
    () => new Promise(() => {}),
    { timeoutMs: 20, log: line => logs.push(line) },
  );
  assert.equal(await resolveVersion(), null);
  assert.equal(logs.length, 1);
}

// After one success, later failures fall back to the cached version.
{
  const logs = [];
  let calls = 0;
  const resolveVersion = createVersionResolver(
    async () => {
      calls += 1;
      if (calls === 1) return { version: [2, 3000, 42] };
      throw new Error('network down');
    },
    { timeoutMs: 20, log: line => logs.push(line) },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 42]);
  assert.deepEqual(await resolveVersion(), [2, 3000, 42]);
  assert.equal(logs.length, 1);
  assert.match(logs[0], /network down/);
}

// -- createVersionResolver: WhatsApp Web source is preferred ----------------

// Regression: fetchLatestBaileysVersion() can answer isLatest:true with a build
// WhatsApp no longer accepts, and the handshake is then closed with HTTP 405 in
// a hot reconnect loop (407 closes in 52 minutes in the field). The WhatsApp Web
// build is the version WhatsApp actually enforces, so it must be tried first —
// and it must win even when the Baileys answer looks perfectly healthy.
{
  let baileysCalls = 0;
  let waWebCalls = 0;
  const resolveVersion = createVersionResolver(
    async () => { baileysCalls += 1; return { version: [2, 3000, 100] }; },
    {
      preferFetchVersionFn: async () => { waWebCalls += 1; return { version: [2, 3000, 200] }; },
      log: () => {},
    },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 200]);
  // Both are raced, not sequenced: a serial "try one first" would add a network
  // round-trip to every reconnect.
  assert.equal(baileysCalls, 1);
  assert.equal(waWebCalls, 1);
}

// A failing preferred source falls back to Baileys instead of returning null.
{
  const logs = [];
  const resolveVersion = createVersionResolver(
    async () => ({ version: [2, 3000, 100] }),
    {
      preferFetchVersionFn: async () => { throw new Error('wa-web unavailable'); },
      log: line => logs.push(line),
    },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 100]);
  assert.equal(logs.length, 1);
  assert.match(logs[0], /whatsapp-web/);
}

// A preferred source that answers with no version field counts as a failure.
{
  const resolveVersion = createVersionResolver(
    async () => ({ version: [2, 3000, 100] }),
    { preferFetchVersionFn: async () => ({}), log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 100]);
}

// A later answer must never drag the cache backwards: if the preferred source
// regresses to an older build (CDN lag, A/B rollout), the bridge keeps the newer
// one it already connected with.
{
  let preferred = [2, 3000, 400];
  const resolveVersion = createVersionResolver(
    async () => ({ version: [2, 3000, 100] }),
    { preferFetchVersionFn: async () => ({ version: preferred }), log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 400]);
  // Every source now answers with something older: the cache holds the new one.
  preferred = [2, 3000, 200];
  assert.deepEqual(await resolveVersion(), [2, 3000, 400]);
}

// With no preferred source configured, behaviour is exactly as before.
{
  const resolveVersion = createVersionResolver(
    async () => ({ version: [2, 3000, 100] }),
    { log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 100]);
}

// Both sources down and nothing cached: null, so callers fall back to the
// library default rather than connecting with a version nobody vouched for.
{
  const resolveVersion = createVersionResolver(
    async () => { throw new Error('a'); },
    {
      preferFetchVersionFn: async () => { throw new Error('b'); },
      timeoutMs: 20,
      log: () => {},
    },
  );
  assert.equal(await resolveVersion(), null);
}

// -- fetchWaWebVersionForResolver ------------------------------------------

// A Baileys build without the export must not break module linking: the wrapper
// returns null and the resolver degrades to the single-source path.
{
  assert.equal(fetchWaWebVersionForResolver({}), null);
  assert.equal(fetchWaWebVersionForResolver(null), null);
  assert.equal(fetchWaWebVersionForResolver({ fetchLatestWaWebVersion: 'not a fn' }), null);

  const fn = async () => ({ version: [2, 3000, 7] });
  assert.equal(fetchWaWebVersionForResolver({ fetchLatestWaWebVersion: fn }), fn);
  assert.equal(fetchWaWebVersionForResolver({ default: { fetchLatestWaWebVersion: fn } }), fn);
}

console.log('bridge.reconnect.test.mjs: all assertions passed');
