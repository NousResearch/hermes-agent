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
  createCloseBackoff,
  createReconnectScheduler,
  createVersionResolver,
  createVersionSelector,
  fetchWppconnectWaVersion,
  pairCloseFailure,
  parseWaVersionOverride,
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

// wppconnect tracker: the page lists several builds out of order, so the highest wins; a
// non-200 answer (a rate limit) is a failure the resolver skips, never a guessed build.
{
  const page = '<li>2.3000.1057620564-alpha</li><li>2.3000.1057625226-alpha</li><li>2.3000.1057610000</li>';
  const ok = async () => ({ ok: true, status: 200, text: async () => page });
  assert.deepEqual(await fetchWppconnectWaVersion({ fetchFn: ok }),
    { version: [2, 3000, 1057625226], isLatest: true });
  const limited = async () => ({ ok: false, status: 429, text: async () => '' });
  await assert.rejects(fetchWppconnectWaVersion({ fetchFn: limited }), /429/);
  const resolveVersion = createVersionResolver(
    [async () => { throw new Error('429'); }, async () => ({ version: [2, 3000, 1], isLatest: false }),
      () => fetchWppconnectWaVersion({ fetchFn: ok })],
    { log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 1057625226]);
}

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

// With several sources, the newest answer wins even when an older one claims
// to be latest: the Baileys GitHub file answered `isLatest: true` with a build
// WhatsApp had stopped accepting (405 on every connect) while web.whatsapp.com
// already served a newer one.
{
  const logs = [];
  const resolveVersion = createVersionResolver(
    [
      async () => ({ version: [2, 3000, 1043857760], isLatest: true }),
      async () => ({ version: [2, 3000, 1056616254], isLatest: true }),
    ],
    { timeoutMs: 20, log: line => logs.push(line) },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 1056616254]);
  assert.equal(logs.length, 1);
  assert.match(logs[0], /disagree/);
}

// An `isLatest: false` answer is the library's bundled build (what the
// fetchers return when their request fails), so it never beats a real answer
// and on its own counts as a failure.
{
  const logs = [];
  const resolveVersion = createVersionResolver(
    [
      async () => ({ version: [2, 3000, 999999999999], isLatest: false, error: new Error('HTTP 429') }),
      async () => ({ version: [2, 3000, 7], isLatest: true }),
    ],
    { timeoutMs: 20, log: line => logs.push(line) },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 7]);

  const bundledOnly = createVersionResolver(
    async () => ({ version: [2, 3000, 1], isLatest: false, error: new Error('HTTP 503') }),
    { timeoutMs: 20, log: line => logs.push(line) },
  );
  assert.equal(await bundledOnly(), null);
  assert.match(logs.at(-1), /HTTP 503/);
}

// One stalled source does not hold up the others: the answer arrives within
// the timeout bound.
{
  const resolveVersion = createVersionResolver(
    [() => new Promise(() => {}), async () => ({ version: [2, 3000, 5] })],
    { timeoutMs: 20, log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 5]);
}

// The cache keeps the newest build seen: a later round where only an older
// source answers does not step back to it.
{
  let round = 0;
  const resolveVersion = createVersionResolver(
    [
      async () => ({ version: [2, 3000, 10] }),
      async () => {
        round += 1;
        if (round === 1) return { version: [2, 3000, 20] };
        throw new Error('sw.js unreachable');
      },
    ],
    { timeoutMs: 20, log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 20]);
  assert.deepEqual(await resolveVersion(), [2, 3000, 20]);
}


// -- pairCloseFailure ------------------------------------------------------

// Pair-only reconnects only on closes a retry can fix; a refused build (405)
// and every other close fail at once with the status code in the text.
{
  for (const code of [408, 428, 503, 515]) assert.equal(pairCloseFailure(code), null);
  for (const code of [405, 403, 411, 500, undefined]) {
    const text = pairCloseFailure(code, 'Connection Failure');
    assert.match(text, new RegExp(`\\(${code ?? 'no status'} Connection Failure\\)`));
  }
}

// -- whatsapp.web_version pin ---------------------------------------------

// Unset uses automatic resolution; a pin wins and skips the lookups (it must work while every
// version host is down); a malformed pin refuses with the fix instead of connecting with a guess.
{
  let lookups = 0;
  let up = true;
  const fetchers = [async () => {
    lookups += 1;
    if (!up) throw new Error('unreachable');
    return { version: [2, 3000, 5] };
  }];
  assert.equal(parseWaVersionOverride(undefined), null);
  assert.equal(parseWaVersionOverride('  '), null);
  const automatic = createVersionSelector({ override: parseWaVersionOverride(''), fetchers, fallback: [2, 3000, 1], log: () => {} });
  assert.deepEqual(await automatic(), { version: [2, 3000, 5], source: 'automatic lookup' });
  up = false;
  assert.deepEqual(await automatic(),
    { version: [2, 3000, 5], source: 'last automatic lookup; version sources unreachable' });
  assert.equal(lookups, 2);
  const pinned = createVersionSelector({ override: parseWaVersionOverride(' 2.3000.1023456789 '), fetchers });
  assert.deepEqual(await pinned(), { version: [2, 3000, 1023456789], source: 'whatsapp.web_version in config.yaml' });
  assert.equal(lookups, 2);
  // Cold start with every source down names the bundled build it actually presents.
  const cold = createVersionSelector({ fetchers, fallback: [2, 3000, 1], log: () => {} });
  assert.deepEqual(await cold(), { version: [2, 3000, 1], source: 'Baileys built-in default; version sources unreachable' });
  assert.deepEqual(parseWaVersionOverride('2.3000.4294967295'), [2, 3000, 4294967295]);
  for (const bad of ['2.3000', '2.3000.x', '2.3000.1.4', 'latest', '٢.٣٠٠٠.١٢٣', '2.3000.4294967296']) {
    assert.throws(() => parseWaVersionOverride(bad), /whatsapp\.web_version must be three dot-separated numbers.*remove it/);
  }
}

// Pair-only keeps reconnecting through a transient upstream close (it can open next try).
{
  for (const code of [502, 504]) assert.equal(pairCloseFailure(code), null);
}

// -- createCloseBackoff ---------------------------------------------------

// Consecutive 405s back off exponentially to the cap and name the remedy from the third on;
// any other close or an open connection resets the streak.
{
  const backoff = createCloseBackoff({ baseMs: 3000, maxMs: 20000, hintAfter: 3 });
  const delays = [1, 2, 3, 4, 5].map(() => backoff.onClose(405));
  assert.deepEqual(delays.map(d => d.delayMs), [3000, 6000, 12000, 20000, 20000]);
  assert.deepEqual(delays.map(d => d.hint), [false, false, true, true, true]);
  assert.deepEqual(backoff.onClose(428), { delayMs: 3000, refused: 0, hint: false });
  assert.equal(backoff.onClose(405).delayMs, 3000);
  backoff.onOpen();
  assert.equal(backoff.onClose(405).refused, 1);
  assert.equal(backoff.onClose(515).delayMs, 1000);
}

console.log('bridge.reconnect.test.mjs: all assertions passed');
