/**
 * Regression tests for the 1 Dec 2026 bridge gap fix:
 *  1. /history/fetch anchor selection (oldest default, newest opt-in)
 *  2. 405 exponential reconnect backoff
 *  3. undici content-length crash guard
 *
 * Run: node --test bridge.gapfix.test.mjs
 */

import { strict as assert } from 'node:assert';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import {
  parseHistoryFetchAnchor,
  selectHistoryAnchor,
  createBackoffPolicy,
  isToleratedNetworkError,
  decideProcessGuardAction,
} from './bridge_helpers.js';
import { createHistoryStore } from './chat_history.js';

// -- Task 1: history fetch anchor -------------------------------------------

assert.equal(parseHistoryFetchAnchor(undefined), 'oldest', 'absent anchor defaults to oldest');
assert.equal(parseHistoryFetchAnchor(null), 'oldest');
assert.equal(parseHistoryFetchAnchor(''), 'oldest');
assert.equal(parseHistoryFetchAnchor('oldest'), 'oldest');
assert.equal(parseHistoryFetchAnchor('newest'), 'newest');
assert.equal(parseHistoryFetchAnchor('NEWEST'), 'newest', 'anchor parsing is case-insensitive');
assert.equal(parseHistoryFetchAnchor(' newest '), 'newest', 'anchor parsing trims whitespace');
assert.equal(parseHistoryFetchAnchor('latest'), null, 'unknown anchor is invalid, not silently newest');
assert.equal(parseHistoryFetchAnchor(42), null);
assert.equal(parseHistoryFetchAnchor({}), null);

const rows = [
  { id: 'a', ts: 1000 },
  { id: 'b', ts: 2000 },
  { id: 'c', ts: 3000 },
];
assert.equal(selectHistoryAnchor(rows, 'oldest').id, 'a');
assert.equal(selectHistoryAnchor(rows, 'newest').id, 'c');
assert.equal(selectHistoryAnchor([], 'newest'), null, 'empty transcript has no anchor');
assert.equal(selectHistoryAnchor(null, 'oldest'), null);
assert.equal(selectHistoryAnchor(rows, 'bogus'), null, 'unknown mode yields no anchor');

assert.equal(
  selectHistoryAnchor([{ id: '', ts: 500 }, { id: 'a', ts: 1000 }], 'oldest').id,
  'a',
  'oldest anchor skips rows without a message id',
);
assert.equal(
  selectHistoryAnchor([{ id: 'a', ts: 1000 }, { id: '', ts: 9000 }], 'newest').id,
  'a',
  'newest anchor skips trailing rows without a message id',
);
assert.equal(
  selectHistoryAnchor([{ id: 'a', ts: 'bukan-angka' }, { id: 'b', ts: 2000 }], 'oldest').id,
  'b',
  'anchor skips rows without a finite timestamp',
);

// -- Task 1: store count + dedup (net-new basis for gap fill) ---------------

{
  const dir = mkdtempSync(path.join(tmpdir(), 'gapfix-hist-'));
  try {
    const h = createHistoryStore({ dir });
    assert.equal(h.count('c'), 0, 'unknown chat counts 0');
    h.append('c', { id: 'm1', ts: 1000, body: 'satu' });
    h.append('c', { id: 'm2', ts: 2000, body: 'dua' });
    assert.equal(h.count('c'), 2);
    // History-set replay of an already-stored id must not double the row.
    h.append('c', { id: 'm1', ts: 1000, body: 'satu (replay)' });
    assert.equal(h.count('c'), 2, 'replayed id replaces, never duplicates');
    const readBack = h.read('c', { limit: 10 });
    assert.equal(readBack.length, 2);
    assert.equal(readBack[0].body, 'satu (replay)', 'replay updates the stored row in place');
    h.append('c', { id: 'm3', ts: 3000, body: 'tiga' });
    assert.equal(h.count('c'), 3, 'net-new message increments the count');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

// -- Task 2: 405 exponential backoff -----------------------------------------

{
  const policy = createBackoffPolicy({ randomFn: () => 0.5 }); // jitter factor exactly 1.0
  assert.equal(policy.nextDelay(405), 5000, 'first 405 waits the base delay');
  assert.equal(policy.nextDelay(405), 10000, 'second consecutive 405 doubles');
  assert.equal(policy.nextDelay(405), 20000);
  assert.equal(policy.nextDelay(405), 40000);
  assert.equal(policy.attempts(), 4);
  policy.reset();
  assert.equal(policy.attempts(), 0, 'reset clears the attempt counter');
  assert.equal(policy.nextDelay(405), 5000, 'after reset the next 405 starts at base again');
}

{
  const policy = createBackoffPolicy({ baseMs: 5000, factor: 2, capMs: 300000, randomFn: () => 0.5 });
  let delay = 0;
  for (let i = 0; i < 20; i++) delay = policy.nextDelay(405);
  assert.equal(delay, 300000, 'backoff is capped at capMs');
}

{
  const low = createBackoffPolicy({ jitterRatio: 0.2, randomFn: () => 0 });
  assert.equal(low.nextDelay(405), 4000, 'jitter lower bound is base*(1-ratio)');
  const high = createBackoffPolicy({ jitterRatio: 0.2, randomFn: () => 1 });
  assert.equal(high.nextDelay(405), 6000, 'jitter upper bound is base*(1+ratio)');
}

{
  const policy = createBackoffPolicy({ randomFn: () => 0.5 });
  assert.equal(policy.nextDelay(515), null, 'non-405 reasons keep legacy delays');
  assert.equal(policy.nextDelay(500), null);
  assert.equal(policy.nextDelay(undefined), null);
  assert.equal(policy.attempts(), 0, 'non-405 closes do not advance the 405 counter');
}

// -- Task 3: undici crash guard ----------------------------------------------

const mismatch = Object.assign(new Error('Response body length does not match content-length header'), {
  code: 'UND_ERR_RES_CONTENT_LENGTH_MISMATCH',
  name: 'ResponseContentLengthMismatchError',
});
assert.equal(isToleratedNetworkError(mismatch), true, 'direct content-length mismatch is tolerated');

const terminated = Object.assign(new TypeError('terminated'), { cause: mismatch });
assert.equal(isToleratedNetworkError(terminated), true, 'undici terminated wrapping the mismatch is tolerated');

const deep = new Error('outer');
deep.cause = new Error('middle');
deep.cause.cause = mismatch;
assert.equal(isToleratedNetworkError(deep), true, 'cause chain is searched');

assert.equal(isToleratedNetworkError(new Error('boom')), false, 'generic errors are not tolerated');
assert.equal(isToleratedNetworkError(Object.assign(new Error('socket'), { code: 'UND_ERR_SOCKET' })), false, 'other undici codes stay fatal');
assert.equal(isToleratedNetworkError(null), false);
assert.equal(isToleratedNetworkError(undefined), false);
assert.equal(isToleratedNetworkError('UND_ERR_RES_CONTENT_LENGTH_MISMATCH'), false, 'bare strings are not errors');

assert.equal(decideProcessGuardAction(mismatch), 'tolerate');
assert.equal(decideProcessGuardAction(terminated), 'tolerate');
assert.equal(decideProcessGuardAction(new Error('boom')), 'exit', 'fatal errors still exit so gateway respawn works');
assert.equal(decideProcessGuardAction(null), 'exit');

console.log('bridge.gapfix.test.mjs: all assertions passed');
