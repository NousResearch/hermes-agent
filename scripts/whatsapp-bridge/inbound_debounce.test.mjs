/**
 * Unit tests for the inbound debounce.
 * Run: node inbound_debounce.test.mjs
 */

import assert from 'assert';

import { createInboundDebounce, mergeInboundEvents } from './inbound_debounce.js';

let passed = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`  ✓ ${name}`);
    passed++;
  } catch (err) {
    console.error(`  ✗ ${name}\n    ${err.message}`);
    process.exitCode = 1;
  }
}

/** Controllable clock + timer harness. */
function harness() {
  let t = 0;
  const timers = [];
  const fired = [];
  const setTimer = (fn, ms) => { const id = { fn, at: t + ms, done: false }; timers.push(id); return id; };
  const clearTimer = (id) => { if (id) id.done = true; };
  const now = () => t;
  const advance = (ms) => {
    t += ms;
    for (const timer of timers) {
      if (!timer.done && timer.at <= t) { timer.done = true; timer.fn(); }
    }
  };
  return { now, setTimer, clearTimer, advance, fired, get time() { return t; } };
}

console.log('inbound_debounce.js');

// ---- mergeInboundEvents -----------------------------------------------------

test('merging joins bodies with newlines and keeps the first anchor', () => {
  const merged = mergeInboundEvents([
    { body: 'mas', messageId: 'a' },
    { body: 'cok', messageId: 'b' },
    { body: 'gw ketiduran', messageId: 'c' },
  ]);
  assert.strictEqual(merged.body, 'mas\ncok\ngw ketiduran');
  assert.strictEqual(merged.messageId, 'a', 'reply anchor = first message');
  assert.deepStrictEqual(merged.messageIds, ['a', 'b', 'c']);
  assert.strictEqual(merged.debouncedCount, 3);
});

test('merging concatenates media and flags hasMedia', () => {
  const merged = mergeInboundEvents([
    { body: '', hasMedia: false, mediaUrls: [] },
    { body: 'look', hasMedia: true, mediaUrls: ['u1'], mediaType: 'image' },
  ]);
  assert.deepStrictEqual(merged.mediaUrls, ['u1']);
  assert.strictEqual(merged.hasMedia, true);
  assert.strictEqual(merged.mediaType, 'image');
});

test('merging a single event is a copy, not the original', () => {
  const one = { body: 'hi', messageId: 'x' };
  const merged = mergeInboundEvents([one]);
  assert.strictEqual(merged.body, 'hi');
  assert.notStrictEqual(merged, one);
});

test('merging nothing yields null', () => {
  assert.strictEqual(mergeInboundEvents([]), null);
});

test('blank bodies are dropped when merging', () => {
  const merged = mergeInboundEvents([{ body: 'a' }, { body: '   ' }, { body: 'b' }]);
  assert.strictEqual(merged.body, 'a\nb');
});

// ---- createInboundDebounce --------------------------------------------------

test('a burst is held and released once after the delay', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (key, items, merged) => released.push({ key, n: items.length, body: merged.body }),
  });

  for (const body of ['mas', 'cok', 'gw ketiduran', 'gimana', 'maaffff']) {
    d.hold('iqbal', { event: { body } });
  }
  assert.strictEqual(released.length, 0, 'nothing released while within the window');
  assert.strictEqual(d.heldCount(), 5);

  h.advance(300000);
  assert.strictEqual(released.length, 1, 'exactly one release for the burst');
  assert.strictEqual(released[0].n, 5);
  assert.strictEqual(released[0].body, 'mas\ncok\ngw ketiduran\ngimana\nmaaffff');
});

test('the delay is fixed from the FIRST message, not reset by later ones', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push({ waited: h.time, body: merged.body }),
  });

  d.hold('a', { event: { body: 'one' } });
  h.advance(240000);           // 4 min later
  d.hold('a', { event: { body: 'two' } });  // late arrival must NOT extend the clock
  h.advance(60000);            // 5 min after the FIRST message

  assert.strictEqual(released.length, 1, 'released at the first-message deadline');
  assert.strictEqual(released[0].body, 'one\ntwo');
});

test('a continuous typist is answered periodically, never starved', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items) => released.push(items.length),
  });
  // Someone typing one message a minute for 20 minutes straight.
  for (let i = 0; i < 20; i++) {
    d.hold('spammer', { event: { body: `line ${i}` } });
    h.advance(60000);
  }
  // Fixed delay from the first message of each burst: they get an answer every
  // 5 minutes rather than waiting forever for a silence that never comes.
  assert.strictEqual(released.length, 4, 'answered at the 5/10/15/20-minute marks');
  assert.deepStrictEqual(released, [5, 5, 5, 5], 'each answer covers the window');
  assert.strictEqual(d.heldCount(), 0, 'the last burst was released too');
});

test('separate chats never merge', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (key, items, merged) => released.push({ key, body: merged.body }),
  });
  d.hold('alice', { event: { body: 'hi from alice' } });
  d.hold('bob', { event: { body: 'hi from bob' } });
  h.advance(300000);
  assert.strictEqual(released.length, 2);
  assert.deepStrictEqual(released.map((r) => r.key).sort(), ['alice', 'bob']);
  assert.strictEqual(released.find((r) => r.key === 'alice').body, 'hi from alice');
});

test('an immediate message bypasses the delay entirely', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(merged.body),
  });
  d.hold('a', { event: { body: '!tolong' } }, { immediate: true });
  assert.strictEqual(released.length, 1);
  assert.strictEqual(released[0], '!tolong');
  assert.strictEqual(d.heldCount(), 0);
});

test('an immediate message releases a burst already being held', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(merged.body),
  });
  d.hold('a', { event: { body: 'halo' } });
  d.hold('a', { event: { body: '!tolong' } }, { immediate: true });
  assert.strictEqual(released.length, 1, 'one combined reply, not two');
  assert.strictEqual(released[0], 'halo\n!tolong');
  // The original timer must not fire a second release.
  h.advance(600000);
  assert.strictEqual(released.length, 1, 'no duplicate release after the window');
});

test('delay 0 disables the debounce (everything is immediate)', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 0, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(merged.body),
  });
  d.hold('a', { event: { body: 'one' } });
  d.hold('a', { event: { body: 'two' } });
  assert.strictEqual(released.length, 2, 'each message released on its own');
  assert.strictEqual(d.isEnabled(), false);
});

test('flush releases a held burst on demand', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(merged.body),
  });
  d.hold('a', { event: { body: 'one' } });
  assert.strictEqual(d.flush('a'), true);
  assert.strictEqual(released[0], 'one');
  assert.strictEqual(d.flush('a'), false, 'nothing left to flush');
});

test('cancel discards a held burst without releasing it', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 1800000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(merged.body),
  });
  d.hold('a', { event: { body: 'one' } });
  assert.strictEqual(d.heldCount(), 1);
  assert.strictEqual(d.cancel('a'), true);
  assert.strictEqual(d.heldCount(), 0);
  h.advance(1800000);
  assert.strictEqual(released.length, 0, 'cancelled burst must never be released');
  assert.strictEqual(d.cancel('a'), false, 'already cancelled');
});

test('flushAll releases every chat (shutdown path)', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(k),
  });
  d.hold('a', { event: { body: 'x' } });
  d.hold('b', { event: { body: 'y' } });
  d.flushAll();
  assert.strictEqual(released.length, 2);
  assert.strictEqual(d.heldCount(), 0);
});

test('held messages survive a no-op timer tick', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(merged.body),
  });
  d.hold('a', { event: { body: 'one' } });
  h.advance(299999);
  assert.strictEqual(released.length, 0, 'not released one millisecond early');
  h.advance(1);
  assert.strictEqual(released.length, 1);
});

test('custom delayMs on hold overrides the default delay for that burst', () => {
  const h = harness();
  const released = [];
  const d = createInboundDebounce({
    delayMs: 300000, now: h.now, setTimer: h.setTimer, clearTimer: h.clearTimer,
    onFlush: (k, items, merged) => released.push(merged.body),
  });
  d.hold('fast', { event: { body: 'fastlane' } }, { delayMs: 15000 });
  h.advance(14999);
  assert.strictEqual(released.length, 0);
  h.advance(1);
  assert.strictEqual(released.length, 1);
  assert.strictEqual(released[0], 'fastlane');
});

console.log(`\n✅ inbound_debounce: ${passed} assertions passed.`);
