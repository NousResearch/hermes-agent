/**
 * Unit tests for the owner-presence tracker and its wake-trigger helper.
 * Run: node owner_presence.test.mjs
 */

import assert from 'assert';
import { mkdtempSync, rmSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import path from 'path';

import {
  createOwnerPresence,
  isWakeTrigger,
  parseIdleMinutes,
  parseWakeTriggers,
  receiptStamp,
  DEFAULT_IDLE_MINUTES,
  DEFAULT_WAKE_TRIGGERS,
} from './owner_presence.js';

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

console.log('owner_presence.js');

// ---- parsers ----------------------------------------------------------------

test('parseIdleMinutes accepts a positive integer', () => {
  assert.strictEqual(parseIdleMinutes('45'), 45);
});

test('parseIdleMinutes falls back on junk, zero and negatives', () => {
  for (const bad of ['abc', '', '0', '-5', undefined, null]) {
    assert.strictEqual(parseIdleMinutes(bad), DEFAULT_IDLE_MINUTES);
  }
});

test('parseWakeTriggers splits, trims and falls back on empty', () => {
  assert.deepStrictEqual(parseWakeTriggers('!, .,#'), ['!', '.', '#']);
  assert.deepStrictEqual(parseWakeTriggers(''), DEFAULT_WAKE_TRIGGERS);
  assert.deepStrictEqual(parseWakeTriggers('   '), DEFAULT_WAKE_TRIGGERS);
});

// ---- receiptStamp -----------------------------------------------------------

test('receiptStamp unwraps a Long-like object', () => {
  assert.strictEqual(receiptStamp({ toNumber: () => 1700000000000 }), 1700000000000);
});

test('receiptStamp rejects zero, null and junk', () => {
  assert.strictEqual(receiptStamp(0), 0);
  assert.strictEqual(receiptStamp(null), 0);
  assert.strictEqual(receiptStamp(undefined), 0);
  assert.strictEqual(receiptStamp('nope'), 0);
  assert.strictEqual(receiptStamp({ toNumber: () => 0 }), 0);
});

// ---- isWakeTrigger ----------------------------------------------------------

test('wake prefixes address the assistant', () => {
  assert.strictEqual(isWakeTrigger('!halo'), true);
  assert.strictEqual(isWakeTrigger('.rangkum ini dong'), true);
});

test('@jarvis, jarvis, and command prefixes count as a wake call', () => {
  assert.strictEqual(isWakeTrigger('@jarvis bantuin'), true);
  assert.strictEqual(isWakeTrigger('!halo'), true);
  assert.strictEqual(isWakeTrigger('/start'), true);
  // Bare "jarvis" also counts as a wake call now
  assert.strictEqual(isWakeTrigger('eh jarvis bantuin'), true);
  assert.strictEqual(isWakeTrigger('jarvis tolong dong'), true);
  // Other words without jarvis or prefix do NOT wake
  assert.strictEqual(isWakeTrigger('asisten, ini maksudnya apa?'), false);
  assert.strictEqual(isWakeTrigger('halo semuanya'), false);
});

test('tagging another user (incl. the owner LID) does not wake', () => {
  // Regression: in companion-device mode the bot's LID IS the owner's LID, so
  // "any @mention" made the assistant answer when someone tagged Pahri.
  assert.strictEqual(isWakeTrigger('@99179921686567 cuy'), false);
  assert.strictEqual(isWakeTrigger('@99179921686567 kirim mass'), false);
  assert.strictEqual(isWakeTrigger('@12919379099705 @99179921686567 ready teu akustikan ayn?'), false);
  assert.strictEqual(isWakeTrigger('@Deniar ready?'), false);
});

test('ordinary conversation does not wake the assistant', () => {
  assert.strictEqual(isWakeTrigger('lu di mana bro'), false);
  assert.strictEqual(isWakeTrigger('wkwk anjg sakit banget'), false);
  assert.strictEqual(isWakeTrigger(''), false);
  // Bare punctuation / dots / ellipsis / nyimak must never trigger wake
  assert.strictEqual(isWakeTrigger('.'), false);
  assert.strictEqual(isWakeTrigger('..'), false);
  assert.strictEqual(isWakeTrigger('...'), false);
  assert.strictEqual(isWakeTrigger('. '), false);
  assert.strictEqual(isWakeTrigger('!'), false);
  assert.strictEqual(isWakeTrigger('?'), false);
  assert.strictEqual(isWakeTrigger('???'), false);
  assert.strictEqual(isWakeTrigger('...kenapa ya'), false);
  assert.strictEqual(isWakeTrigger('..tapi kan'), false);
});

test('wake triggers are configurable', () => {
  assert.strictEqual(isWakeTrigger('#halo', ['#']), true);
  assert.strictEqual(isWakeTrigger('!halo', ['#']), false);
});

// ---- presence lifecycle -----------------------------------------------------

test('a fresh tracker with no state assumes the owner is present', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'presence-'));
  try {
    const p = createOwnerPresence({ statePath: path.join(dir, 'p.json'), idleMinutes: 30 });
    const snap = p.snapshot();
    // Safe default: "no data" must NOT open the gate, or boot would spam
    // everyone with the away message while the owner holds his phone.
    assert.strictEqual(snap.online, true);
    assert.strictEqual(snap.idleMinutes, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('with no statePath the tracker still assumes present', () => {
  const p = createOwnerPresence({ idleMinutes: 30 });
  assert.strictEqual(p.snapshot().online, true);
});

test('activity flips the tracker online, then offline past the threshold', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'presence-'));
  try {
    const t0 = 1_700_000_000_000;
    let clock = t0;
    const p = createOwnerPresence({
      statePath: path.join(dir, 'p.json'), idleMinutes: 30, now: () => clock,
    });
    p.mark('test');
    assert.strictEqual(p.snapshot().online, true);

    clock = t0 + 29 * 60_000;
    assert.strictEqual(p.snapshot().online, true, 'still inside the window');

    clock = t0 + 30 * 60_000;
    assert.strictEqual(p.snapshot().online, false, 'threshold is exclusive');
    assert.strictEqual(p.snapshot().idleMinutes, 30);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('state survives a restart via the state file', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'presence-'));
  try {
    const t0 = 1_700_000_000_000;
    const statePath = path.join(dir, 'p.json');
    const first = createOwnerPresence({ statePath, idleMinutes: 30, now: () => t0 });
    first.mark('test');

    // A new process, 10 minutes later.
    const second = createOwnerPresence({
      statePath, idleMinutes: 30, now: () => t0 + 10 * 60_000,
    });
    const snap = second.snapshot();
    assert.strictEqual(snap.online, true);
    assert.strictEqual(snap.idleMinutes, 10);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a corrupt state file falls back to the safe present default', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'presence-'));
  try {
    const statePath = path.join(dir, 'p.json');
    writeFileSync(statePath, '{not json', 'utf8');
    const p = createOwnerPresence({ statePath, idleMinutes: 30 });
    assert.strictEqual(p.snapshot().online, true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('an existing stale state file still reports offline', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'presence-'));
  try {
    const t0 = 1_700_000_000_000;
    const statePath = path.join(dir, 'p.json');
    writeFileSync(statePath, JSON.stringify({ lastActivity: t0 }), 'utf8');
    const p = createOwnerPresence({ statePath, idleMinutes: 30, now: () => t0 + 90 * 60_000 });
    const snap = p.snapshot();
    assert.strictEqual(snap.online, false);
    assert.strictEqual(snap.idleMinutes, 90);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('mark with an old timestamp does not move lastActivity forward', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'presence-'));
  try {
    const t0 = 1_700_000_000_000;
    const statePath = path.join(dir, 'p.json');
    const p = createOwnerPresence({ statePath, idleMinutes: 30, now: () => t0 + 60 * 60_000 });
    p.mark('recent', t0 + 60 * 60_000);
    // Mark with an older timestamp (e.g. from historical receipt or backlog message)
    p.mark('old-event', t0 + 10 * 60_000);
    assert.strictEqual(p.snapshot().lastActivity, t0 + 60 * 60_000);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

console.log(`\n✅ owner_presence: ${passed} assertions passed.`);
