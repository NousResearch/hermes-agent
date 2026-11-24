/**
 * Tests for reply_intro.js — the once-per-conversation "Pahri is away" note.
 * Run: node reply_intro.test.mjs
 */

import assert from 'node:assert/strict';
import { createReplyIntro } from './reply_intro.js';

let pass = 0;
let fail = 0;
function t(name, fn) {
  try {
    fn();
    pass += 1;
    console.log(`  ✓ ${name}`);
  } catch (err) {
    fail += 1;
    console.log(`  ✗ ${name} — ${err.message}`);
  }
}

let clock = 1_000_000;
const now = () => clock;
const H = 60 * 60 * 1000;

t('a fresh chat has not been introduced', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), false);
});

t('markPending alone does not count as introduced (send may still fail)', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('a@s.whatsapp.net');
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), false);
  assert.equal(ri.pendingCount(), 1);
});

t('confirmDelivered promotes a pending intro', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('a@s.whatsapp.net');
  assert.equal(ri.confirmDelivered('a@s.whatsapp.net'), true);
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), true);
  assert.equal(ri.pendingCount(), 0);
  assert.equal(ri.introducedCount(), 1);
});

t('confirmDelivered without a pending intro is a no-op', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  assert.equal(ri.confirmDelivered('a@s.whatsapp.net'), false);
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), false);
});

t('a failed send leaves the intro pending, so the next turn asks again', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('a@s.whatsapp.net');
  // send failed -> confirmDelivered never called
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), false);
  ri.markPending('a@s.whatsapp.net');
  ri.confirmDelivered('a@s.whatsapp.net');
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), true);
});

t('the intro is per chat', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('a@s.whatsapp.net');
  ri.confirmDelivered('a@s.whatsapp.net');
  assert.equal(ri.hasIntroduced('b@s.whatsapp.net'), false);
});

t('the TTL forgets the intro so a later conversation gets it again', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now, ttlMs: 6 * H });
  ri.markPending('a@s.whatsapp.net');
  ri.confirmDelivered('a@s.whatsapp.net');
  clock += 6 * H - 1;
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), true);
  clock += 2;
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), false);
});

t('a device-suffixed id maps to the same chat', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('209572929269985:21@lid');
  ri.confirmDelivered('209572929269985:21@lid');
  assert.equal(ri.hasIntroduced('209572929269985@lid'), true);
});

t('reset() forgets one chat', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('a@s.whatsapp.net');
  ri.confirmDelivered('a@s.whatsapp.net');
  ri.reset('a@s.whatsapp.net');
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), false);
});

t('reset() with no argument clears everything', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('a@s.whatsapp.net');
  ri.confirmDelivered('a@s.whatsapp.net');
  ri.markPending('b@s.whatsapp.net');
  ri.reset();
  assert.equal(ri.hasIntroduced('a@s.whatsapp.net'), false);
  assert.equal(ri.introducedCount(), 0);
  assert.equal(ri.pendingCount(), 0);
});

t('empty / nullish chat ids are safe no-ops', () => {
  clock = 1_000_000;
  const ri = createReplyIntro({ now });
  ri.markPending('');
  ri.markPending(undefined);
  assert.equal(ri.confirmDelivered(''), false);
  assert.equal(ri.hasIntroduced(''), false);
  assert.equal(ri.pendingCount(), 0);
});

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail === 0 ? 0 : 1);
