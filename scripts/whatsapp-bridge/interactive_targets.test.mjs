import { strict as assert } from 'node:assert';
import { createInteractiveTargetTracker } from './interactive_targets.js';

let pass = 0, fail = 0;
function t(name, fn) {
  try { fn(); pass += 1; console.log(`  ✓ ${name}`); }
  catch (e) { fail += 1; console.log(`  ✗ ${name} — ${e.message}`); }
}

t('record and retrieve interactive target', () => {
  const tracker = createInteractiveTargetTracker();
  tracker.record('msg_001', {
    chatId: '120363@g.us',
    targetParticipant: '628951111222@s.whatsapp.net',
  });
  assert.equal(tracker.has('msg_001'), true);
  const entry = tracker.get('msg_001');
  assert.equal(entry.chatId, '120363@g.us');
  assert.equal(entry.targetParticipant, '628951111222@s.whatsapp.net');
  assert.equal(entry.isGroup, true);
  assert.equal(entry.consumed, false);
});

t('authorized user in group is allowed', () => {
  const tracker = createInteractiveTargetTracker();
  tracker.record('msg_002', {
    chatId: '120363@g.us',
    targetParticipant: '628951111222@s.whatsapp.net',
  });
  const res = tracker.isAllowed('msg_002', ['628951111222:1@s.whatsapp.net', '628951111222'], false);
  assert.equal(res.allowed, true);
  assert.equal(res.reason, 'authorized');
});

t('unauthorized user in group is rejected', () => {
  const tracker = createInteractiveTargetTracker();
  tracker.record('msg_003', {
    chatId: '120363@g.us',
    targetParticipant: '628951111222@s.whatsapp.net',
  });
  const res = tracker.isAllowed('msg_003', ['628959999999@s.whatsapp.net'], false);
  assert.equal(res.allowed, false);
  assert.equal(res.reason, 'unauthorized_user');
});

t('owner clicking someone else\'s interactive prompt in a group is allowed via owner_override', () => {
  const tracker = createInteractiveTargetTracker();
  tracker.record('msg_004', {
    chatId: '120363@g.us',
    targetParticipant: '628951111222@s.whatsapp.net',
  });
  const res = tracker.isAllowed('msg_004', ['6281772314507@s.whatsapp.net', '6281772314507'], true);
  assert.equal(res.allowed, true);
  assert.equal(res.reason, 'owner_override');

  // Once consumed, even owner is rejected to avoid duplicate spam
  tracker.consume('msg_004');
  const resConsumed = tracker.isAllowed('msg_004', ['6281772314507'], true);
  assert.equal(resConsumed.allowed, false);
  assert.equal(resConsumed.reason, 'already_consumed');
});

t('owner clicking their own interactive prompt in a group is allowed', () => {
  const tracker = createInteractiveTargetTracker();
  tracker.record('msg_004b', {
    chatId: '120363@g.us',
    targetParticipant: '6281772314507@s.whatsapp.net',
  });
  const res = tracker.isAllowed('msg_004b', ['6281772314507@s.whatsapp.net', '6281772314507'], true);
  assert.equal(res.allowed, true);
  assert.ok(['authorized', 'owner_override'].includes(res.reason));
});

t('anti-double: consumed interactive prompt rejects subsequent clicks', () => {
  const tracker = createInteractiveTargetTracker();
  tracker.record('msg_005', {
    chatId: '120363@g.us',
    targetParticipant: '628951111222@s.whatsapp.net',
  });

  // First tap allowed
  const first = tracker.isAllowed('msg_005', ['628951111222@s.whatsapp.net'], false);
  assert.equal(first.allowed, true);

  // Consume
  tracker.consume('msg_005');

  // Second tap (even by the same user) is rejected with already_consumed
  const second = tracker.isAllowed('msg_005', ['628951111222@s.whatsapp.net'], false);
  assert.equal(second.allowed, false);
  assert.equal(second.reason, 'already_consumed');
});

t('unknown interactive ID falls back to allowed', () => {
  const tracker = createInteractiveTargetTracker();
  const res = tracker.isAllowed('non_existent', ['628951111222@s.whatsapp.net'], false);
  assert.equal(res.allowed, true);
  assert.equal(res.reason, 'unknown_interactive_id');
});

t('TTL expiry removes stale interactive targets', () => {
  let clock = 1000;
  const tracker = createInteractiveTargetTracker({
    ttlMs: 5000,
    now: () => clock,
  });
  tracker.record('msg_old', { chatId: '120363@g.us' });
  assert.equal(tracker.has('msg_old'), true);

  clock += 6000;
  assert.equal(tracker.has('msg_old'), false);
  assert.equal(tracker.get('msg_old'), null);
});

console.log(`\ninteractive_targets.test.mjs — ${pass} passed, ${fail} failed`);
if (fail > 0) process.exit(1);
