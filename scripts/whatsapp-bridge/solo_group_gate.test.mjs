import test from 'node:test';
import assert from 'node:assert/strict';

import { classifySoloGroupGate } from './solo_group_gate.js';

const SOLO_GROUP = '120363001234567890@g.us';
const OTHER_GROUP = '120363009876543210@g.us';
const SELF_CHAT = '15551234567@s.whatsapp.net';

function makeAllowlist(allowedChatIds) {
  const set = new Set(allowedChatIds);
  return (id) => set.has(id);
}

function classify(overrides = {}) {
  return classifySoloGroupGate({
    fromMe: true,
    mode: 'self-chat',
    groupPolicy: 'allowlist',
    isGroup: true,
    chatId: SOLO_GROUP,
    groupAllowlistMatches: makeAllowlist([SOLO_GROUP]),
    ...overrides,
  });
}

test('allowlisted group is forwarded as owner in self-chat + allowlist', () => {
  assert.deepEqual(classify(), { action: 'forward' });
});

test('non-allowlisted group is dropped in self-chat + allowlist', () => {
  assert.deepEqual(classify({ chatId: OTHER_GROUP }), { action: 'drop_group' });
});

test('empty group allowlist drops every group (fail closed)', () => {
  assert.deepEqual(
    classify({ groupAllowlistMatches: makeAllowlist([]) }),
    { action: 'drop_group' },
  );
});

test('self-chat DM is dropped while solo-group mode is active', () => {
  assert.deepEqual(
    classify({ isGroup: false, chatId: SELF_CHAT }),
    { action: 'drop_dm' },
  );
});

test('any DM is dropped while solo-group mode is active', () => {
  assert.deepEqual(
    classify({ isGroup: false, chatId: '447700900123@s.whatsapp.net' }),
    { action: 'drop_dm' },
  );
});

test('self-chat without group allowlist passes through unchanged', () => {
  for (const groupPolicy of ['pairing', 'open', 'disabled', '']) {
    assert.deepEqual(
      classify({ groupPolicy, isGroup: false, chatId: SELF_CHAT }),
      { action: 'pass' },
      `groupPolicy=${groupPolicy}`,
    );
    assert.deepEqual(
      classify({ groupPolicy }),
      { action: 'pass' },
      `groupPolicy=${groupPolicy}`,
    );
  }
});

test('bot mode passes through unchanged even with group allowlist', () => {
  assert.deepEqual(classify({ mode: 'bot' }), { action: 'pass' });
  assert.deepEqual(
    classify({ mode: 'bot', isGroup: false, chatId: SELF_CHAT }),
    { action: 'pass' },
  );
});

test('wildcard group allowlist never forwards (fail closed)', () => {
  assert.deepEqual(
    classify({ groupAllowlistMatches: () => true, groupAllowlistHasWildcard: true }),
    { action: 'drop_group' },
  );
});

test('non-fromMe messages pass through (other participants stay gated elsewhere)', () => {
  assert.deepEqual(classify({ fromMe: false }), { action: 'pass' });
});

test('mode and policy are normalized before matching', () => {
  assert.deepEqual(
    classify({ mode: ' Self-Chat ', groupPolicy: 'Allowlist' }),
    { action: 'forward' },
  );
});

test('status/broadcast JIDs are not treated as groups', () => {
  assert.deepEqual(
    classify({ chatId: 'status@broadcast', groupAllowlistMatches: () => true }),
    { action: 'drop_dm' },
  );
});
