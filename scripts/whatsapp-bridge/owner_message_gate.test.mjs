import test from 'node:test';
import assert from 'node:assert/strict';

import {
  classifyFromMeGroupGate,
  classifyOwnerMessageGate,
} from './owner_message_gate.js';

function makeRecentlySent(ids = []) {
  const set = new Set(ids);
  return { has: (id) => set.has(id) };
}

function makeAllowlist(allowedChatIds) {
  if (allowedChatIds === '*') {
    return () => true;
  }
  const set = new Set(allowedChatIds);
  return (id) => set.has(id);
}

test('non-fromMe messages always pass through', () => {
  const decision = classifyOwnerMessageGate({
    fromMe: false,
    fromOwnerEnabled: true,
    recentlySent: makeRecentlySent(),
    allowlistMatches: makeAllowlist([]),
    messageId: 'M1',
    chatId: '6281234567890@s.whatsapp.net',
  });
  assert.deepEqual(decision, { action: 'pass' });
});

test('fromMe echo of our own /send is dropped', () => {
  const decision = classifyOwnerMessageGate({
    fromMe: true,
    fromOwnerEnabled: true,
    recentlySent: makeRecentlySent(['M-OWN-1']),
    allowlistMatches: makeAllowlist('*'),
    messageId: 'M-OWN-1',
    chatId: '6281234567890@s.whatsapp.net',
  });
  assert.deepEqual(decision, { action: 'drop_echo' });
});

test('fromMe is dropped when forwarding is disabled', () => {
  const decision = classifyOwnerMessageGate({
    fromMe: true,
    fromOwnerEnabled: false,
    recentlySent: makeRecentlySent(),
    allowlistMatches: makeAllowlist('*'),
    messageId: 'M-OWN-2',
    chatId: '6281234567890@s.whatsapp.net',
  });
  assert.deepEqual(decision, { action: 'drop_disabled' });
});

test('fromMe is dropped when chatId is not on the allowlist (regression)', () => {
  // This is the bug. Before the fix, an owner reply in a non-allowlisted
  // chat was still forwarded with fromOwner: true, which made the
  // gateway-policy owner-implicit branch create stray handover rows for
  // the non-allowlisted contact.
  const decision = classifyOwnerMessageGate({
    fromMe: true,
    fromOwnerEnabled: true,
    recentlySent: makeRecentlySent(),
    allowlistMatches: makeAllowlist(['6281234567890@s.whatsapp.net']),
    messageId: 'M-OWN-3',
    chatId: '111600547700784@lid',
  });
  assert.deepEqual(decision, { action: 'drop_allowlist' });
});

test('fromMe is forwarded as owner when chatId is allowlisted', () => {
  const decision = classifyOwnerMessageGate({
    fromMe: true,
    fromOwnerEnabled: true,
    recentlySent: makeRecentlySent(),
    allowlistMatches: makeAllowlist(['6281234567890@s.whatsapp.net']),
    messageId: 'M-OWN-4',
    chatId: '6281234567890@s.whatsapp.net',
  });
  assert.deepEqual(decision, { action: 'forward_owner' });
});

test('enabled same-account group message is forwarded', () => {
  const decision = classifyFromMeGroupGate({
    mode: 'bot',
    enabled: true,
    recentlySent: makeRecentlySent(),
    messageId: 'M-GROUP-1',
  });
  assert.deepEqual(decision, { action: 'forward_group' });
});

test('same-account group message is dropped when disabled', () => {
  const decision = classifyFromMeGroupGate({
    mode: 'bot',
    enabled: false,
    recentlySent: makeRecentlySent(),
    messageId: 'M-GROUP-2',
  });
  assert.deepEqual(decision, { action: 'drop_disabled' });
});

test('same-account group outbound echo is dropped even when enabled', () => {
  const decision = classifyFromMeGroupGate({
    mode: 'bot',
    enabled: true,
    recentlySent: makeRecentlySent(['M-GROUP-ECHO']),
    messageId: 'M-GROUP-ECHO',
  });
  assert.deepEqual(decision, { action: 'drop_echo' });
});

test('same-account group processing remains unavailable in self-chat mode', () => {
  const decision = classifyFromMeGroupGate({
    mode: 'self-chat',
    enabled: true,
    recentlySent: makeRecentlySent(),
    messageId: 'M-GROUP-3',
  });
  assert.deepEqual(decision, { action: 'drop_mode' });
});
