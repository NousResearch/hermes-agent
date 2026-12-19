/**
 * Wiring guard for the owner-group dispatch in bridge.js.
 *
 * bridge.js cannot be imported by tests - it starts an HTTP server and a
 * Baileys socket at module load - so a call-site-only mutation (deleting the
 * gate, making the policy matcher eager again, or dropping the debug reason
 * mapping) would otherwise leave every run green. This test reads the source
 * and pins exactly those three call-site properties.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = readFileSync(new URL('./bridge.js', import.meta.url), 'utf8');

test('owner-group dispatch goes through classifyOwnerGroupMessageGate', () => {
  assert.match(source, /classifyOwnerGroupMessageGate\(\{/);
  assert.match(source, /botMode: WHATSAPP_MODE === 'bot'/);
  assert.match(source, /forwardOwnerEnabled: FORWARD_OWNER_MESSAGES/);
});

test('the group policy matcher is passed lazily, not eagerly', () => {
  assert.match(source, /groupPolicyMatches:\s*\(\)\s*=>/);
  assert.doesNotMatch(source, /groupPolicyMatches:\s*matchesInboundWhatsAppGroup/);
});

test('a rejected owner-group message is dropped with its own debug reason', () => {
  assert.match(source, /group_policy_rejected_owner/);
  assert.match(source, /if \(decision\.action !== 'forward_owner'\) \{\n\s*emitDebugEvent\(\{/);
});
