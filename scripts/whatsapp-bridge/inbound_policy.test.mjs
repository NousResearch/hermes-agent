import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import path from 'node:path';
import { mkdtempSync, rmSync } from 'node:fs';

import { parseAllowedUsers } from './allowlist.js';
import {
  classifyNonOwnerInboundMessage,
  isSelfChatTarget,
} from './inbound_policy.js';

function withSession(callback) {
  const sessionDir = mkdtempSync(path.join(os.tmpdir(), 'hermes-wa-policy-'));
  try {
    callback(sessionDir);
  } finally {
    rmSync(sessionDir, { recursive: true, force: true });
  }
}

function classify(sessionDir, overrides = {}) {
  return classifyNonOwnerInboundMessage({
    mode: 'self-chat-allowlist',
    isGroup: false,
    chatId: '19175395595@s.whatsapp.net',
    senderId: '19175395595@s.whatsapp.net',
    senderAltId: '',
    dmPolicy: 'pairing',
    groupPolicy: 'open',
    allowedUsers: parseAllowedUsers('19175395595'),
    groupAllowedUsers: new Set(),
    sessionDir,
    ...overrides,
  });
}

test('self-chat identity accepts the account phone and LID, but rejects another chat', () => {
  assert.equal(
    isSelfChatTarget(
      '19175395595@s.whatsapp.net',
      '19175395595:12@s.whatsapp.net',
      '267383306489914:4@lid',
    ),
    true,
  );

  assert.equal(
    isSelfChatTarget(
      '267383306489914@lid',
      '19175395595:12@s.whatsapp.net',
      '267383306489914:4@lid',
    ),
    true,
  );

  assert.equal(
    isSelfChatTarget(
      '18881234567@s.whatsapp.net',
      '19175395595:12@s.whatsapp.net',
      '267383306489914:4@lid',
    ),
    false,
  );
});

test('plain self-chat rejects non-owner DMs', () => {
  withSession((sessionDir) => {
    const result = classify(sessionDir, {
      mode: 'self-chat',
    });
    assert.deepEqual(result, {
      allowed: false,
      reason: 'self_chat_mode_rejects_non_self',
    });
  });
});

test('hybrid mode accepts a named contact even when DM policy is pairing', () => {
  withSession((sessionDir) => {
    const result = classify(sessionDir);
    assert.equal(result.allowed, true);
  });
});

test('hybrid mode accepts a first-contact LID when its alternate phone is allowlisted', () => {
  withSession((sessionDir) => {
    const result = classify(sessionDir, {
      senderId: '267383306489914@lid',
      senderAltId: '19175395595@s.whatsapp.net',
    });
    assert.equal(result.allowed, true);
  });
});

test('hybrid mode rejects an unknown DM even when DM policy is pairing', () => {
  withSession((sessionDir) => {
    const result = classify(sessionDir, {
      senderId: '18881234567@s.whatsapp.net',
      chatId: '18881234567@s.whatsapp.net',
    });
    assert.equal(result.allowed, false);
    assert.equal(result.reason, 'allowlist_mismatch');
  });
});

test('hybrid mode rejects empty, wildcard-only, and mixed wildcard allowlists', () => {
  withSession((sessionDir) => {
    for (const raw of ['', '*', '19175395595,*']) {
      const result = classify(sessionDir, {
        allowedUsers: parseAllowedUsers(raw),
      });
      assert.equal(result.allowed, false, `Expected rejection for allowlist: ${raw}`);
    }
  });
});

test('hybrid mode rejects groups even when group policy is open and group is listed', () => {
  withSession((sessionDir) => {
    const result = classify(sessionDir, {
      isGroup: true,
      chatId: '120363001234567890@g.us',
      groupPolicy: 'open',
      groupAllowedUsers: parseAllowedUsers('120363001234567890@g.us'),
    });
    assert.equal(result.allowed, false);
    assert.equal(result.reason, 'group_policy_rejected');
  });
});

test('bot mode keeps its existing pairing behavior for unknown DMs', () => {
  withSession((sessionDir) => {
    const result = classify(sessionDir, {
      mode: 'bot',
      senderId: '18881234567@s.whatsapp.net',
      chatId: '18881234567@s.whatsapp.net',
      allowedUsers: parseAllowedUsers(''),
      dmPolicy: 'pairing',
    });
    assert.equal(result.allowed, true);
  });
});

test('bot mode keeps its existing open group behavior', () => {
  withSession((sessionDir) => {
    const result = classify(sessionDir, {
      mode: 'bot',
      isGroup: true,
      chatId: '120363001234567890@g.us',
      groupPolicy: 'open',
      groupAllowedUsers: new Set(),
    });
    assert.equal(result.allowed, true);
  });
});
