/**
 * Unit tests for WhatsApp reaction payload construction (buildReactionPayload).
 */

import { strict as assert } from 'node:assert';

import { buildReactionPayload, createBoundedMessageStore } from './bridge_helpers.js';

// 1. DM reaction using cached messageStore key (preserves exact Baileys wire key).
{
  const store = createBoundedMessageStore();
  store.remember({
    key: {
      remoteJid: '15551234567@s.whatsapp.net',
      id: 'MSG_DM_1',
      fromMe: false,
    },
  });

  const result = buildReactionPayload({
    chatId: '15551234567@s.whatsapp.net',
    messageId: 'MSG_DM_1',
    emoji: '👀',
    messageStore: store,
  });

  assert.deepEqual(result, {
    chatId: '15551234567@s.whatsapp.net',
    payload: {
      react: {
        text: '👀',
        key: {
          remoteJid: '15551234567@s.whatsapp.net',
          id: 'MSG_DM_1',
          fromMe: false,
        },
      },
    },
  });
}

// 2. Group reaction using cached messageStore key (preserves participant).
{
  const store = createBoundedMessageStore();
  store.remember({
    key: {
      remoteJid: '120363000000000000@g.us',
      id: 'MSG_GRP_1',
      fromMe: false,
      participant: '15559876543@s.whatsapp.net',
    },
  });

  const result = buildReactionPayload({
    chatId: '120363000000000000@g.us',
    messageId: 'MSG_GRP_1',
    emoji: '✅',
    messageStore: store,
  });

  assert.deepEqual(result, {
    chatId: '120363000000000000@g.us',
    payload: {
      react: {
        text: '✅',
        key: {
          remoteJid: '120363000000000000@g.us',
          id: 'MSG_GRP_1',
          fromMe: false,
          participant: '15559876543@s.whatsapp.net',
        },
      },
    },
  });
}

// 3. Self-chat / fallback to explicit key when messageStore does not hold the message.
{
  const result = buildReactionPayload({
    chatId: '15551234567@s.whatsapp.net',
    messageId: 'MSG_SELF_1',
    emoji: '👀',
    key: {
      remoteJid: '15551234567@s.whatsapp.net',
      id: 'MSG_SELF_1',
      fromMe: true,
      participant: '15551234567@s.whatsapp.net',
    },
  });

  // DM keys must omit participant even if readReceiptKey carried senderId.
  assert.deepEqual(result, {
    chatId: '15551234567@s.whatsapp.net',
    payload: {
      react: {
        text: '👀',
        key: {
          remoteJid: '15551234567@s.whatsapp.net',
          id: 'MSG_SELF_1',
          fromMe: true,
        },
      },
    },
  });
}

// 4. Group fallback with explicit key retains participant.
{
  const result = buildReactionPayload({
    chatId: '120363000000000000@g.us',
    messageId: 'MSG_GRP_FALLBACK',
    emoji: '❌',
    key: {
      remoteJid: '120363000000000000@g.us',
      id: 'MSG_GRP_FALLBACK',
      fromMe: false,
      participant: '15550001111@s.whatsapp.net',
    },
  });

  assert.equal(result.payload.react.key.participant, '15550001111@s.whatsapp.net');
  assert.equal(result.payload.react.text, '❌');
}

// 5. Empty string emoji removes the reaction cleanly.
{
  const result = buildReactionPayload({
    chatId: '15551234567@s.whatsapp.net',
    messageId: 'MSG_CLEAR_1',
    emoji: '',
  });

  assert.equal(result.payload.react.text, '');
  assert.equal(result.payload.react.key.id, 'MSG_CLEAR_1');
  assert.equal(result.payload.react.key.fromMe, false);
}

// 6. Validation errors for missing chatId/messageId or non-string emoji.
{
  assert.throws(() => buildReactionPayload({ chatId: '', messageId: 'M1', emoji: '👀' }), /chatId and messageId/);
  assert.throws(() => buildReactionPayload({ chatId: '1555@s.whatsapp.net', messageId: '', emoji: '👀' }), /chatId and messageId/);
  assert.throws(() => buildReactionPayload({ chatId: '1555@s.whatsapp.net', messageId: 'M1', emoji: 123 }), /emoji must be a string/);
}

console.log('bridge_helpers.reaction.test.mjs: all assertions passed');
