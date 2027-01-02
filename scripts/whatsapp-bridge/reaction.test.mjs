import assert from 'node:assert/strict';
import test from 'node:test';

import { createCloseBackoff, extractBridgeEvent } from './bridge_helpers.js';
import { createOutboundIdTracker, isOwnSendEcho } from './outbound_ids.js';
import { classifyOwnerMessageGate } from './owner_message_gate.js';
import { REACTION_CEILING_MS, REACTION_SEND_TIMEOUT_MS, buildReactionPayload, registerReactionRoute } from './reaction.js';

function responseRecorder() {
  return {
    statusCode: 200,
    payload: null,
    on() {},
    status(code) {
      this.statusCode = code;
      return this;
    },
    json(payload) {
      this.payload = payload;
      return this;
    },
  };
}

// Registers the route on a fake app and returns a function that posts to it.
function reactRoute(overrides = {}) {
  let handler;
  registerReactionRoute({ post(path, fn) { assert.equal(path, '/react'); handler = fn; } }, {
    getSocket: () => ({}),
    getConnectionState: () => 'connected',
    sendWithTimeout: async () => {},
    trackReactionId: () => {},
    newMessageId: () => 'reaction-id-1',
    ...overrides,
  });
  return async (body) => {
    const res = responseRecorder();
    await handler({ body }, res);
    return res;
  };
}

test('buildReactionPayload targets a direct chat message', () => {
  const payload = buildReactionPayload({
    chatId: '123@s.whatsapp.net',
    messageId: 'msg-1',
    emoji: '👀',
    fromMe: false,
  });

  assert.deepEqual(payload, {
    react: {
      text: '👀',
      key: {
        remoteJid: '123@s.whatsapp.net',
        id: 'msg-1',
        fromMe: false,
      },
    },
  });
});

test('buildReactionPayload includes group participant when provided', () => {
  const payload = buildReactionPayload({
    chatId: '123@g.us',
    messageId: 'msg-2',
    emoji: '✅',
    senderId: '456@s.whatsapp.net',
    fromMe: false,
  });

  assert.equal(payload.react.key.participant, '456@s.whatsapp.net');
});

test('buildReactionPayload preserves fromMe for self-chat messages', () => {
  const payload = buildReactionPayload({
    chatId: '123@s.whatsapp.net',
    messageId: 'msg-3',
    emoji: '❌',
    fromMe: true,
  });

  assert.equal(payload.react.key.fromMe, true);
});

test('buildReactionPayload uses empty text to remove a reaction', () => {
  const payload = buildReactionPayload({
    chatId: '123@s.whatsapp.net',
    messageId: 'msg-4',
    emoji: '',
    fromMe: false,
  });

  assert.equal(payload.react.text, '');
});

test('fromMe survives bridge event extraction into the reaction key', async () => {
  const event = await extractBridgeEvent({
    msg: {
      key: {
        id: 'owner-msg-1',
        remoteJid: '123@s.whatsapp.net',
        fromMe: true,
      },
      pushName: 'Owner',
      messageTimestamp: 123,
      message: { conversation: 'owner forwarded this' },
    },
    chatId: '123@s.whatsapp.net',
    senderId: '123@s.whatsapp.net',
    senderNumber: '123',
  });

  const payload = buildReactionPayload({
    chatId: event.chatId,
    messageId: event.messageId,
    emoji: '👀',
    senderId: event.senderId,
    fromMe: event.fromMe,
  });

  assert.equal(event.fromMe, true);
  assert.equal(payload.react.key.fromMe, true);
});

test('/react sends through the injected queue with its short deadline and its ceiling', async () => {
  const calls = [];
  const post = reactRoute({ sendWithTimeout: async (...args) => { calls.push(args); } });

  const res = await post({
    chatId: '123@g.us', messageId: 'msg-4', emoji: '✅', senderId: '456@s.whatsapp.net', fromMe: true,
  });

  assert.equal(res.statusCode, 200);
  assert.deepEqual(res.payload, { success: true });
  const [[chatId, payload, options, { signal, ...limits }]] = calls;
  assert.equal(chatId, '123@g.us');
  assert.deepEqual(payload.react.key, {
    remoteJid: '123@g.us', id: 'msg-4', fromMe: true, participant: '456@s.whatsapp.net',
  });
  assert.deepEqual(options, { messageId: 'reaction-id-1' });
  assert.deepEqual(limits, { timeoutMs: REACTION_SEND_TIMEOUT_MS, ceilingMs: REACTION_CEILING_MS });
  assert.ok(signal instanceof AbortSignal);
  // The adapter waits 5 s for the reaction and 15 s for an edit queued behind it, reconnect included.
  assert.ok(REACTION_SEND_TIMEOUT_MS < 5000);
  assert.ok(REACTION_CEILING_MS + createCloseBackoff().onClose(428).delayMs < 15000);
});

test('/react accepts an empty emoji, which removes a reaction', async () => {
  const calls = [];
  const post = reactRoute({ sendWithTimeout: async (...args) => { calls.push(args); } });

  const res = await post({ chatId: '123@s.whatsapp.net', messageId: 'msg-6', emoji: '', fromMe: false });

  assert.equal(res.statusCode, 200);
  assert.equal(calls[0][1].react.text, '');
});

test('the echo of our own reaction is dropped at intake, also when it landed after the deadline', async () => {
  const reactions = createOutboundIdTracker(16);
  const post = reactRoute({
    // The caller gives up at the short deadline while Baileys may still deliver.
    sendWithTimeout: async () => { throw new Error('sendMessage timed out after 4s'); },
    trackReactionId: (id) => reactions.remember(id),
    newMessageId: () => 'reaction-echo-1',
  });
  const res = await post({ chatId: '123@s.whatsapp.net', messageId: 'msg-8', emoji: '👀', fromMe: true });
  assert.equal(res.statusCode, 500);

  const echo = await extractBridgeEvent({
    msg: {
      key: { id: 'reaction-echo-1', remoteJid: '123@s.whatsapp.net', fromMe: true },
      messageTimestamp: 124,
      message: {
        reactionMessage: { text: '👀', key: { id: 'msg-8', remoteJid: '123@s.whatsapp.net', fromMe: true } },
      },
    },
    chatId: '123@s.whatsapp.net',
    senderId: '123@s.whatsapp.net',
    senderNumber: '123',
  });
  assert.equal(echo.body, '[Reaction: 👀 to msg-8]');

  // Self-chat intake: the reply prefix never matches a reaction, so only the
  // recorded id stops the echo from becoming a new turn.
  assert.equal(isOwnSendEcho({
    fromMe: true,
    messageId: echo.messageId,
    body: echo.body,
    replyPrefix: '☤ *Hermes Agent*\n────────────\n',
    recentlySent: reactions,
  }), true);
  // Bot mode with WHATSAPP_FORWARD_OWNER_MESSAGES: the owner gate drops it as an echo.
  assert.deepEqual(classifyOwnerMessageGate({
    fromMe: true,
    fromOwnerEnabled: true,
    recentlySent: reactions,
    allowlistMatches: () => true,
    messageId: echo.messageId,
    chatId: echo.chatId,
  }), { action: 'drop_echo' });
});
