/**
 * Unit tests for the WhatsApp reaction payload helper (POST /react).
 *
 * These tests avoid importing bridge.js because that file starts an HTTP
 * server and Baileys socket at module load. Keep the helper module pure.
 */

import { strict as assert } from 'node:assert';

import { buildReactionPayload, createBoundedMessageStore } from './bridge_helpers.js';

{
  const payload = buildReactionPayload({
    chatId: '15551234567@s.whatsapp.net',
    messageId: 'msg-1',
    emoji: '👍',
  });
  assert.deepEqual(payload, {
    react: {
      text: '👍',
      key: {
        remoteJid: '15551234567@s.whatsapp.net',
        fromMe: false,
        id: 'msg-1',
      },
    },
  });
  console.log('  ✓ builds a native Baileys reaction payload');
}

{
  // WhatsApp retracts a reaction when the react text is '' — an empty emoji
  // is the unreact path, not a validation error.
  const payload = buildReactionPayload({
    chatId: '15551234567@s.whatsapp.net',
    messageId: 'msg-1',
    emoji: '',
  });
  assert.equal(payload.react.text, '');
  assert.equal(payload.react.key.id, 'msg-1');
  console.log('  ✓ empty emoji builds an unreact payload');
}

{
  const payload = buildReactionPayload({
    chatId: '15551234567@s.whatsapp.net',
    messageId: 'msg-1',
    emoji: '👍',
    fromMe: true,
  });
  assert.equal(payload.react.key.fromMe, true);

  const coerced = buildReactionPayload({
    chatId: '15551234567@s.whatsapp.net',
    messageId: 'msg-1',
    emoji: '👍',
    fromMe: 'true',
  });
  assert.equal(coerced.react.key.fromMe, true);
  console.log('  ✓ fromMe targets our own message (accepts bool or "true")');
}

{
  assert.throws(
    () => buildReactionPayload({ messageId: 'msg-1', emoji: '👍' }),
    /chatId is required/,
  );
  assert.throws(
    () => buildReactionPayload({ chatId: 'c@s.whatsapp.net', emoji: '👍' }),
    /messageId is required/,
  );
  assert.throws(
    () => buildReactionPayload({ chatId: 'c@s.whatsapp.net', messageId: 'msg-1' }),
    /emoji is required/,
  );
  console.log('  ✓ missing chatId/messageId/emoji are rejected');
}

{
  // A remembered message reacts with its own key: a group's participant and our own
  // message's fromMe come from the store, not from the caller.
  const store = createBoundedMessageStore(10);
  const groupKey = {
    id: 'grp-1',
    remoteJid: '120363000000000000@g.us',
    participant: '15550001111@s.whatsapp.net',
    fromMe: false,
  };
  const ownKey = { id: 'own-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: true };
  store.remember({ key: groupKey, message: { conversation: 'hi' } });
  store.remember({ key: ownKey, message: { conversation: 'sent by us' } });

  assert.deepEqual(
    buildReactionPayload({ chatId: groupKey.remoteJid, messageId: 'grp-1', emoji: '🍕', messageStore: store }),
    { react: { text: '🍕', key: groupKey } },
  );
  assert.equal(
    buildReactionPayload({ chatId: ownKey.remoteJid, messageId: 'own-1', emoji: '👍', messageStore: store })
      .react.key.fromMe,
    true,
  );
  console.log('  ✓ a remembered message reacts with its stored key (participant, fromMe)');
}

{
  const store = createBoundedMessageStore(10);
  store.remember({ key: { id: 'grp-1', remoteJid: '120363000000000000@g.us', fromMe: false } });
  assert.throws(
    () => buildReactionPayload({
      chatId: '15551234567@s.whatsapp.net', messageId: 'grp-1', emoji: '👍', messageStore: store,
    }),
    /not in this chat/,
  );
  console.log('  ✓ a remembered message from another chat is refused');
}

{
  // A DM stored under its LID is still this chat when addressed by its phone JID.
  const store = createBoundedMessageStore(10);
  const key = {
    id: 'dm-1',
    remoteJid: '999999999999999@lid',
    remoteJidAlt: '15551234567@s.whatsapp.net',
    fromMe: false,
  };
  store.remember({ key });
  assert.deepEqual(
    buildReactionPayload({
      chatId: '15551234567@s.whatsapp.net', messageId: 'dm-1', emoji: '👍', messageStore: store,
    }).react.key,
    key,
  );
  // An id the store never saw falls back to a key built from the request.
  assert.deepEqual(
    buildReactionPayload({
      chatId: '15551234567@s.whatsapp.net', messageId: 'unseen', emoji: '👍', messageStore: store,
    }).react.key,
    { remoteJid: '15551234567@s.whatsapp.net', fromMe: false, id: 'unseen' },
  );
  console.log('  ✓ LID-stored DM matches its phone JID; unseen ids fall back');
}

console.log('\n✅ All WhatsApp reaction bridge helper tests passed.');
