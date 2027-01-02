import test from 'node:test';
import assert from 'node:assert/strict';
import { createQuotedMediaCache, extractBridgeEvent } from './bridge_helpers.js';

const chatId = '123@g.us';
const deck = { hasMedia: true, mediaType: 'document', fileName: 'current.pptx', mediaUrls: ['/cache/current.pptx'] };
async function receive(contextInfo, cache = createQuotedMediaCache()) {
  const msg = { key: { id: 'reply', remoteJid: chatId }, messageTimestamp: 1,
    message: { extendedTextMessage: { text: '/bg summarise', contextInfo } } };
  return extractBridgeEvent({ msg, chatId, senderId: '1@s.whatsapp.net', senderNumber: '1',
    isGroup: true, lookupQuotedMedia: cache.get });
}

test('preserve both quoted caption and document identity on cache miss', async () => {
  const documentMessage = { caption: 'new draft', fileName: 'current.pptx' };
  const event = await receive({ stanzaId: 'doc', quotedMessage: { documentMessage } });
  assert.equal(event.quotedText, 'new draft');
  assert.equal(event.quotedFileName, 'current.pptx');
  assert.deepEqual(event.quotedMediaUrls, []);
});
test('same-chat reply chain carries the nearest cached attachment, even with a stripped quote', async () => {
  const cache = createQuotedMediaCache();
  cache.remember(chatId, 'doc', deck);
  cache.remember(chatId, 'note', { body: 'new draft', quotedMessageId: 'doc' });
  const event = await receive({ stanzaId: 'note' }, cache);
  assert.equal(event.hasQuotedMessage, true);
  assert.equal(event.quotedText, 'new draft');
  assert.equal(event.quotedAncestorId, 'doc');
  assert.deepEqual(event.quotedMediaUrls, deck.mediaUrls);
});
test('never consult another chat or follow a loop', async () => {
  const cache = createQuotedMediaCache();
  cache.remember('elsewhere@g.us', 'doc', deck);
  cache.remember(chatId, 'loop', { body: 'a', quotedMessageId: 'loop' });
  assert.deepEqual((await receive({ stanzaId: 'loop' }, cache)).quotedMediaUrls, []);
  assert.deepEqual((await receive({ stanzaId: 'doc', remoteJid: 'elsewhere@g.us', quotedMessage: {} }, cache)).quotedMediaUrls, []);
});
