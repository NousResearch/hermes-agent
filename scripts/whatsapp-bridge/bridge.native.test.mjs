/**
 * Unit tests for WhatsApp-native bridge payload helpers.
 *
 * These tests avoid importing bridge.js because that file starts an HTTP
 * server and Baileys socket at module load. Keep the helper module pure.
 */

import { strict as assert } from 'node:assert';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { extractMessageContent, getAggregateVotesInPollMessage, getContentType, proto } from '@whiskeysockets/baileys';

import {
  addMentions,
  buildPollPayload,
  buildTextSendPayload,
  createBoundedMessageStore,
  duplicateMediaParentId,
  extractBridgeEvent,
  getMessageContent,
  inboundReadReceiptKeys,
  isOggOpus,
  mediaPayloadForFile,
  pollCreationMessageFromPayload,
  pollUpdateForAggregation,
} from './bridge_helpers.js';

// -- inbound read receipts ------------------------------------------------
{
  const groupKey = {
    id: 'incoming-group-1',
    remoteJid: '120363001234567890@g.us',
    participant: '15550001111@s.whatsapp.net',
    fromMe: false,
  };

  assert.deepEqual(inboundReadReceiptKeys({ key: groupKey, enabled: false }), []);
  assert.deepEqual(
    inboundReadReceiptKeys({ key: { ...groupKey, fromMe: true }, enabled: true }),
    [],
  );
  const receiptKeys = inboundReadReceiptKeys({ key: groupKey, enabled: true });
  assert.equal(receiptKeys.length, 1);
  assert.equal(receiptKeys[0], groupKey);
  assert.equal(receiptKeys[0].participant, groupKey.participant);
  console.log('  ✓ inbound read receipts preserve the original group message key');
}

// -- quoted outbound text -------------------------------------------------
{
  const store = createBoundedMessageStore(2);
  store.remember({
    key: {
      id: 'inbound-1',
      remoteJid: '15551234567@s.whatsapp.net',
      participant: '15550001111@s.whatsapp.net',
      fromMe: false,
    },
    message: { conversation: 'original text' },
  });

  const { content, options } = buildTextSendPayload('reply text', {
    chatId: '15551234567@s.whatsapp.net',
    replyTo: 'inbound-1',
    messageStore: store,
  });

  assert.deepEqual(content, { text: 'reply text' });
  assert.equal(options.quoted.key.id, 'inbound-1');
  assert.equal(options.quoted.message.conversation, 'original text');
  console.log('  ✓ text replies include Baileys quoted message when resolvable');
}

{
  const store = createBoundedMessageStore(2);
  const { content, options } = buildTextSendPayload('plain text', {
    chatId: '15551234567@s.whatsapp.net',
    replyTo: 'missing-id',
    messageStore: store,
  });

  assert.deepEqual(content, { text: 'plain text' });
  assert.deepEqual(options, {});
  console.log('  ✓ unresolved replyTo falls back to plain text');
}

{
  const mentions = ['15550001111@s.whatsapp.net'];
  const { content } = buildTextSendPayload('hello @15550001111', { mentions });
  const media = addMentions({ image: Buffer.from('png'), caption: 'hello @15550001111' }, mentions);

  assert.deepEqual(content.mentions, mentions);
  assert.deepEqual(media.mentions, mentions);
  console.log('  ✓ outbound text and media payloads preserve native mention JIDs');
}

// -- inbound quote/media/native metadata --------------------------------
{
  const event = await extractBridgeEvent({
    msg: {
      key: {
        id: 'incoming-1',
        remoteJid: '15551234567@s.whatsapp.net',
        participant: '15550001111@s.whatsapp.net',
        fromMe: false,
      },
      pushName: 'Tester',
      messageTimestamp: 123,
      message: {
        extendedTextMessage: {
          text: 'approved',
          contextInfo: {
            stanzaId: 'outbound-1',
            participant: '15559998888@s.whatsapp.net',
            remoteJid: '15551234567@s.whatsapp.net',
            quotedMessage: { conversation: 'approve deploy?' },
          },
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    botIds: ['15559998888@s.whatsapp.net'],
    downloadMedia: async () => Buffer.from(''),
  });

  assert.equal(event.quotedMessageId, 'outbound-1');
  assert.equal(event.quotedParticipant, '15559998888@s.whatsapp.net');
  assert.equal(event.quotedRemoteJid, '15551234567@s.whatsapp.net');
  assert.equal(event.quotedText, 'approve deploy?');
  assert.deepEqual(event.readReceiptKey, {
    id: 'incoming-1',
    remoteJid: '15551234567@s.whatsapp.net',
    participant: '15550001111@s.whatsapp.net',
    fromMe: false,
  });
  assert.equal(event.hasQuotedMessage, true);
  assert.equal(event.body, 'approved');
  assert.equal(event.isForwarded, false);
  console.log('  ✓ inbound quoted metadata includes quoted text');
}

{
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'forward-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      pushName: 'Tester',
      messageTimestamp: 123,
      message: { extendedTextMessage: { text: 'fyi', contextInfo: { isForwarded: true, forwardingScore: 1 } } },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15551234567@s.whatsapp.net',
    senderNumber: '15551234567',
    downloadMedia: async () => Buffer.from(''),
  });
  assert.equal(event.isForwarded, true);
  console.log('  ✓ a forwarded message is marked as one');
}

// -- reply to uncaptioned quoted media resolves the cached original file --
{
  // contextInfo.quotedMessage only ever carries a thumbnail-sized stub for
  // media (or nothing for an uncaptioned attachment) — extractBridgeEvent
  // must fall back to lookupQuotedMedia to find the original cached file.
  const event = await extractBridgeEvent({
    msg: {
      key: {
        id: 'incoming-2',
        remoteJid: '15551234567@s.whatsapp.net',
        participant: '15550001111@s.whatsapp.net',
        fromMe: false,
      },
      pushName: 'Tester',
      messageTimestamp: 123,
      message: {
        extendedTextMessage: {
          text: 'did you save this?',
          contextInfo: {
            stanzaId: 'original-image-1',
            participant: '15550001111@s.whatsapp.net',
            remoteJid: '15551234567@s.whatsapp.net',
            // Real WhatsApp traffic: an uncaptioned quoted image carries no
            // usable text, just a thumbnail-only imageMessage stub.
            quotedMessage: { imageMessage: {} },
          },
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    botIds: [],
    downloadMedia: async () => Buffer.from(''),
    lookupQuotedMedia: (chatId, messageId) => {
      assert.equal(chatId, '15551234567@s.whatsapp.net');
      assert.equal(messageId, 'original-image-1');
      return { hasMedia: true, mediaType: 'image', mediaUrls: ['/cache/image/img_original.jpg'] };
    },
  });

  assert.deepEqual(event.quotedMediaUrls, ['/cache/image/img_original.jpg']);
  assert.equal(event.quotedMediaType, 'image');
  assert.equal(event.quotedText, 'sent an image');
  console.log('  ✓ reply to uncaptioned quoted image resolves cached original file');
}

// -- quoted media lookup miss leaves quoted fields empty (no crash) -------
{
  const event = await extractBridgeEvent({
    msg: {
      key: {
        id: 'incoming-3',
        remoteJid: '15551234567@s.whatsapp.net',
        participant: '15550001111@s.whatsapp.net',
        fromMe: false,
      },
      messageTimestamp: 123,
      message: {
        extendedTextMessage: {
          text: 'thanks',
          contextInfo: {
            stanzaId: 'long-gone-message',
            participant: '15550001111@s.whatsapp.net',
            remoteJid: '15551234567@s.whatsapp.net',
            quotedMessage: { imageMessage: {} },
          },
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    botIds: [],
    downloadMedia: async () => Buffer.from(''),
    lookupQuotedMedia: () => null,
  });

  assert.deepEqual(event.quotedMediaUrls, []);
  assert.equal(event.quotedMediaType, '');
  console.log('  ✓ quoted media cache miss leaves quoted media fields empty');
}

{
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'doc-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: {
        documentMessage: {
          caption: 'see attached',
          fileName: 'report.pdf',
          mimetype: 'application/pdf',
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    downloadMedia: async () => Buffer.from('pdf'),
    writeMediaFile: async () => '/tmp/report.pdf',
  });

  assert.equal(event.hasMedia, true);
  assert.equal(event.mediaType, 'document');
  assert.equal(event.mime, 'application/pdf');
  assert.equal(event.fileName, 'report.pdf');
  assert.equal(event.nativeType, 'documentMessage');
  assert.deepEqual(event.mediaUrls, ['/tmp/report.pdf']);
  console.log('  ✓ inbound document metadata preserves MIME and filename');
}

{
  const cacheDir = mkdtempSync(path.join(tmpdir(), 'hermes-wa-doc-'));
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'doc-2', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: {
        documentMessage: {
          caption: 'see attached',
          fileName: 'report',
          mimetype: 'application/pdf',
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    downloadMedia: async () => Buffer.from('pdf'),
    cacheDirs: { document: cacheDir },
  });

  assert.equal(event.mediaUrls.length, 1);
  assert.ok(event.mediaUrls[0].endsWith('_report.pdf'), event.mediaUrls[0]);
  console.log('  ✓ MIME extension is preserved when document filename has none');
}

{
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'loc-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: {
        locationMessage: {
          name: 'HQ',
          degreesLatitude: 41.015,
          degreesLongitude: 28.979,
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
  });

  assert.equal(event.mediaType, 'location');
  assert.equal(event.body, '[Location: HQ 41.015,28.979]');
  assert.deepEqual(event.nativeMetadata.location, {
    name: 'HQ',
    address: '',
    latitude: 41.015,
    longitude: 28.979,
    isLive: false,
  });
  console.log('  ✓ native location messages get text fallback and metadata');
}

{
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'poll-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: {
        pollCreationMessage: {
          name: 'Approve deploy?',
          options: [{ optionName: 'Approve' }, { optionName: 'Deny' }],
          selectableOptionsCount: 1,
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
  });

  assert.equal(event.mediaType, 'poll');
  assert.equal(event.body, '[Poll: Approve deploy? Options: Approve, Deny]');
  assert.deepEqual(event.nativeMetadata.poll.options, ['Approve', 'Deny']);
  console.log('  ✓ poll creation messages get text fallback and metadata');
}

// -- outbound media/poll helpers -----------------------------------------
{
  const payload = mediaPayloadForFile({
    buffer: Buffer.from('gif89a'),
    filePath: '/tmp/loop.gif',
    mediaType: 'image',
    caption: 'loop',
  });

  assert.ok(payload.image, 'pure helper fallback keeps raw GIF as image bytes');
  assert.equal(payload.gifPlayback, undefined);
  assert.equal(payload.mimetype, 'image/gif');
  assert.equal(payload.caption, 'loop');
  console.log('  ✓ local GIF helper fallback stays truthful; live bridge converts to gifPlayback when possible');
}

{
  const payload = buildPollPayload({
    question: 'Proceed?',
    options: ['Approve', 'Deny'],
    selectableCount: 1,
  });

  assert.equal(payload.poll.name, 'Proceed?');
  assert.deepEqual(payload.poll.values, ['Approve', 'Deny']);
  assert.equal(payload.poll.selectableCount, 1);
  assert.equal(Buffer.isBuffer(payload.poll.messageSecret), true);
  assert.equal(payload.poll.messageSecret.length, 32);
  assert.deepEqual(pollCreationMessageFromPayload(payload), {
    messageContextInfo: {
      messageSecret: payload.poll.messageSecret,
    },
    pollCreationMessageV3: {
      name: 'Proceed?',
      options: [{ optionName: 'Approve' }, { optionName: 'Deny' }],
      selectableOptionsCount: 1,
    },
  });
  console.log('  ✓ poll payload primitive carries a cacheable vote secret');
}

{
  const pollCreation = {
    key: {
      id: 'poll-creation',
      remoteJid: '15551234567@s.whatsapp.net',
      fromMe: true,
    },
    message: {
      messageContextInfo: {
        messageSecret: Buffer.from('0123456789abcdef0123456789abcdef'),
      },
      pollCreationMessageV3: {
        name: 'Proceed?',
        options: [{ optionName: 'Approve' }, { optionName: 'Deny' }],
        selectableOptionsCount: 1,
      },
    },
  };
  const voteKey = {
    id: 'vote-message',
    remoteJid: '15551234567@s.whatsapp.net',
    participant: '15550001111@s.whatsapp.net',
    fromMe: false,
  };
  const encryptedVote = {
    encPayload: Buffer.from('payload'),
    encIv: Buffer.from('iv'),
  };

  const attempts = [];
  const pollUpdate = pollUpdateForAggregation({
    pollUpdateMessage: {
      pollCreationMessageKey: pollCreation.key,
      vote: encryptedVote,
      senderTimestampMs: 123,
    },
    pollUpdateMessageKey: voteKey,
    pollCreation,
    decryptPollVote: (vote, ctx) => {
      attempts.push({ pollCreatorJid: ctx.pollCreatorJid, voterJid: ctx.voterJid });
      assert.equal(vote, encryptedVote);
      assert.equal(ctx.pollMsgId, 'poll-creation');
      assert.equal(ctx.pollEncKey, pollCreation.message.messageContextInfo.messageSecret);
      if (ctx.pollCreatorJid !== 'creator-lid@lid') {
        throw new Error('wrong creator jid');
      }
      assert.equal(ctx.voterJid, '15550001111@s.whatsapp.net');
      return {
        selectedOptions: [createHash('sha256').update(Buffer.from('Approve')).digest()],
      };
    },
    getKeyAuthor: (key, meId = 'me') => (key?.fromMe ? meId : key?.participant || key?.remoteJid || ''),
    meId: 'classic-me@s.whatsapp.net',
    pollCreatorJids: ['classic-me@s.whatsapp.net', 'creator-lid@lid'],
  });

  assert.deepEqual(attempts.map(item => item.pollCreatorJid), ['classic-me@s.whatsapp.net', 'creator-lid@lid']);

  assert.equal(pollUpdate.pollUpdateMessageKey.id, 'vote-message');
  assert.equal(pollUpdate.senderTimestampMs, 123);
  const aggregation = getAggregateVotesInPollMessage({
    message: pollCreation.message,
    pollUpdates: [pollUpdate],
  });
  assert.deepEqual(
    aggregation.map(option => ({ name: option.name, voters: option.voters })),
    [
      { name: 'Approve', voters: ['15550001111@s.whatsapp.net'] },
      { name: 'Deny', voters: [] },
    ],
  );
  console.log('  ✓ encrypted poll upserts are wrapped into Baileys aggregation shape');
}

// -- media download failure containment (port of nanoclaw#2895) -----------
{
  // A throwing downloadMedia (expired CDN URL) must not reject out of
  // extractBridgeEvent — before this guard the whole upsert batch died and
  // the message was silently dropped.
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'img-fail-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: { imageMessage: { caption: '', mimetype: 'image/jpeg' } },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15551234567@s.whatsapp.net',
    senderNumber: '15551234567',
    downloadMedia: async () => { throw new Error('Failed to fetch stream from https://mmg.whatsapp.net/x'); },
    cacheDirs: { image: mkdtempSync(path.join(tmpdir(), 'wa-media-')) },
  });
  assert.equal(event.hasMedia, true);
  assert.equal(event.mediaUrls.length, 0);
  assert.equal(event.body, '[image could not be downloaded]');
  console.log('  ✓ failed media download is contained and surfaced in body');
}

{
  // Captioned message keeps the caption and appends the failure note.
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'doc-fail-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: { documentMessage: { caption: 'see attached', fileName: 'q.pdf', mimetype: 'application/pdf' } },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15551234567@s.whatsapp.net',
    senderNumber: '15551234567',
    downloadMedia: async () => { throw new Error('boom'); },
    cacheDirs: { document: mkdtempSync(path.join(tmpdir(), 'wa-media-')) },
  });
  assert.equal(event.body, 'see attached\n[document could not be downloaded]');
  assert.equal(event.mediaUrls.length, 0);
  console.log('  ✓ captioned failed download keeps caption and appends note');
}

// -- quoted message envelopes --------------------------------------------
{
  // WhatsApp wraps disappearing (ephemeral), view-once and re-shared
  // document messages in envelope types. The quote extractor must see
  // through them, or a reply to such a message keeps its quoted ID but
  // loses the quoted text entirely (#106066).
  for (const [fixture, quotedMessage] of [
    ['plain conversation', { conversation: 'Example appointment at 11:40' }],
    ['ephemeral-wrapped', {
      ephemeralMessage: { message: { conversation: 'Example appointment at 11:40' } },
    }],
    ['view-once wrapped', {
      viewOnceMessageV2: { message: { conversation: 'Example appointment at 11:40' } },
    }],
    ['document-with-caption envelope', {
      documentWithCaptionMessage: {
        message: { documentMessage: { caption: 'the signed contract', fileName: 'contract.pdf' } },
      },
    }],
    ['extended text inside ephemeral', {
      ephemeralMessage: {
        message: { extendedTextMessage: { text: 'Example appointment at 11:40' } },
      },
    }],
  ]) {
    const event = await extractBridgeEvent({
      msg: {
        key: { id: `reply-${fixture}`, remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
        messageTimestamp: 123,
        message: {
          extendedTextMessage: {
            text: 'confirmed',
            contextInfo: {
              stanzaId: 'original-id',
              participant: '15559998888@s.whatsapp.net',
              quotedMessage,
            },
          },
        },
      },
      chatId: '15551234567@s.whatsapp.net',
      senderId: '15550001111@s.whatsapp.net',
      senderNumber: '15550001111',
      botIds: ['15559998888@s.whatsapp.net'],
      downloadMedia: async () => Buffer.from(''),
    });
    assert.equal(event.quotedMessageId, 'original-id', fixture);
    assert.equal(event.hasQuotedMessage, true, fixture);
    if (fixture === 'document-with-caption envelope') {
      assert.equal(event.quotedText, 'the signed contract', fixture);
    } else {
      assert.equal(event.quotedText, 'Example appointment at 11:40', fixture);
    }
  }
  console.log('  ✓ quoted message text survives ephemeral/view-once/document envelopes');
}

{
  // Nested envelopes (ephemeral wrapping viewOnce wrapping the payload) and
  // the second envelope position: quoted text must resolve there as well.
  const quotedMessage = {
    ephemeralMessage: {
      message: {
        viewOnceMessageV2: {
          message: { extendedTextMessage: { text: 'Example appointment at 11:40' } },
        },
      },
    },
  };
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'reply-nested', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: {
        ephemeralMessage: {
          message: {
            extendedTextMessage: {
              text: 'confirmed',
              contextInfo: { stanzaId: 'original-id', participant: '15559998888@s.whatsapp.net', quotedMessage },
            },
          },
        },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    botIds: ['15559998888@s.whatsapp.net'],
    downloadMedia: async () => Buffer.from(''),
  });
  assert.equal(event.quotedMessageId, 'original-id');
  assert.equal(event.hasQuotedMessage, true);
  assert.equal(event.quotedText, 'Example appointment at 11:40');
  console.log('  ✓ nested envelopes: quote text resolves through both layers');
}

// -- associated child messages (HD second upload, motion-photo clip) ------
// Each case below prints its own line; the section fails once, at its end, so a
// run against a helper without the change shows every case that it misses.
const envelopeFailures = [];
const envelopeCase = async (name, fn) => {
  try {
    await fn();
    console.log(`  ✓ ${name}`);
  } catch (err) {
    const why = err.message.replace(/\s+/g, ' ').trim().slice(0, 160);
    envelopeFailures.push(`${name}: ${why}`);
    console.log(`  ✗ ${name}: ${why}`);
  }
};

await envelopeCase('a message with documentWithCaptionMessage and associatedChildMessage stays a document', async () => {
  // It stays what it was before associatedChildMessage was peeled: the
  // document. Baileys' normalizeMessageContent ranks the two the same way, so
  // the media downloadMedia fetches is the one the event describes.
  const dir = mkdtempSync(path.join(tmpdir(), 'wa-media-'));
  const downloaded = [];
  const event = await extractBridgeEvent({
    msg: {
      key: { id: 'both-envelopes', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: {
        documentWithCaptionMessage: {
          message: { documentMessage: { caption: 'the signed contract', fileName: 'contract.pdf', mimetype: 'application/pdf', url: 'https://mmg.whatsapp.net/doc' } },
        },
        associatedChildMessage: { message: { imageMessage: { mimetype: 'image/jpeg', url: 'https://mmg.whatsapp.net/hd' } } },
      },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15551234567@s.whatsapp.net',
    senderNumber: '15551234567',
    downloadMedia: async (m) => {
      downloaded.push(getContentType(extractMessageContent(m.message)));
      return Buffer.from('document-bytes');
    },
    cacheDirs: { image: dir, document: dir },
  });
  assert.equal(event.mediaType, 'document');
  assert.equal(event.nativeType, 'documentMessage');
  assert.equal(event.body, 'the signed contract');
  assert.deepEqual(downloaded, ['documentMessage']);
});

// WhatsApp sends some media as a second message wrapped in
// associatedChildMessage; the known cases are the HD copy of a photo or video
// and the clip of a motion photo. Without the unwrap the event has no body and
// no media, and bridge.js drops it as `ignored / empty`. The whole message goes
// to downloadMedia, as in bridge.js; Baileys' extractMessageContent must find
// the media inside.
for (const [label, type, associationType, child, prefix, ext] of [
  ['an HD image', 'image', 10, { imageMessage: { mimetype: 'image/jpeg', url: 'https://mmg.whatsapp.net/hd' } }, 'img_', '.jpg'],
  ['a motion-photo clip', 'video', 12, { videoMessage: { mimetype: 'video/mp4', url: 'https://mmg.whatsapp.net/clip' } }, 'vid_', '.mp4'],
]) {
  await envelopeCase(`associatedChildMessage holding ${label} yields a media event`, async () => {
    const dir = mkdtempSync(path.join(tmpdir(), 'wa-media-'));
    const downloaded = [];
    const event = await extractBridgeEvent({
      msg: {
        key: { id: `child-${type}`, remoteJid: '120363001234567890@g.us', participant: '15550001111@s.whatsapp.net', fromMe: false },
        messageTimestamp: 123,
        message: {
          messageContextInfo: { messageAssociation: { associationType, parentMessageKey: { id: `parent-${type}` } } },
          associatedChildMessage: { message: child },
        },
      },
      chatId: '120363001234567890@g.us',
      senderId: '15550001111@s.whatsapp.net',
      senderNumber: '15550001111',
      isGroup: true,
      downloadMedia: async (m) => {
        downloaded.push(getContentType(extractMessageContent(m.message)));
        return Buffer.from(`${type}-bytes`);
      },
      cacheDirs: { image: dir, document: dir },
    });
    assert.equal(event.hasMedia, true);
    assert.equal(event.mediaType, type);
    assert.equal(event.nativeType, `${type}Message`);
    assert.equal(event.body, `[${type} received]`);
    assert.deepEqual(downloaded, [`${type}Message`]);
    assert.equal(event.mediaUrls.length, 1);
    assert.ok(path.basename(event.mediaUrls[0]).startsWith(prefix) && event.mediaUrls[0].endsWith(ext));
    assert.equal(readFileSync(event.mediaUrls[0], 'utf8'), `${type}-bytes`);
  });
}

// An envelope whose inner message is unset: a decoded protobuf gives null
// there, not undefined. Such a message must stay an object, never become null:
// bridge.js reads messageContent.pollUpdateMessage right after
// getMessageContent, inside the messages.upsert handler.
const decoded = (message) => proto.Message.decode(proto.Message.encode(proto.Message.fromObject(message)).finish());
const emptyEnvelopeCases = [];
for (const envelope of ['ephemeralMessage', 'viewOnceMessage', 'viewOnceMessageV2', 'documentWithCaptionMessage', 'associatedChildMessage']) {
  emptyEnvelopeCases.push([`${envelope} with message: null`, { [envelope]: { message: null } }]);
  emptyEnvelopeCases.push([`${envelope} without inner message, decoded`, decoded({ [envelope]: {} })]);
}
emptyEnvelopeCases.push(['ephemeralMessage holding associatedChildMessage with message: null', { ephemeralMessage: { message: { associatedChildMessage: { message: null } } } }]);
emptyEnvelopeCases.push(['ephemeralMessage holding associatedChildMessage without inner message, decoded', decoded({ ephemeralMessage: { message: { associatedChildMessage: {} } } })]);
for (const [name, message] of emptyEnvelopeCases) {
  await envelopeCase(`${name}: an object, no media, empty body`, async () => {
    const msg = { key: { id: `empty-${name}`, remoteJid: '15551234567@s.whatsapp.net', fromMe: false }, messageTimestamp: 123, message };
    const content = getMessageContent(msg);
    assert.ok(content !== null && typeof content === 'object', `getMessageContent returned ${content}`);
    const event = await extractBridgeEvent({
      msg,
      chatId: '15551234567@s.whatsapp.net',
      senderId: '15551234567@s.whatsapp.net',
      senderNumber: '15551234567',
      downloadMedia: async () => { throw new Error('no media expected'); },
    });
    assert.equal(event.hasMedia, false);
    assert.equal(event.body, '');
  });
}
await envelopeCase('associatedChildMessage without inner message stays the message as it came', async () => {
  const message = { associatedChildMessage: { message: null } };
  assert.equal(getMessageContent({ message }), message);
});

assert.deepEqual(envelopeFailures, [], `envelope cases that failed:\n  ${envelopeFailures.join('\n  ')}`);

// -- every wrapper that carries a message reaches the agent; notices do not --
{
  const receive = async (message) => {
    const downloaded = [];
    const event = await extractBridgeEvent({
      msg: { key: { id: 'W1', remoteJid: '1@lid' }, message: decoded(message) },
      chatId: '1@lid', senderId: '1@lid', senderNumber: '1',
      // As in bridge.js: Baileys must find the media in what it is handed.
      downloadMedia: async (m) => { downloaded.push(getContentType(extractMessageContent(m.message))); return Buffer.from('x'); },
      writeMediaFile: ({ ext }) => `/cache/file${ext}`,
    });
    return { body: event.body, mediaType: event.mediaType, mediaUrls: event.mediaUrls, downloaded, quotedText: event.quotedText };
  };
  const text = { extendedTextMessage: { text: 'hi' } };
  const poll = { name: 'Lunch?', options: [{ optionName: 'a' }, { optionName: 'b' }] };
  const media = (fields) => ({ url: 'https://mmg.whatsapp.net/x', ...fields });

  for (const wrapper of ['groupMentionedMessage', 'botInvokeMessage', 'questionMessage']) {
    assert.equal((await receive({ [wrapper]: { message: text } })).body, 'hi', wrapper);
    assert.equal((await receive({ extendedTextMessage: { text: '?', contextInfo: { quotedMessage: { [wrapper]: { message: text } } } } })).quotedText, 'hi', wrapper);
  }
  for (const [message, mediaType, file, kind] of [
    [{ ptvMessage: media({ mimetype: 'video/mp4' }) }, 'video', '/cache/file.mp4', 'videoMessage'],
    [{ lottieStickerMessage: { message: { stickerMessage: media({ mimetype: 'application/was' }) } } }, 'sticker', '/cache/file.was', 'stickerMessage'],
    [{ groupMentionedMessage: { message: { imageMessage: media({}) } } }, 'image', '/cache/file.jpg', 'imageMessage'],
  ]) {
    const got = await receive(message);
    assert.deepEqual([got.mediaType, got.mediaUrls, got.downloaded], [mediaType, [file], [kind]]);
  }
  for (const message of [{ pollCreationMessageV4: { message: { pollCreationMessage: poll } } }, { pollCreationMessageV5: poll }]) {
    assert.equal((await receive(message)).body, '[Poll: Lunch? Options: a, b]');
  }
  const edit = { protocolMessage: { type: 14, editedMessage: text } };
  for (const notice of [
    edit, { editedMessage: { message: edit } }, { editedMessage: { message: text } },
    // An event's cover picture belongs to the event: it is no message of its own.
    { associatedChildMessage: { message: { imageMessage: media({}) } },
      messageContextInfo: { messageAssociation: { associationType: 3 } } },
    // A disappearing voice note is never saved.
    { viewOnceMessageV2Extension: { message: { audioMessage: media({ ptt: true, mimetype: 'audio/ogg' }) } } },
    { groupStatusMessageV2: { message: text } }, { albumMessage: { expectedImageCount: 2 } },
    { statusMentionMessage: { message: { protocolMessage: { type: 25 } } } },
  ]) {
    const got = await receive(notice);
    assert.deepEqual([got.body, got.mediaUrls, got.downloaded], ['', [], []], JSON.stringify(notice));
  }
  // The parent of an HD copy is named on whichever layer WhatsApp put it.
  const messageContextInfo = { messageAssociation: { associationType: 10, parentMessageKey: { id: 'sd' } } };
  const hd = { associatedChildMessage: { message: { imageMessage: media({}) } } };
  for (const message of [
    { ...hd, messageContextInfo }, { ephemeralMessage: { message: { ...hd, messageContextInfo } } },
    { associatedChildMessage: { message: { imageMessage: media({}), messageContextInfo } } },
  ]) assert.equal(duplicateMediaParentId({ message }), 'sd');
  console.log('  ✓ wrapped messages and round videos reach the agent; edits and notices do not');
}

// -- voice notes: only real Opus skips conversion -------------------------
{
  // Hand-built first Ogg pages: 27-byte header, one lacing byte, then the codec header.
  const page = (payload) => Buffer.concat([
    Buffer.from('OggS'), Buffer.alloc(22), Buffer.from([1, payload.length]), payload,
  ]);
  assert.equal(isOggOpus(page(Buffer.from('OpusHead\x01\x01'))), true);
  assert.equal(isOggOpus(page(Buffer.from('\x01vorbis\x00\x00', 'latin1'))), false,
    'Ogg/Vorbis behind a .ogg name must be converted, not sent as codecs=opus');
  assert.equal(isOggOpus(page(Buffer.from('\x7fFLAC\x01\x00', 'latin1'))), false);
  assert.equal(isOggOpus(Buffer.from('ID3\x04mp3-bytes-here-padding-padding', 'latin1')), false);
  console.log('  ✓ voice notes: Ogg/Vorbis and Ogg/FLAC are not mistaken for Opus');
}

{
  // reaction: target text comes from the message store when we have it
  const messageStore = createBoundedMessageStore(8);
  messageStore.remember({
    key: { id: 'outbound-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: true },
    message: { extendedTextMessage: { text: 'Deploy finished.' } },
  });
  messageStore.remember({
    key: { id: 'other-chat-1', remoteJid: '15559998888@s.whatsapp.net', fromMe: true },
    message: { extendedTextMessage: { text: 'Private note.' } },
  });
  const reactTo = (id) => extractBridgeEvent({
    msg: {
      key: { id: `reaction-${id}`, remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: { reactionMessage: { text: '👍', key: { id, remoteJid: '15551234567@s.whatsapp.net', fromMe: true } } },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    downloadMedia: async () => Buffer.from(''),
    messageStore,
  });

  const known = await reactTo('outbound-1');
  assert.equal(known.body, '[Reaction: 👍 to your message outbound-1]');
  assert.equal(known.quotedMessageId, 'outbound-1');
  assert.equal(known.quotedText, 'Deploy finished.');
  assert.equal(known.hasQuotedMessage, true);

  const unknown = await reactTo('evicted-1');
  assert.equal(unknown.quotedMessageId, null);
  assert.equal(unknown.quotedText, '');
  assert.equal(unknown.hasQuotedMessage, false);

  // a target from another chat must not leak into this one
  const foreign = await reactTo('other-chat-1');
  assert.equal(foreign.quotedText, '');
  assert.equal(foreign.hasQuotedMessage, false);
  console.log('  ✓ reaction: target text resolves from the message store, same chat only');
}

// -- a reaction says whether it was to the bot's own message ------------
{
  const group = '120363000000000000@g.us';
  const bot = '15559998888@s.whatsapp.net';
  const store = createBoundedMessageStore(8);
  store.remember({ key: { id: 'bot-msg', remoteJid: group, fromMe: true }, message: { conversation: 'dinner at 7?' } });
  store.remember({ key: { id: 'their-msg', remoteJid: group, fromMe: false, participant: '15550002222@s.whatsapp.net' }, message: { conversation: 'we won!' } });
  // Baileys has already turned the target key to our side (fromMe = the bot sent it).
  const react = (targetId, fromMe, participant) => extractBridgeEvent({
    msg: {
      key: { id: `reaction-${targetId}`, remoteJid: group, fromMe: false, participant: '15550001111@s.whatsapp.net' },
      messageTimestamp: 123,
      message: { reactionMessage: { text: '👍', key: { id: targetId, remoteJid: group, fromMe, participant } } },
    },
    chatId: group,
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    botIds: [bot],
    isGroup: true,
    downloadMedia: async () => Buffer.from(''),
    messageStore: store,
  });

  const own = await react('bot-msg', true, undefined);
  assert.equal(own.body, '[Reaction: 👍 to your message bot-msg]');
  assert.equal(own.nativeMetadata.reaction.fromMe, true);
  assert.equal(own.quotedParticipant, bot);

  const theirs = await react('their-msg', false, '15550002222@s.whatsapp.net');
  assert.equal(theirs.body, '[Reaction: 👍 to their-msg]');
  assert.equal(theirs.nativeMetadata.reaction.fromMe, false);
  assert.equal(theirs.quotedParticipant, '15550002222@s.whatsapp.net');

  // Not in the store: the body still says whose it was, and nothing is quoted.
  const unknownOwn = await react('old-bot-msg', true, undefined);
  assert.equal(unknownOwn.body, '[Reaction: 👍 to your message old-bot-msg]');
  assert.equal(unknownOwn.hasQuotedMessage, false);
  assert.equal(unknownOwn.quotedParticipant, null);
  console.log('  ✓ a reaction says whether it was to the bot\'s own message');
}

console.log('\n✅ All WhatsApp native bridge helper tests passed.');
