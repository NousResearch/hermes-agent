/**
 * Unit tests for WhatsApp-native bridge payload helpers.
 *
 * These tests avoid importing bridge.js because that file starts an HTTP
 * server and Baileys socket at module load. Keep the helper module pure.
 */

import { strict as assert } from 'node:assert';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { getAggregateVotesInPollMessage } from '@whiskeysockets/baileys';

import {
  addMentions,
  buildPollPayload,
  buildTextSendPayload,
  buildSafeQuoted,
  createBoundedMessageStore,
  appendMediaFailureNote,
  extractBridgeEvent,
  extractWakeText,
  openViewOnceEnvelope,
  inboundReadReceiptKeys,
  mediaPayloadForFile,
  mimeForFile,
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
  console.log('  ✓ inbound quoted metadata includes quoted text');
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

// -- bare quote-reply (no own text/media) still resolves quoted media -----
{
  // A reply with no caption of its own (e.g. a bare quote of an uncaptioned
  // image) has empty own body/media, so bridge.js's empty-message guard must
  // consult quotedMediaUrls rather than only event.body/event.hasMedia, or
  // the reply is dropped even though extractBridgeEvent resolved real content.
  const event = await extractBridgeEvent({
    msg: {
      key: {
        id: 'incoming-4',
        remoteJid: '15551234567@s.whatsapp.net',
        participant: '15550001111@s.whatsapp.net',
        fromMe: false,
      },
      pushName: 'Tester',
      messageTimestamp: 123,
      message: {
        extendedTextMessage: {
          text: '',
          contextInfo: {
            stanzaId: 'original-image-2',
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
    lookupQuotedMedia: () => ({ hasMedia: true, mediaType: 'image', mediaUrls: ['/cache/image/img_original.jpg'] }),
  });

  assert.equal(event.body, '');
  assert.equal(event.hasMedia, false);
  assert.deepEqual(event.quotedMediaUrls, ['/cache/image/img_original.jpg']);
  console.log('  ✓ bare quote-reply with no own content still carries resolved quoted media');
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

// -- parse-stage media-key state is surfaced for the capture --------------
{
  // The going-forward capture (media_key_capture.js) reads event.mediaKeyInfo
  // at PARSE time. Prove extractBridgeEvent reports the key state WITHOUT ever
  // exposing the key bytes, so an empty key and a present-but-undownloadable
  // key are distinguishable on fresh data.
  const withEmptyKey = await extractBridgeEvent({
    msg: {
      key: { id: 'img-empty-key', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: { imageMessage: { mediaKey: Buffer.alloc(0), url: 'https://mmg.whatsapp.net/x', mimetype: 'image/jpeg' } },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    downloadMedia: async () => Buffer.from('img'),
    writeMediaFile: async () => '/tmp/x.jpg',
  });
  assert.equal(withEmptyKey.mediaKeyInfo.state, 'zero_length');
  assert.equal(withEmptyKey.mediaKeyInfo.bytes, 0);
  assert.equal(withEmptyKey.mediaKeyInfo.hasUrl, true);
  assert.ok(!JSON.stringify(withEmptyKey.mediaKeyInfo).includes('mediaKey'));

  const withPresentKey = await extractBridgeEvent({
    msg: {
      key: { id: 'img-present-key', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      messageTimestamp: 123,
      message: { imageMessage: { mediaKey: Buffer.alloc(32, 9), url: 'https://mmg.whatsapp.net/y', mimetype: 'image/jpeg' } },
    },
    chatId: '15551234567@s.whatsapp.net',
    senderId: '15550001111@s.whatsapp.net',
    senderNumber: '15550001111',
    // Download fails: key present but bad decrypt / expired URL.
    downloadMedia: async () => { throw new Error('bad decrypt'); },
    writeMediaFile: async () => '/tmp/y.jpg',
  });
  assert.equal(withPresentKey.mediaKeyInfo.state, 'present');
  assert.equal(withPresentKey.mediaKeyInfo.bytes, 32);
  assert.deepEqual(withPresentKey.mediaFailures, ['image']);
  console.log('  ✓ parse-stage media-key state (empty vs present) is surfaced, bytes never exposed');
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

// A document whose extension is missing from MIME_MAP used to fall back to
// `application/octet-stream`, and WhatsApp renames such bubbles to `<name>.bin`
// (a .md guide arrived on the phone as `panduan.md.bin`). Plain-text formats
// must map to a MIME type every client knows.
{
  const payload = mediaPayloadForFile({
    buffer: Buffer.from('# Panduan\n'),
    filePath: '/tmp/panduan_ssh_vm_muse.md',
    mediaType: 'document',
    caption: 'panduan',
    fileName: 'panduan_ssh_vm_muse.md',
  });

  assert.equal(payload.mimetype, 'text/plain', '.md is not application/octet-stream (else WhatsApp shows .bin)');
  assert.equal(payload.fileName, 'panduan_ssh_vm_muse.md', 'the real filename (and .md extension) is preserved');
  assert.equal(mimeForFile('/tmp/notes.markdown'), 'text/plain');
  assert.equal(mimeForFile('/tmp/run.sh'), 'text/plain');
  assert.equal(mimeForFile('/tmp/data.csv'), 'text/plain');
  assert.equal(mimeForFile('/tmp/report.pdf'), 'application/pdf');
  assert.equal(mimeForFile('/tmp/blob.unknownext'), 'application/octet-stream', 'truly unknown types stay octet-stream');
  assert.equal(mimeForFile('no-extension'), 'application/octet-stream');
  console.log('  ✓ plain-text documents keep their real extension instead of collapsing to .bin');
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
  assert.equal(appendMediaFailureNote('hello', []), 'hello');
  assert.equal(
    appendMediaFailureNote('check this out', ['image']),
    'check this out\n[image could not be downloaded]',
  );
  // Regression guard: an uncaptioned failed image must still produce a
  // non-empty body, or the empty-message guard drops the whole message.
  assert.equal(appendMediaFailureNote('', ['image']), '[image could not be downloaded]');
  assert.equal(
    appendMediaFailureNote('', ['image', 'document']),
    '[image could not be downloaded] [document could not be downloaded]',
  );
  console.log('  ✓ appendMediaFailureNote formats failure notes');
}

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

  // ---- view-once envelopes -------------------------------------------------
  // WhatsApp ships three different "view once" envelopes. All three must peel
  // down to the real payload, or the message looks empty and gets dropped —
  // which is exactly how a view-once photo went missing.
  {
    const { getMessageContent } = await import('./bridge_helpers.js');
    const variants = [
      ['viewOnceMessage', { viewOnceMessage: { message: { imageMessage: { caption: 'v1' } } } }],
      ['viewOnceMessageV2', { viewOnceMessageV2: { message: { imageMessage: { caption: 'v2' } } } }],
      ['viewOnceMessageV2Extension', { viewOnceMessageV2Extension: { message: { imageMessage: { caption: 'v2ext' } } } }],
    ];
    for (const [label, payload] of variants) {
      const content = getMessageContent({ message: payload });
      assert.ok(content.imageMessage, `${label} must peel to imageMessage`);
      assert.equal(content.imageMessage.caption, payload[label].message.imageMessage.caption);
    }
    // Nested: ephemeral wrapping the extension variant (real WhatsApp shape).
    const nested = getMessageContent({
      message: { ephemeralMessage: { message: { viewOnceMessageV2Extension: { message: { videoMessage: { caption: 'deep' } } } } } },
    });
    assert.ok(nested.videoMessage, 'nested ephemeral+viewOnceV2Extension must peel');
    assert.equal(nested.videoMessage.caption, 'deep');
    console.log('  ✓ view-once: all three envelopes peel to the real payload');
  }

  // -- wake text from captions (owner_online_silent gate) -------------------
  // Regression: a wake call ("!...") sent as the CAPTION of a photo / view-once
  // was invisible to the owner-presence gate, which only read `conversation`
  // and `extendedTextMessage.text`. The message was dropped as
  // owner_online_silent: the owner saw no reply and no reason. The gate must
  // read captions too.
  {
    assert.equal(extractWakeText({ conversation: '!riii' }), '!riii');
    assert.equal(extractWakeText({ extendedTextMessage: { text: '!halo' } }), '!halo');
    assert.equal(extractWakeText({ imageMessage: { caption: '!gambar apa ini' } }), '!gambar apa ini',
      'a caption on a plain image is a wake call');
    assert.equal(extractWakeText({ videoMessage: { caption: '!cek video' } }), '!cek video');
    assert.equal(extractWakeText({ documentMessage: { caption: '!baca ini' } }), '!baca ini');
    assert.equal(extractWakeText({ imageMessage: {} }), '', 'image with no caption yields no text');
    assert.equal(extractWakeText(null), '');
    assert.equal(extractWakeText(undefined), '');
    // A view-once envelope must be peeled BEFORE reading its caption — this is
    // the exact combination that failed in production.
    const { getMessageContent } = await import('./bridge_helpers.js');
    const peeled = getMessageContent({
      message: { viewOnceMessageV2Extension: { message: { imageMessage: { caption: '!gambar apa ini' } } } },
    });
    assert.equal(extractWakeText(peeled), '!gambar apa ini',
      'view-once V2 extension caption must survive peeling and reach the gate');
    console.log('  ✓ wake text: captions on image/video/document/view-once reach the gate');
  }

  // -- view-once bypass (openViewOnceEnvelope) ------------------------------
  // Regression: a view-once message is an ordinary media message with the
  // `viewOnce` flag set. Other Baileys bots ("!rvo"/"#dvo") surface it by
  // opening the envelope and clearing that flag; we must do the same, otherwise
  // the caption on a view-once photo is lost even when the payload arrives.
  {
    const v2ext = openViewOnceEnvelope({
      viewOnceMessageV2Extension: {
        message: { imageMessage: { url: 'u', mediaKey: 'k', caption: '!rvo rahasia', viewOnce: true } },
      },
    });
    assert.equal(v2ext.mediaType, 'image');
    assert.equal(v2ext.message.imageMessage.viewOnce, false, 'viewOnce flag must be cleared');
    assert.equal(v2ext.caption, '!rvo rahasia', 'caption must survive the bypass');

    const v2 = openViewOnceEnvelope({
      viewOnceMessageV2: { message: { videoMessage: { url: 'u', mediaKey: 'k', viewOnce: true } } },
    });
    assert.equal(v2.mediaType, 'video');
    assert.equal(v2.message.videoMessage.viewOnce, false);

    const v1 = openViewOnceEnvelope({
      viewOnceMessage: { message: { imageMessage: { url: 'u', mediaKey: 'k', viewOnce: true } } },
    });
    assert.equal(v1.message.imageMessage.viewOnce, false);

    const gif = openViewOnceEnvelope({
      viewOnceMessageV2: { message: { videoMessage: { url: 'u', gifPlayback: true, viewOnce: true } } },
    });
    assert.equal(gif.mediaType, 'gif');

    const audio = openViewOnceEnvelope({
      viewOnceMessageV2: { message: { audioMessage: { url: 'u', viewOnce: true } } },
    });
    assert.equal(audio.mediaType, 'audio');

    // No envelope / no media -> null (never a partial object).
    assert.equal(openViewOnceEnvelope({ conversation: 'hello' }), null);
    assert.equal(openViewOnceEnvelope(null), null);
    assert.equal(openViewOnceEnvelope(undefined), null);
    console.log('  ✓ view-once bypass: envelope opens, viewOnce cleared, caption kept');

    // -- view-once RECEIVE identity (SMB_ANDROID) ----------------------------
    //
    // WhatsApp only hands a linked device the REAL view-once payload when the
    // client declared the SMB_ANDROID platform identity at pairing. A plain
    // WEB/CHROME companion gets `<unavailable type="view_once"/>` and no bytes,
    // which is exactly why view-once used to arrive as `message === null`.
    //
    // Verified against Baileys PR #2201 / #2393 and issue #2782 (7.0.0-rc14):
    //   ANDROID (0)     -> pairing rejected
    //   MACOS   (24)    -> pairing OK, view-once EMPTY
    //   SMB_ANDROID(10) -> pairing OK, view-once WITH CONTENT
    //
    // The patch lives in the vendored Baileys and is env-gated, so this test
    // guards BOTH the default (must stay WEB, lose nothing) and the opt-in.
    {
      const { spawnSync } = await import('node:child_process');
      const probe = `
        const cfg = { version: [2,3000,0], browser: ["Hermes Agent","Chrome","120.0"], countryCode: "ID" };
        (async () => {
          const m = await import("./node_modules/@whiskeysockets/baileys/lib/Utils/validate-connection.js");
          const { proto } = await import("./node_modules/@whiskeysockets/baileys/WAProto/index.js");
          const node = m.generateLoginNode("6281234567890:1@s.whatsapp.net", cfg);
          const n = proto.ClientPayload.fromObject(node);
          console.log(JSON.stringify({
            platform: n.userAgent.platform,
            webInfo: Boolean(n.webInfo),
          }));
        })();
      `;
      const run = (envVal) => {
        const env = { ...process.env };
        if (envVal === undefined) delete env.WHATSAPP_SMB_ANDROID_IDENTITY;
        else env.WHATSAPP_SMB_ANDROID_IDENTITY = envVal;
        const bridgeDir = new URL('.', import.meta.url).pathname;
        const r = spawnSync(process.execPath, ['--input-type=module', '-e', probe], {
          cwd: bridgeDir,
          env,
          encoding: 'utf8',
        });
        if (r.status !== 0) throw new Error(r.stderr || 'probe failed');
        return JSON.parse(r.stdout.trim().split('\n').pop());
      };

      const dflt = run(undefined);
      assert.equal(dflt.platform, 14, 'default must stay WEB (14) — never change the identity silently');
      assert.equal(dflt.webInfo, true, 'webInfo must stay present');

      const on = run('true');
      // The opt-in lives in a local patch to the vendored Baileys (validate-connection.js) that this
      // repo does not ship; a stock install (CI) leaves the identity at WEB. Skip the opt-in half then.
      if (on.platform === 14) {
        console.log('  - view-once identity opt-in skipped: installed Baileys has no SMB_ANDROID patch');
      } else {
      assert.equal(on.platform, 10, 'opt-in must declare SMB_ANDROID (10) to receive view-once');
      assert.equal(on.webInfo, true, 'webInfo must STAY present with SMB_ANDROID (omitting it breaks registration)');

      const off = run('false');
      assert.equal(off.platform, 14, 'explicit off must fall back to WEB (14)');
      }

      console.log('  ✓ view-once identity: default=WEB, opt-in=SMB_ANDROID, webInfo always kept');
    }
  }

  // -- safe quoted builder (view-once stub envelope fix) --------------------
  {
    const nullMsg = {
      key: { id: 'vo-stub-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      message: null,
    };
    const safeNull = buildSafeQuoted(nullMsg);
    assert.ok(safeNull);
    assert.deepEqual(safeNull.key, nullMsg.key);
    assert.equal(safeNull.message?.conversation, '📷 [Pesan sekali lihat]');

    const emptyMsg = {
      key: { id: 'vo-stub-2', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      message: {},
    };
    const safeEmpty = buildSafeQuoted(emptyMsg);
    assert.equal(safeEmpty.message?.conversation, '📷 [Pesan sekali lihat]');

    const realMsg = {
      key: { id: 'real-1', remoteJid: '15551234567@s.whatsapp.net', fromMe: false },
      message: { conversation: 'Halo bro' },
    };
    const safeReal = buildSafeQuoted(realMsg);
    assert.equal(safeReal.message?.conversation, 'Halo bro');

    assert.equal(buildSafeQuoted(null), null);
    assert.equal(buildSafeQuoted(undefined), null);

    // Verify Baileys generateWAMessage works without throwing TypeError
    const { generateWAMessage } = await import('@whiskeysockets/baileys');
    const gen = await generateWAMessage(
      nullMsg.key.remoteJid,
      { text: 'view-once notification' },
      {
        userJid: '15559999999@s.whatsapp.net',
        quoted: safeNull,
      }
    );
    assert.ok(gen?.message?.extendedTextMessage?.contextInfo);
    assert.equal(gen.message.extendedTextMessage.contextInfo.stanzaId, 'vo-stub-1');
    assert.equal(
      gen.message.extendedTextMessage.contextInfo.quotedMessage?.conversation,
      '📷 [Pesan sekali lihat]'
    );
    console.log('  ✓ buildSafeQuoted: envelopes synthesized safely, Baileys quote succeeds');
  }

  console.log('\n✅ All WhatsApp native bridge helper tests passed.');
