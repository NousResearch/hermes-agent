// Unit tests (no Baileys, no network) for quoted-media recovery planning:
// a quoted view-once copy whose url/directPath WhatsApp withheld must route
// to a media-retry re-upload when its mediaKey survived, and must surface as
// honestly unrecoverable (not a generic "quote it again") when it did not.
import {
  describeMediaDownloadFields,
  planQuotedMediaDownload,
  extractBridgeEvent,
} from './bridge_helpers.js';

let pass = 0, fail = 0;
function check(name, cond, extra = '') {
  if (cond) { pass++; console.log(`PASS ${name}`); }
  else { fail++; console.log(`FAIL ${name} ${extra}`); }
}

const key32 = Buffer.alloc(32, 7);

// --- describeMediaDownloadFields -------------------------------------------
check('fields: full media', (() => {
  const f = describeMediaDownloadFields({ url: 'https://mmg.whatsapp.net/x', directPath: '/o1/v/x.enc', mediaKey: key32, viewOnce: true });
  return f.hasUrl && f.hasDirectPath && f.keyState === 'present' && f.viewOnce;
})());
check('fields: empty-string url is not usable', (() => {
  const f = describeMediaDownloadFields({ url: '', mediaKey: key32 });
  return !f.hasUrl && !f.hasDirectPath && f.keyState === 'present';
})());
check('fields: string mediaKey present', describeMediaDownloadFields({ mediaKey: 'A'.repeat(44) }).keyState === 'present');
check('fields: empty buffer key is empty', describeMediaDownloadFields({ mediaKey: Buffer.alloc(0) }).keyState === 'empty');
check('fields: missing key is absent', describeMediaDownloadFields({}).keyState === 'absent');
check('fields: null media tolerated', describeMediaDownloadFields(null).keyState === 'absent');

// --- planQuotedMediaDownload ------------------------------------------------
check('plan: url -> direct', planQuotedMediaDownload({ url: 'https://mmg.whatsapp.net/x', mediaKey: key32 }).action === 'direct');
check('plan: directPath only -> direct', planQuotedMediaDownload({ directPath: '/o1/v/x.enc', mediaKey: key32 }).action === 'direct');
check('plan: thumbnailDirectPath only -> direct', planQuotedMediaDownload({ thumbnailDirectPath: '/o1/v/t.enc', mediaKey: key32 }).action === 'direct');
check('plan: withheld fields + mediaKey -> reupload', planQuotedMediaDownload({ url: '', mediaKey: key32, viewOnce: true }).action === 'reupload');
check('plan: withheld fields, no key -> unrecoverable', planQuotedMediaDownload({ url: '', viewOnce: true }).action === 'unrecoverable');
check('plan: empty key -> unrecoverable', planQuotedMediaDownload({ mediaKey: Buffer.alloc(0) }).action === 'unrecoverable');
check('plan: null -> unrecoverable', planQuotedMediaDownload(null).action === 'unrecoverable');

// --- extractBridgeEvent: unrecoverable quoted view-once ---------------------
const quoteMsg = {
  key: { remoteJid: '120363328477124938@g.us', id: 'QUOTE1', participant: '6281234567890@s.whatsapp.net', fromMe: false },
  messageTimestamp: 1796230592,
  message: {
    extendedTextMessage: {
      text: 'jarvis kirim ulang media ini',
      contextInfo: {
        stanzaId: 'VO1',
        participant: '6289999999999@s.whatsapp.net',
        quotedMessage: {
          viewOnceMessageV2: {
            message: { imageMessage: { viewOnce: true, url: '', mimetype: 'image/jpeg' } },
          },
        },
      },
    },
  },
};

let seenMeta = null;
const unrecoverableEvent = await extractBridgeEvent({
  msg: quoteMsg,
  chatId: '120363328477124938@g.us',
  senderId: '6281234567890@s.whatsapp.net',
  senderNumber: '6281234567890',
  botIds: ['6289999999999@s.whatsapp.net'],
  isGroup: true,
  lookupQuotedMedia: async (chatId, messageId, quotedContent, meta) => {
    seenMeta = meta;
    return { hasMedia: false, mediaUrls: [], body: '', unrecoverable: true, unrecoverableReason: 'view_once_fields_withheld' };
  },
});
check('event: quotedMeta carries participant', seenMeta?.participant === '6289999999999@s.whatsapp.net', JSON.stringify(seenMeta));
check('event: quotedMeta fromMe when participant is the bot/owner id', seenMeta?.fromMe === true, JSON.stringify(seenMeta));
check('event: unrecoverable flagged', unrecoverableEvent.quotedMediaUnrecoverable === true);
check('event: honest note in quotedText', /could not be recovered/.test(unrecoverableEvent.quotedText || ''), unrecoverableEvent.quotedText);
check('event: no quoted media urls on unrecoverable', (unrecoverableEvent.quotedMediaUrls || []).length === 0);

// Recovered media still flows through unchanged.
const recoveredEvent = await extractBridgeEvent({
  msg: quoteMsg,
  chatId: '120363328477124938@g.us',
  senderId: '6281234567890@s.whatsapp.net',
  senderNumber: '6281234567890',
  botIds: ['6289999999999@s.whatsapp.net'],
  isGroup: true,
  lookupQuotedMedia: async () => ({ hasMedia: true, mediaUrls: ['/tmp/img_x.jpg'], mediaType: 'image', body: '' }),
});
check('event: recovered media urls pass through', recoveredEvent.quotedMediaUrls?.[0] === '/tmp/img_x.jpg');
check('event: recovered media not flagged unrecoverable', recoveredEvent.quotedMediaUnrecoverable === false);

console.log(`\n${pass} pass, ${fail} fail`);
process.exit(fail ? 1 : 0);
