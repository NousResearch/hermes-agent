/**
 * Unit tests for the persistent chat-history store.
 * Run: node chat_history.test.mjs
 */

import assert from 'assert';
import { mkdtempSync, rmSync, readdirSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import path from 'path';

import {
  createHistoryStore,
  normalizeChatKey,
  historyText,
  extractMessageText,
  extractMessageMediaType,
  unwrapMessage,
} from './chat_history.js';

let passed = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`  ✓ ${name}`);
    passed++;
  } catch (err) {
    console.error(`  ✗ ${name}\n    ${err.message}`);
    process.exitCode = 1;
  }
}

console.log('chat_history.js');

function withDir(fn) {
  const dir = mkdtempSync(path.join(tmpdir(), 'hist-'));
  try { fn(dir); } finally { rmSync(dir, { recursive: true, force: true }); }
}

// ---- normalizeChatKey -------------------------------------------------------

test('strips the device suffix and the @server tail', () => {
  assert.strictEqual(normalizeChatKey('628111:12@s.whatsapp.net'), '628111');
  assert.strictEqual(normalizeChatKey('999@lid'), '999');
  assert.strictEqual(normalizeChatKey('628111'), '628111');
});

test('a crafted id cannot escape the store directory', () => {
  // Path traversal and separators are refused outright, so a crafted chat id
  // fails loudly instead of resolving to a file outside the store.
  assert.strictEqual(normalizeChatKey('../../etc/passwd'), '');
  assert.strictEqual(normalizeChatKey('628111/../../x'), '');
  assert.strictEqual(normalizeChatKey('..'), '');
  assert.strictEqual(normalizeChatKey('628111\\..\\x'), '');
  assert.ok(!normalizeChatKey('a/../../b').includes('/'));
});

test('empty-ish input normalises to empty string', () => {
  for (const bad of [undefined, null, '', '   ', '@s.whatsapp.net']) {
    assert.strictEqual(normalizeChatKey(bad), '');
  }
});

// ---- historyText ------------------------------------------------------------

test('historyText prefers the body, else the media marker', () => {
  assert.strictEqual(historyText({ body: 'halo' }), 'halo');
  assert.strictEqual(historyText({ body: '', mediaType: 'image' }), '[image]');
  assert.strictEqual(historyText(null), '');
});

// ---- append / read ----------------------------------------------------------

test('THE FIX: a message written is readable back', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('628111@s.whatsapp.net', { id: 'm1', ts: 1000, body: 'pesan pertama' });
    const rows = h.read('628111');
    assert.strictEqual(rows.length, 1);
    assert.strictEqual(rows[0].body, 'pesan pertama');
  });
});

test('the transcript SURVIVES a restart (new store, same dir)', () => {
  withDir((dir) => {
    const a = createHistoryStore({ dir });
    a.append('628111', { id: 'm1', ts: 1000, body: 'sebelum restart' });
    const b = createHistoryStore({ dir });
    const rows = b.read('628111');
    assert.strictEqual(rows.length, 1);
    assert.strictEqual(rows[0].body, 'sebelum restart');
  });
});

test('a LID, a JID and a bare number all reach the same transcript', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('628111@s.whatsapp.net', { id: 'm1', ts: 1000, body: 'satu' });
    assert.strictEqual(h.read('628111').length, 1, 'bare number');
    assert.strictEqual(h.read('628111@lid').length, 1, 'lid');
    assert.strictEqual(h.read('628111:12@s.whatsapp.net').length, 1, 'device suffix');
  });
});

test('THE LID FIX: a LID and its phone number share ONE transcript', () => {
  withDir((dir) => {
    // WhatsApp may deliver the same conversation under either form. Without
    // canonicalization the transcript split into two files and "baca chat si X"
    // showed only half the conversation.
    const lidToPhone = { '99179921686567': '6281772314507' };
    const h = createHistoryStore({ dir, canonicalize: (id) => lidToPhone[id] || id });
    h.append('99179921686567@lid', { id: 'm1', ts: 1000, body: 'lewat LID' });
    h.append('6281772314507@s.whatsapp.net', { id: 'm2', ts: 2000, body: 'lewat nomor' });
    const rows = h.read('6281772314507');
    assert.strictEqual(rows.length, 2, 'both forms in one transcript');
    assert.deepStrictEqual(rows.map((r) => r.body), ['lewat LID', 'lewat nomor']);
    // And a LID lookup finds the same conversation.
    assert.strictEqual(h.read('99179921686567').length, 2, 'lid lookup');
  });
});

test('read returns chronological order (oldest first), newest last', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('c', { id: 'm2', ts: 2000, body: 'dua' });
    h.append('c', { id: 'm1', ts: 1000, body: 'satu' });
    h.append('c', { id: 'm3', ts: 3000, body: 'tiga' });
    const bodies = h.read('c').map((r) => r.body);
    assert.deepStrictEqual(bodies, ['satu', 'dua', 'tiga']);
  });
});

test('limit keeps the NEWEST N, not the oldest', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    for (let i = 1; i <= 10; i++) h.append('c', { id: `m${i}`, ts: i * 1000, body: `p${i}` });
    const rows = h.read('c', { limit: 3 });
    assert.deepStrictEqual(rows.map((r) => r.body), ['p8', 'p9', 'p10']);
  });
});

test('a duplicate message id is replaced, never doubled', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('c', { id: 'm1', ts: 1000, body: 'asli' });
    h.append('c', { id: 'm1', ts: 1000, body: 'diedit' });
    const rows = h.read('c');
    assert.strictEqual(rows.length, 1);
    assert.strictEqual(rows[0].body, 'diedit');
  });
});

test('per-chat cap keeps memory and disk bounded', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir, perChatLimit: 5, compactFactor: 2 });
    for (let i = 1; i <= 30; i++) h.append('c', { id: `m${i}`, ts: i, body: `p${i}` });
    const rows = h.read('c', { limit: 100 });
    assert.ok(rows.length <= 5, `expected <=5 rows, got ${rows.length}`);
    assert.strictEqual(rows[rows.length - 1].body, 'p30', 'newest kept');
  });
});

test('before: returns only messages older than a timestamp', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    for (let i = 1; i <= 5; i++) h.append('c', { id: `m${i}`, ts: i * 1000, body: `p${i}` });
    const rows = h.read('c', { limit: 10, before: 3500 });
    assert.deepStrictEqual(rows.map((r) => r.body), ['p1', 'p2', 'p3']);
  });
});

test('chats() lists stored transcripts, newest activity first', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('111', { id: 'a', ts: 1000, body: 'x' });
    h.append('222', { id: 'b', ts: 5000, body: 'y' });
    const list = h.chats();
    assert.strictEqual(list.length, 2);
    assert.strictEqual(list[0].chatId, '222', 'newest first');
    assert.strictEqual(list[0].count, 1);
  });
});

test('an unknown chat reads as empty, not an error', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    assert.deepStrictEqual(h.read('999'), []);
    assert.deepStrictEqual(h.chats(), []);
  });
});

test('a corrupt line is skipped, the rest still reads', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('c', { id: 'm1', ts: 1000, body: 'bagus' });
    writeFileSync(path.join(dir, 'c.jsonl'), '{"id":"m1","ts":1000,"body":"bagus"}\n{rusak\n', 'utf8');
    const rows = h.read('c');
    assert.strictEqual(rows.length, 1);
    assert.strictEqual(rows[0].body, 'bagus');
  });
});

test('media with no caption is still recorded (as a marker)', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('c', { id: 'm1', ts: 1000, body: '', mediaType: 'image' });
    assert.strictEqual(h.read('c')[0].mediaType, 'image');
    assert.strictEqual(historyText(h.read('c')[0]), '[image]');
  });
});

test('clear() removes one chat only', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    h.append('111', { id: 'a', ts: 1, body: 'x' });
    h.append('222', { id: 'b', ts: 2, body: 'y' });
    assert.strictEqual(h.clear('111'), true);
    assert.deepStrictEqual(h.read('111'), []);
    assert.strictEqual(h.read('222').length, 1);
  });
});

test('junk input never throws', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    assert.strictEqual(h.append('', { id: 'x' }), false);
    assert.strictEqual(h.append('c', null), false);
    assert.deepStrictEqual(h.read(''), []);
    assert.deepStrictEqual(h.read(undefined), []);
  });
});

test('no stray .tmp files are left behind', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    for (let i = 1; i <= 20; i++) h.append('c', { id: `m${i}`, ts: i, body: `p${i}` });
    const tmp = readdirSync(dir).filter((f) => f.endsWith('.tmp'));
    assert.deepStrictEqual(tmp, []);
  });
});

// ---- extractMessageText / extractMessageMediaType ---------------------------

test('extracts plain conversation and extendedTextMessage', () => {
  assert.strictEqual(extractMessageText({ message: { conversation: 'Halo' } }), 'Halo');
  assert.strictEqual(extractMessageText({ message: { extendedTextMessage: { text: 'Link: https://example.com' } } }), 'Link: https://example.com');
  assert.strictEqual(extractMessageMediaType({ message: { extendedTextMessage: { text: 'Link' } } }), '');
});

test('extracts reply message text and quotes', () => {
  const reply = {
    message: {
      extendedTextMessage: {
        text: 'Balasan',
        contextInfo: { quotedMessage: { conversation: 'Asli' } },
      },
    },
  };
  assert.strictEqual(extractMessageText(reply), 'Balasan');

  const emptyReply = {
    message: {
      extendedTextMessage: {
        text: '',
        contextInfo: { quotedMessage: { conversation: 'Asli yang di-quote' } },
      },
    },
  };
  assert.strictEqual(extractMessageText(emptyReply), 'Asli yang di-quote');
});

test('extracts edited messages across protocolMessage and editedMessage envelopes', () => {
  const protoEdit = {
    message: {
      protocolMessage: {
        key: { id: 'orig-1' },
        type: 14,
        editedMessage: { conversation: 'Koreksi pesan' },
      },
    },
  };
  assert.strictEqual(extractMessageText(protoEdit), 'Koreksi pesan');

  const envelopeEdit = {
    message: {
      editedMessage: {
        message: { extendedTextMessage: { text: 'Koreksi future proof' } },
      },
    },
  };
  assert.strictEqual(extractMessageText(envelopeEdit), 'Koreksi future proof');
});

test('extracts media captions and marks media type correctly', () => {
  assert.strictEqual(extractMessageText({ message: { imageMessage: { caption: 'Foto' } } }), 'Foto');
  assert.strictEqual(extractMessageMediaType({ message: { imageMessage: { caption: 'Foto' } } }), 'image');
  assert.strictEqual(extractMessageText({ message: { imageMessage: {} } }), '');
  assert.strictEqual(extractMessageMediaType({ message: { stickerMessage: {} } }), 'sticker');
  assert.strictEqual(extractMessageMediaType({ message: { audioMessage: { ptt: true } } }), 'ptt');
});

test('extracts interactive button responses', () => {
  assert.strictEqual(extractMessageText({ message: { buttonsResponseMessage: { selectedDisplayText: 'OK' } } }), 'OK');
  assert.strictEqual(extractMessageText({ message: { templateButtonReplyMessage: { selectedDisplayText: 'Lanjut' } } }), 'Lanjut');
});

test('extracts content-bearing interactive inbound messages (buttons, list, template)', () => {
  assert.strictEqual(
    extractMessageText({ message: { buttonsMessage: { contentText: 'Pilih tombol berikut' } } }),
    'Pilih tombol berikut',
  );
  assert.strictEqual(
    extractMessageText({ message: { listMessage: { title: 'Daftar Menu Pilihan' } } }),
    'Daftar Menu Pilihan',
  );
  assert.strictEqual(
    extractMessageText({ message: { templateMessage: { hydratedTemplate: { hydratedContentText: 'Promo Hari Ini' } } } }),
    'Promo Hari Ini',
  );
});

test('typed messages with top-level quotedMessage preserve their own content', () => {
  const locWithQuote = {
    message: {
      locationMessage: { name: 'Cafe Monas' },
      contextInfo: { quotedMessage: { conversation: 'ORIG_TEXT' } },
    },
  };
  assert.strictEqual(extractMessageText(locWithQuote), 'Cafe Monas');

  const pollWithQuote = {
    message: {
      pollCreationMessage: { name: 'Makan siang?' },
      contextInfo: { quotedMessage: { conversation: 'ORIG_TEXT' } },
    },
  };
  assert.strictEqual(extractMessageText(pollWithQuote), 'Makan siang?');

  const contactWithQuote = {
    message: {
      contactMessage: { displayName: 'Budi' },
      contextInfo: { quotedMessage: { conversation: 'ORIG_TEXT' } },
    },
  };
  assert.strictEqual(extractMessageText(contactWithQuote), 'Budi');
});

test('purely empty envelopes yield empty text and empty mediaType', () => {
  for (const empty of [null, undefined, {}, { message: null }, { message: {} }, { message: { protocolMessage: { type: 0 } } }]) {
    assert.strictEqual(extractMessageText(empty), '');
    assert.strictEqual(extractMessageMediaType(empty), '');
  }
});

test('append rejects purely empty envelopes (no text and no media)', () => {
  withDir((dir) => {
    const h = createHistoryStore({ dir });
    assert.strictEqual(h.append('c', { id: 'e1', body: '', mediaType: '' }), false);
    assert.strictEqual(h.append('c', { id: 'e2', body: '   ', mediaType: '' }), false);
    assert.strictEqual(h.read('c').length, 0);

    assert.strictEqual(h.append('c', { id: 'v1', body: 'ada teks' }), true);
    assert.strictEqual(h.append('c', { id: 'v2', body: '', mediaType: 'image' }), true);
    assert.strictEqual(h.read('c').length, 2);
  });
});

console.log(`\n✅ chat_history: ${passed} assertions passed.`);
