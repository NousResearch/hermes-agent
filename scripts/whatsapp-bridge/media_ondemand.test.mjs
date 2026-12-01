// Unit test (Iris-local, no Baileys, no network) for media_ondemand.js.
import { mkdtempSync, readFileSync, existsSync, readdirSync } from 'fs';
import { tmpdir } from 'os';
import path from 'path';
import { createMediaOnDemand, mediaKeyToBase64, mediaKeyFromBase64 } from './media_ondemand.js';
import { defaultWriteMediaFile, mediaExtForMime } from './bridge_helpers.js';

let pass = 0, fail = 0;
function check(name, cond, extra = '') {
  if (cond) { pass++; console.log(`PASS ${name}`); }
  else { fail++; console.log(`FAIL ${name} ${extra}`); }
}

const dir = mkdtempSync(path.join(tmpdir(), 'media-ondemand-test-'));
const cacheDir = path.join(dir, 'cache');
let nowMs = Date.parse('2026-11-27T12:00:00+07:00');
const store = createMediaOnDemand({
  dir: path.join(dir, 'wa'),
  documentCacheDir: cacheDir,
  imageCacheDir: cacheDir,
  audioCacheDir: cacheDir,
  now: () => nowMs,
});
store.load();

const key32 = Buffer.alloc(32, 7);
const docMsg = {
  key: { remoteJid: '120363411917935054@g.us', id: 'TESTDOC1', participant: '6281234567890@s.whatsapp.net', fromMe: false },
  messageTimestamp: Math.floor(nowMs / 1000) - 60,
  message: { documentMessage: { mimetype: 'application/pdf', fileName: 'Uji OnDemand.pdf', fileLength: 1234, mediaKey: key32, url: 'https://mmg.whatsapp.net/test', directPath: '/o1/v/t62.7119-24/1234567890.enc' } },
};
const imgMsg = {
  key: { remoteJid: '628999888777@s.whatsapp.net', id: 'TESTIMG1', participant: '628999888777@s.whatsapp.net', fromMe: false },
  messageTimestamp: Math.floor(nowMs / 1000) - 30,
  message: { imageMessage: { mimetype: 'image/jpeg', mediaKey: key32, url: 'https://mmg.whatsapp.net/img' } },
};
const noKeyMsg = {
  key: { remoteJid: '120363411917935054@g.us', id: 'TESTDOC2', participant: '6281234567890@s.whatsapp.net', fromMe: false },
  messageTimestamp: Math.floor(nowMs / 1000) - 10,
  message: { documentMessage: { mimetype: 'application/pdf', fileName: 'Tanpa Kunci.pdf', fileLength: 99 } },
};
const captionDocMsg = {
  key: { remoteJid: '120363411917935054@g.us', id: 'TESTDOC3', participant: '6281234567890@s.whatsapp.net', fromMe: false },
  messageTimestamp: Math.floor(nowMs / 1000) - 5,
  message: { documentWithCaptionMessage: { message: { documentMessage: { mimetype: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', fileName: 'Laporan.docx', fileLength: 555, mediaKey: key32, url: 'https://mmg.whatsapp.net/docx', directPath: '/o1/v/t62.7119-24/abcdef.enc' } } } },
};
const textMsg = {
  key: { remoteJid: '120363411917935054@g.us', id: 'TEXTT1', participant: '6281234567890@s.whatsapp.net', fromMe: false },
  messageTimestamp: Math.floor(nowMs / 1000),
  message: { conversation: 'halo' },
};

// 1. capture
const c1 = store.capture(docMsg, { source: 'upsert' });
check('capture doc returns public row, no key leaked', c1 && c1.messageId === 'TESTDOC1' && !('mediaKey' in c1) && !('url' in c1) && c1.keyStatus === 'available' && c1.fileName === 'Uji OnDemand.pdf');
const c2 = store.capture(imgMsg, { source: 'upsert' });
check('capture image (all types captured)', c2 && c2.mediaType === 'image');
const c3 = store.capture(noKeyMsg, { source: 'upsert' });
check('capture no-key doc recorded as no_key', c3 && c3.keyStatus === 'no_key');
const c4 = store.capture(captionDocMsg, { source: 'history_sync' });
check('capture documentWithCaptionMessage unwrapped', c4 && c4.mediaType === 'document' && c4.fileName === 'Laporan.docx');
check('capture text returns null', store.capture(textMsg, { source: 'upsert' }) === null);
check('capture dedup (same id twice)', store.capture(docMsg, { source: 'upsert' })?.messageId === 'TESTDOC1');

// 2. key file on disk, mode 0600, contains base64 key but search never returns it
const keyFile = path.join(dir, 'wa', 'media_keys.jsonl');
check('key file exists', existsSync(keyFile));
const keyRows = readFileSync(keyFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
check('key file has 4 rows', keyRows.length === 4, `got ${keyRows.length}`);
check('key row has base64 32-byte key', keyRows[0].mediaKey === mediaKeyToBase64(key32) && mediaKeyFromBase64(keyRows[0].mediaKey)?.length === 32);
check('key row TTL 7 days', keyRows[0].keyExpiresAt - keyRows[0].capturedAt === 7 * 24 * 3600);

// 3. search
const s1 = store.search({ chatId: '120363411917935054@g.us', q: 'ondemand', mediaType: 'document' });
check('search by name finds doc', s1.length === 1 && s1[0].messageId === 'TESTDOC1' && !('mediaKey' in s1[0]));
const s2 = store.search({ chatId: '120363411917935054', mediaType: 'document' });
check('search bare chat id matches @g.us rows', s2.length === 3, `got ${s2.length}`);
const s3 = store.search({ chatId: '120363411917935054@g.us', mediaType: 'document', limit: 20 });
check('search default doc filter excludes image', s3.every((r) => r.mediaType === 'document'));

// 4. fetch with fake download (storedMsg path)
let downloadCalls = 0;
const fakeDownload = async (m) => { downloadCalls++; return Buffer.from('%PDF-1.4 fake pdf bytes'); };
const f1 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTDOC1', storedMsg: docMsg, downloadMedia: fakeDownload, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('fetch ok, file written', f1.ok === true && f1.path && existsSync(f1.path) && f1.size === 23, JSON.stringify(f1));
check('fetch file is doc_* in documents cache', f1.path.includes('doc_') && f1.path.endsWith('.pdf'), f1.path);
check('fetch used stored msg (1 call)', downloadCalls === 1);
const f2 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTDOC1', storedMsg: docMsg, downloadMedia: fakeDownload, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('fetch twice is cached, no re-download', f2.ok === true && f2.cached === true && downloadCalls === 1);
const st1 = store.status('120363411917935054@g.us', 'TESTDOC1');
check('status shows ready + fileName', st1 && st1.fetchStatus === 'ready' && st1.fileName === 'Uji OnDemand.pdf', JSON.stringify(st1));

// 5. fetch synthetic reconstruction (no stored msg)
const f3 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTDOC3', storedMsg: null, downloadMedia: async (m) => {
  check('synthetic msg carries reconstructed key+url+directPath (separate, no double URL)', Buffer.from(m.message.documentMessage.mediaKey).equals(key32) && m.message.documentMessage.url === 'https://mmg.whatsapp.net/docx' && m.message.documentMessage.directPath === '/o1/v/t62.7119-24/abcdef.enc');
  return Buffer.from('DOCXBYTES');
}, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('fetch synthetic reconstruction ok, .docx ext', f3.ok === true && f3.path.endsWith('.docx'), JSON.stringify(f3));

// 5b. url/directPath stored separately; pre-fix merged rows classified by shape
const row1 = store.findKey('120363411917935054@g.us', 'TESTDOC1');
check('capture stores url and directPath separately', row1.url === 'https://mmg.whatsapp.net/test' && row1.directPath === '/o1/v/t62.7119-24/1234567890.enc', JSON.stringify({ u: row1.url, d: row1.directPath }));
const oldUrlMsg = {
  key: { remoteJid: '120363411917935054@g.us', id: 'TESTOLD1', participant: '6281234567890@s.whatsapp.net', fromMe: false },
  messageTimestamp: Math.floor(nowMs / 1000) - 4,
  message: { documentMessage: { mimetype: 'application/pdf', fileName: 'LamaUrl.pdf', fileLength: 4, mediaKey: key32, url: 'https://mmg.whatsapp.net/old1' } },
};
const oldPathMsg = {
  key: { remoteJid: '120363411917935054@g.us', id: 'TESTOLD2', participant: '6281234567890@s.whatsapp.net', fromMe: false },
  messageTimestamp: Math.floor(nowMs / 1000) - 3,
  message: { documentMessage: { mimetype: 'application/pdf', fileName: 'LamaPath.pdf', fileLength: 4, mediaKey: key32, directPath: '/o1/v/t62.7119-24/old2.enc' } },
};
store.capture(oldUrlMsg, { source: 'upsert' });
store.capture(oldPathMsg, { source: 'upsert' });
const fo1 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTOLD1', storedMsg: null, downloadMedia: async (m) => {
  check('old url-only row -> url set, directPath unset (no double-URL bug)', m.message.documentMessage.url === 'https://mmg.whatsapp.net/old1' && m.message.documentMessage.directPath === undefined);
  return Buffer.from('OLD1');
}, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('fetch old url-only row ok', fo1.ok === true, JSON.stringify(fo1));
const fo2 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTOLD2', storedMsg: null, downloadMedia: async (m) => {
  check('old path-only row -> directPath set, url unset', m.message.documentMessage.directPath === '/o1/v/t62.7119-24/old2.enc' && m.message.documentMessage.url === undefined);
  return Buffer.from('OLD2');
}, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('fetch old path-only row ok', fo2.ok === true, JSON.stringify(fo2));

// 6. errors
const e1 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'NOPE', downloadMedia: fakeDownload, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('fetch unknown -> not_found', e1.ok === false && e1.error === 'not_found');
const e2 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTDOC2', downloadMedia: fakeDownload, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('fetch no_key -> no_key', e2.ok === false && e2.error === 'no_key');

// 7. expiry: advance 8 days -> key expired, force=false refuses, force tries
nowMs += 8 * 24 * 3600 * 1000;
const sExp = store.search({ chatId: '120363411917935054@g.us', mediaType: 'document' });
check('keyStatus expired after 8 days', sExp.find((r) => r.messageId === 'TESTDOC1')?.keyStatus === 'expired');
// delete the cached file first so fetch is not served from cache
store.deleteFetched('120363411917935054@g.us', 'TESTDOC1');
const e3 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTDOC1', downloadMedia: fakeDownload, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('expired key without force -> key_expired, no download', e3.ok === false && e3.error === 'key_expired' && downloadCalls === 1, JSON.stringify(e3));
const f4 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'TESTDOC1', force: true, downloadMedia: fakeDownload, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('expired key with force -> downloads', f4.ok === true && downloadCalls === 2);

// 8. too_large: capture a huge doc, fetch refuses without downloading
const bigMsg = { key: { remoteJid: '120363411917935054@g.us', id: 'BIG1', participant: 'x', fromMe: false }, messageTimestamp: Math.floor(nowMs / 1000), message: { documentMessage: { mimetype: 'application/zip', fileName: 'besar.zip', fileLength: 200 * 1024 * 1024, mediaKey: key32, url: 'https://x' } } };
store.capture(bigMsg, { source: 'upsert' });
const e4 = await store.fetch({ chatId: '120363411917935054@g.us', messageId: 'BIG1', downloadMedia: async () => { throw new Error('should not be called'); }, writeMediaFile: defaultWriteMediaFile, mediaExtForMime });
check('too_large refuses before download', e4.ok === false && e4.error === 'too_large');

// 8b. prune TTL: advance 25h, fetched file must be pruned + manifest deleted
nowMs += 25 * 3600 * 1000;
const pr = store.pruneFetched();
check('pruneFetched deletes expired fetched file', !existsSync(f3.path), JSON.stringify(pr) + ' (prune may already have run inside the force-fetch)');
const stExp = store.status('120363411917935054@g.us', 'TESTDOC3');
check('manifest status deleted after prune', stExp && stExp.fetchStatus === 'deleted', JSON.stringify(stExp));
nowMs -= 25 * 3600 * 1000; // back to 8-day-advanced time for the remaining checks

// 9. status + delete + prune TTL
check('status unknown -> null', store.status('120363411917935054@g.us', 'NOPE') === null);
check('deleteFetched removes file', store.deleteFetched('120363411917935054@g.us', 'TESTDOC1') === true && !existsSync(f1.path));

// 10. manifest has no keys/urls
const idxRows = readFileSync(path.join(dir, 'wa', 'media_index.jsonl'), 'utf8');
check('manifest contains no mediaKey/url', !idxRows.includes('mediaKey') && !idxRows.includes('mmg.whatsapp.net'));

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
