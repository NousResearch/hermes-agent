/**
 * On-demand media fetch for the WhatsApp bridge (Manus 2) — storage-lean.
 *
 * WHY THIS EXISTS
 * ---------------
 * The bridge used to download media only inside `extractBridgeEvent`, which
 * runs AFTER the owner-presence gate. Group documents (50/50 since the bridge
 * started) never pass that gate, so `doc_*` was always 0 in the cache even
 * though history recorded 452 documents. Downloading EVERYTHING before the
 * gate would fix that but bloats storage (rejected by the owner).
 *
 * This module does the lean alternative (approved spec DOC_ONDEMAND_SPEC.md):
 *   - INGEST: capture ONLY the download key (mediaKey + CDN url) for every
 *     media message, right after `recordHistory`, before any gate. One JSONL
 *     row (~550 bytes) per message, mode 0600, disk-persistent. No file is
 *     downloaded at ingest.
 *   - FETCH: only when the fleet asks for a specific messageId, download that
 *     one file via `downloadMediaMessage` (+ `reuploadRequest`, same pattern
 *     as `lookupQuotedMedia`), save it as `doc_*` in the documents cache,
 *     record it in a manifest, and let it expire after 24h.
 *
 * SECURITY
 * --------
 * - The key file holds decryption keys. It is 0600, on Manus 2 only, and is
 *   NEVER returned by any endpoint, NEVER logged, and NEVER mixed into the
 *   manifest (which only holds paths/sizes/timestamps).
 * - No key/url value is ever passed to `console.log` / log() anywhere here.
 *   Log lines carry messageId/chatId/mediaType/error-class only.
 *
 * Kept dependency-free (fs/path/crypto + media_key_capture.js unwrap helpers)
 * and unit-testable, mirroring media_key_capture.js / chat_history.js.
 */

import {
  closeSync,
  existsSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  statfsSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from 'fs';
import path from 'path';
import {
  MEDIA_FIELDS,
  mediaKeyState,
  unwrapEnvelope,
  mediaFieldOf,
} from './media_key_capture.js';

/** How long a captured download key may be used (spec §3.3, decision P-1). */
export const KEY_TTL_MS = 7 * 24 * 3600 * 1000;
/** Key rows older than this are pruned from the key file (spec §3.3). */
export const KEY_PRUNE_AFTER_MS = 30 * 24 * 3600 * 1000;
/** How long a fetched file stays in the cache (spec §5.3, decision P-2). */
export const FETCH_TTL_MS = 24 * 3600 * 1000;
/** Per-file fetch cap (spec §5.1, decision P-3). */
export const MAX_FILE_BYTES = 100 * 1024 * 1024;
/** Total fetched-file cache cap (spec §5.2, decision P-3). */
export const MAX_CACHE_BYTES = 500 * 1024 * 1024;
export const MAX_CACHE_FILES = 100;
/** Refuse a fetch when less disk than this remains (spec §5.2). */
export const DISK_MIN_BYTES = 2 * 1024 * 1024 * 1024;

const FIELD_BY_MEDIA_TYPE = Object.freeze({
  image: 'imageMessage',
  video: 'videoMessage',
  gif: 'videoMessage',
  audio: 'audioMessage',
  ptt: 'pttMessage',
  document: 'documentMessage',
  sticker: 'stickerMessage',
});

const PREFIX_BY_MEDIA_TYPE = Object.freeze({
  image: 'img',
  video: 'vid',
  gif: 'vid',
  audio: 'aud',
  ptt: 'aud',
  document: 'doc',
  sticker: 'sticker',
});

const FALLBACK_EXT_BY_MEDIA_TYPE = Object.freeze({
  image: '.jpg',
  video: '.mp4',
  gif: '.mp4',
  audio: '.ogg',
  ptt: '.ogg',
  document: '.bin',
  sticker: '.webp',
});

const DEFAULT_MIME_BY_MEDIA_TYPE = Object.freeze({
  image: 'image/jpeg',
  video: 'video/mp4',
  gif: 'video/mp4',
  audio: 'audio/ogg',
  ptt: 'audio/ogg',
  document: 'application/octet-stream',
  sticker: 'image/webp',
});

/** Baileys timestamp (number | Long-like | string) -> epoch seconds. */
function tsSeconds(value) {
  if (value === undefined || value === null) return 0;
  if (typeof value === 'number') return value < 1e12 ? Math.floor(value) : Math.floor(value / 1000);
  if (typeof value === 'string') {
    const n = Number(value);
    return Number.isFinite(n) ? (n < 1e12 ? Math.floor(n) : Math.floor(n / 1000)) : 0;
  }
  if (typeof value === 'object' && typeof value.toNumber === 'function') {
    try {
      const n = value.toNumber();
      return Number.isFinite(n) ? (n < 1e12 ? Math.floor(n) : Math.floor(n / 1000)) : 0;
    } catch { return 0; }
  }
  return 0;
}

/** fileLength (number | string | Long-like) -> bytes, or null when unknown. */
function sizeBytes(value) {
  if (value === undefined || value === null) return null;
  if (typeof value === 'number') return Number.isFinite(value) ? Math.floor(value) : null;
  if (typeof value === 'string') {
    const n = Number.parseInt(value, 10);
    return Number.isFinite(n) ? n : null;
  }
  if (typeof value === 'object' && typeof value.toNumber === 'function') {
    try {
      const n = value.toNumber();
      return Number.isFinite(n) ? Math.floor(n) : null;
    } catch { return null; }
  }
  return null;
}

/** mediaKey (Buffer | Uint8Array | string | array | protobuf Bytes) -> base64, or null. */
export function mediaKeyToBase64(value) {
  if (value === undefined || value === null) return null;
  try {
    if (typeof value === 'string') {
      if (!value) return null;
      if (/^[A-Za-z0-9+/]+={0,2}$/.test(value) && value.length % 4 === 0 && value.length >= 24) return value;
      return Buffer.from(value, 'utf8').toString('base64');
    }
    if (Buffer.isBuffer(value)) return value.length ? value.toString('base64') : null;
    if (value instanceof Uint8Array) return value.length ? Buffer.from(value).toString('base64') : null;
    if (value instanceof ArrayBuffer) return value.byteLength ? Buffer.from(value).toString('base64') : null;
    if (Array.isArray(value)) return value.length ? Buffer.from(value).toString('base64') : null;
    if (typeof value === 'object' && value.data !== undefined) return mediaKeyToBase64(value.data);
  } catch { return null; }
  return null;
}

/** base64 mediaKey -> Buffer, or null. Never logs the value. */
export function mediaKeyFromBase64(b64) {
  if (!b64 || typeof b64 !== 'string') return null;
  try {
    const buf = Buffer.from(b64, 'base64');
    return buf.length ? buf : null;
  } catch { return null; }
}

function mediaTypeOf(field, media) {
  if (field === 'imageMessage') return 'image';
  if (field === 'videoMessage') return media?.gifPlayback ? 'gif' : 'video';
  if (field === 'audioMessage') return media?.ptt ? 'ptt' : 'audio';
  if (field === 'pttMessage') return 'ptt';
  if (field === 'documentMessage') return 'document';
  if (field === 'stickerMessage') return 'sticker';
  return '';
}

/**
 * Peel envelopes (ephemeral / view-once / documentWithCaption / edited) and
 * return the media payload of a Baileys WAMessage, or null when it carries
 * no media. Mirrors bridge_helpers.getMessageContent's unwrap, kept local
 * so this module stays dependency-light.
 */
export function extractMediaKeyInfo(msg) {
  if (!msg || typeof msg !== 'object' || !msg.message) return null;
  const content = unwrapEnvelope(msg.message);
  if (!content || typeof content !== 'object') return null;
  // unwrapEnvelope (media_key_capture) peels documentWithCaption/ephemeral/
  // viewOnce only; also accept the raw field if it is still wrapped.
  const field = mediaFieldOf(content)
    || (content.documentMessage ? 'documentMessage' : '')
    || (content.imageMessage ? 'imageMessage' : '')
    || (content.videoMessage ? 'videoMessage' : '')
    || (content.audioMessage ? 'audioMessage' : '')
    || (content.pttMessage ? 'pttMessage' : '')
    || (content.stickerMessage ? 'stickerMessage' : '');
  if (!field) return null;
  const media = content[field];
  if (!media || typeof media !== 'object') return null;
  const mediaType = mediaTypeOf(field, media);
  if (!mediaType) return null;
  const keyB64 = mediaKeyToBase64(media.mediaKey);
  return {
    messageId: String(msg.key?.id || ''),
    chatId: String(msg.key?.remoteJid || ''),
    sender: String(msg.key?.participant || msg.key?.remoteJid || ''),
    ts: tsSeconds(msg.messageTimestamp) || Math.floor(Date.now() / 1000),
    mediaType,
    field,
    mime: String(media.mimetype || DEFAULT_MIME_BY_MEDIA_TYPE[mediaType] || ''),
    fileName: media.fileName ? String(media.fileName) : null,
    size: sizeBytes(media.fileLength),
    mediaKey: keyB64,
    keyState: mediaKeyState(media.mediaKey),
    url: media.url ? String(media.url) : null,
    // Kept separate on purpose: Baileys builds the download URL as
    // `https://<host>` + directPath, so a full URL must NEVER be put in
    // directPath (it used to be merged here and broke synthetic fetch).
    directPath: media.directPath ? String(media.directPath) : null,
  };
}

function keyOf(chatId, messageId) {
  return `${chatId || ''}:${messageId || ''}`;
}

function bareChat(chatId) {
  return String(chatId || '').split('@')[0].split(':')[0];
}

function wibIso(tsSecondsValue) {
  const d = new Date((Number(tsSecondsValue || 0) + 7 * 3600) * 1000);
  return d.toISOString().replace('Z', '+07:00');
}

/**
 * The on-demand store. Append-only JSONL, bounded, disk-persistent.
 *
 * @param {object} cfg
 * @param {string} cfg.dir              directory for media_keys.jsonl + media_index.jsonl
 * @param {string} cfg.documentCacheDir dir for fetched `doc_*` files
 * @param {string} cfg.imageCacheDir    dir for fetched `img_*` files
 * @param {string} cfg.audioCacheDir    dir for fetched `aud_*` files
 * @param {(msg:string)=>void} [cfg.log]
 * @param {()=>number} [cfg.now]        ms epoch (injectable for tests)
 */
export function createMediaOnDemand({
  dir,
  documentCacheDir,
  imageCacheDir,
  audioCacheDir,
  log = () => {},
  now = () => Date.now(),
} = {}) {
  if (!dir) throw new Error('createMediaOnDemand requires a dir');
  const keyFile = path.join(dir, 'media_keys.jsonl');
  const indexFile = path.join(dir, 'media_index.jsonl');
  const cacheDirs = {
    image: imageCacheDir || documentCacheDir,
    video: documentCacheDir,
    gif: documentCacheDir,
    audio: audioCacheDir || documentCacheDir,
    ptt: audioCacheDir || documentCacheDir,
    document: documentCacheDir,
    sticker: imageCacheDir || documentCacheDir,
  };

  const keys = new Map(); // `${chatId}:${messageId}` -> key row
  const index = new Map(); // `${chatId}:${messageId}` -> manifest row
  const inflight = new Map(); // `${chatId}:${messageId}` -> Promise
  let loaded = false;

  function ensureDir() {
    try { mkdirSync(dir, { recursive: true, mode: 0o700 }); } catch (err) { log(`[media-ondemand] dir unavailable: ${err.message}`); }
  }

  /** Append one JSONL row, fsync'd, mode 0600 on creation. Never throws, never logs row content. */
  function appendRow(file, row) {
    ensureDir();
    let fd;
    try {
      fd = openSync(file, 'a', 0o600);
      writeSync(fd, JSON.stringify(row) + '\n');
      try { fsyncSync(fd); } catch {}
      closeSync(fd);
    } catch (err) {
      try { if (fd !== undefined) closeSync(fd); } catch {}
      log(`[media-ondemand] append failed: ${err.message}`);
      return false;
    }
    return true;
  }

  function readRows(file) {
    if (!existsSync(file)) return [];
    try {
      return readFileSync(file, 'utf8')
        .split('\n')
        .filter(Boolean)
        .map((line) => { try { return JSON.parse(line); } catch { return null; } })
        .filter(Boolean);
    } catch (err) {
      log(`[media-ondemand] read failed: ${err.message}`);
      return [];
    }
  }

  function writeRows(file, rows) {
    const tmp = `${file}.tmp`;
    try {
      ensureDir();
      writeFileSync(tmp, rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), { encoding: 'utf8', mode: 0o600 });
      renameSync(tmp, file);
    } catch (err) {
      log(`[media-ondemand] rewrite failed: ${err.message}`);
      try { if (existsSync(tmp)) unlinkSync(tmp); } catch {}
    }
  }

  function load() {
    if (loaded) return;
    loaded = true;
    ensureDir();
    const nowMs = now();
    let keyRows = readRows(keyFile);
    // Prune key rows older than 30 days (spec §3.3) — expired-but-recent rows stay for audit.
    const keptKeys = keyRows.filter((r) => !Number.isFinite(r?.capturedAt) || (r.capturedAt * 1000 + KEY_PRUNE_AFTER_MS) >= nowMs);
    if (keptKeys.length !== keyRows.length) writeRows(keyFile, keptKeys);
    for (const r of keptKeys) {
      if (r?.messageId && r?.chatId) keys.set(keyOf(r.chatId, r.messageId), r);
    }
    for (const r of readRows(indexFile)) {
      if (r?.messageId && r?.chatId) index.set(keyOf(r.chatId, r.messageId), r);
    }
  }

  function keyStatus(row, nowSec) {
    if (!row) return 'not_found';
    if (!row.mediaKey) return 'no_key';
    return nowSec > (row.keyExpiresAt || 0) ? 'expired' : 'available';
  }

  function publicKeyRow(row) {
    const nowSec = Math.floor(now() / 1000);
    return {
      messageId: row.messageId,
      chatId: row.chatId,
      sender: row.sender || '',
      ts: row.ts,
      sentAtWib: wibIso(row.ts),
      mediaType: row.mediaType,
      mime: row.mime || '',
      fileName: row.fileName || null,
      size: row.size ?? null,
      keyStatus: keyStatus(row, nowSec),
      keyExpiresAt: row.keyExpiresAt || null,
    };
  }

  /**
   * Capture a download key at ingest. Runs BEFORE any gate (called right
   * after recordHistory). Never throws, never downloads, never logs key/url.
   * Returns the public row, or null when the message carries no media.
   */
  function capture(msg, { source = 'upsert' } = {}) {
    try {
      load();
      const info = extractMediaKeyInfo(msg);
      if (!info || !info.messageId || !info.chatId) return null;
      const k = keyOf(info.chatId, info.messageId);
      if (keys.has(k)) return publicKeyRow(keys.get(k));
      const capturedAt = Math.floor(now() / 1000);
      const row = {
        messageId: info.messageId,
        chatId: info.chatId,
        sender: info.sender,
        ts: info.ts,
        mediaType: info.mediaType,
        mime: info.mime,
        fileName: info.fileName,
        size: info.size,
        mediaKey: info.mediaKey,
        url: info.url,
        directPath: info.directPath || null,
        capturedAt,
        keyExpiresAt: capturedAt + Math.floor(KEY_TTL_MS / 1000),
        source,
      };
      if (!appendRow(keyFile, row)) return null;
      keys.set(k, row);
      return publicKeyRow(row);
    } catch (err) {
      log(`[media-ondemand] capture failed: ${err.message}`);
      return null;
    }
  }

  function findKey(chatId, messageId) {
    load();
    const exact = keys.get(keyOf(chatId, messageId));
    if (exact) return exact;
    // Bare-number fallback: history/chat keys are stored bare (no @server).
    const bare = bareChat(chatId);
    if (!bare) return null;
    const candidates = [];
    for (const row of keys.values()) {
      if (row.messageId === messageId && bareChat(row.chatId) === bare) candidates.push(row);
    }
    return candidates.length === 1 ? candidates[0] : null;
  }

  function findIndex(chatId, messageId) {
    load();
    const exact = index.get(keyOf(chatId, messageId));
    if (exact) return exact;
    const bare = bareChat(chatId);
    if (!bare) return null;
    const candidates = [];
    for (const row of index.values()) {
      if (row.messageId === messageId && bareChat(row.chatId) === bare) candidates.push(row);
    }
    return candidates.length === 1 ? candidates[0] : null;
  }

  /** Search captured keys (+ history merge is done by the bridge route). */
  function search({ chatId, q, from, to, sender, mediaType, limit = 20 } = {}) {
    load();
    const needle = q ? String(q).toLowerCase() : '';
    const rows = [];
    for (const row of keys.values()) {
      if (chatId && row.chatId !== chatId && bareChat(row.chatId) !== bareChat(chatId)) continue;
      if (mediaType && row.mediaType !== mediaType) continue;
      if (sender && row.sender !== sender) continue;
      if (from && row.ts < from) continue;
      if (to && row.ts > to) continue;
      if (needle && !(String(row.fileName || '').toLowerCase().includes(needle))) continue;
      rows.push(publicKeyRow(row));
    }
    rows.sort((a, b) => (b.ts || 0) - (a.ts || 0));
    return rows.slice(0, Math.max(1, Math.min(Number(limit) || 20, 50)));
  }

  function diskFreeBytes(dirPath) {
    try {
      const st = statfsSync(dirPath || documentCacheDir);
      if (st && typeof st.bavail === 'number' && typeof st.bsize === 'number') return st.bavail * st.bsize;
    } catch {}
    return null;
  }

  /** Delete expired / over-cap fetched files; update the manifest. */
  function pruneFetched() {
    try {
      load();
      const nowSec = Math.floor(now() / 1000);
      let changed = false;
      for (const row of [...index.values()]) {
        if (row.status !== 'ready') continue;
        const expired = Number.isFinite(row.fetchedExpiresAt) && row.fetchedExpiresAt <= nowSec;
        const missing = !row.path || !existsSync(row.path);
        if (expired || missing) {
          if (row.path && existsSync(row.path)) { try { unlinkSync(row.path); } catch {} }
          row.status = expired ? 'deleted' : 'failed';
          row.deletedReason = expired ? 'ttl_expired' : 'file_missing';
          changed = true;
        }
      }
      // Enforce total caps (spec §5.2): evict oldest ready files first.
      let ready = [...index.values()].filter((r) => r.status === 'ready');
      let totalBytes = ready.reduce((n, r) => n + (Number(r.size) || 0), 0);
      ready.sort((a, b) => (a.fetchedAt || 0) - (b.fetchedAt || 0));
      while ((totalBytes > MAX_CACHE_BYTES || ready.length > MAX_CACHE_FILES) && ready.length) {
        const victim = ready.shift();
        totalBytes -= Number(victim.size) || 0;
        if (victim.path && existsSync(victim.path)) { try { unlinkSync(victim.path); } catch {} }
        victim.status = 'evicted';
        changed = true;
      }
      if (changed) writeRows(indexFile, [...index.values()]);
      return { changed };
    } catch (err) {
      log(`[media-ondemand] prune failed: ${err.message}`);
      return { changed: false };
    }
  }

  function manifestRow(row) {
    return {
      messageId: row.messageId,
      chatId: row.chatId,
      fileName: row.fileName || null,
      mediaType: row.mediaType,
      mime: row.mime || '',
      size: row.size ?? null,
      path: row.path || null,
      fetchedAt: row.fetchedAt || null,
      fetchedExpiresAt: row.fetchedExpiresAt || null,
      status: row.status || 'not_fetched',
    };
  }

  function status(chatId, messageId) {
    load();
    const row = findKey(chatId, messageId);
    const idx = findIndex(chatId, messageId);
    if (!row && !idx) return null;
    const nowSec = Math.floor(now() / 1000);
    let fetchStatus = 'not_fetched';
    if (idx) {
      fetchStatus = idx.status === 'ready'
        ? (Number.isFinite(idx.fetchedExpiresAt) && idx.fetchedExpiresAt <= nowSec ? 'expired' : 'ready')
        : idx.status;
    }
    return {
      messageId,
      fileName: idx?.fileName ?? row?.fileName ?? null,
      mime: idx?.mime ?? row?.mime ?? '',
      keyStatus: row ? keyStatus(row, nowSec) : 'not_found',
      keyExpiresAt: row ? (row.keyExpiresAt || null) : null,
      fetchStatus,
      path: idx?.path || null,
      size: idx?.size ?? (row?.size ?? null),
      fetchedAt: idx?.fetchedAt || null,
      fetchedExpiresAt: idx?.fetchedExpiresAt || null,
    };
  }

  function deleteFetched(chatId, messageId) {
    load();
    const idx = findIndex(chatId, messageId);
    if (!idx) return false;
    if (idx.path && existsSync(idx.path)) { try { unlinkSync(idx.path); } catch {} }
    idx.status = 'deleted';
    idx.deletedReason = 'manual';
    writeRows(indexFile, [...index.values()]);
    return true;
  }

  /**
   * Fetch one file on demand.
   *
   * @param {object} opts
   * @param {string} opts.chatId
   * @param {string} opts.messageId
   * @param {boolean} [opts.force]  one last try on an expired key (explicit only)
   * @param {object} [opts.storedMsg] full Baileys message from messageStore (preferred download source)
   * @param {(msg)=>Promise<Buffer>} opts.downloadMedia  bridge closure wrapping downloadMediaMessage
   * @param {(arg)=>string} opts.writeMediaFile  defaultWriteMediaFile
   * @param {(mime,fallback)=>string} opts.mediaExtForMime
   */
  async function fetchMedia({ chatId, messageId, force = false, storedMsg, downloadMedia, writeMediaFile, mediaExtForMime }) {
    load();
    pruneFetched();
    const k = keyOf(chatId, messageId);
    if (inflight.has(k)) return inflight.get(k);
    const task = (async () => {
      const row = findKey(chatId, messageId);
      if (!row) return { ok: false, error: 'not_found' };
      const nowSec = Math.floor(now() / 1000);
      const ks = keyStatus(row, nowSec);
      if (ks === 'no_key') return { ok: false, error: 'no_key', messageId, suggestion: 'minta pengirim kirim ulang' };
      if (ks === 'expired' && !force) {
        return { ok: false, error: 'key_expired', messageId, keyExpiresAt: row.keyExpiresAt, suggestion: 'minta pengirim kirim ulang' };
      }
      // Idempotency: already fetched and still valid -> return it, no re-download.
      const existing = findIndex(chatId, messageId);
      if (existing && existing.status === 'ready' && existing.path && existsSync(existing.path)
        && (!Number.isFinite(existing.fetchedExpiresAt) || existing.fetchedExpiresAt > nowSec)) {
        return { ok: true, cached: true, ...manifestRow(existing) };
      }
      if (row.size && row.size > MAX_FILE_BYTES) {
        const failed = { messageId: row.messageId, chatId: row.chatId, fileName: row.fileName, mediaType: row.mediaType, mime: row.mime, size: row.size, path: null, fetchedAt: nowSec, fetchedExpiresAt: null, status: 'too_large' };
        index.set(keyOf(row.chatId, row.messageId), failed);
        appendRow(indexFile, failed);
        return { ok: false, error: 'too_large', messageId, size: row.size, limit: MAX_FILE_BYTES };
      }
      const free = diskFreeBytes(cacheDirs[row.mediaType] || documentCacheDir);
      if (free !== null && free < DISK_MIN_BYTES) {
        return { ok: false, error: 'disk_full', messageId };
      }
      if (typeof downloadMedia !== 'function' || typeof writeMediaFile !== 'function') {
        return { ok: false, error: 'fetch_failed', messageId, detail: 'download unavailable' };
      }
      const startedAt = Date.now();
      let buf;
      try {
        const sourceMsg = buildDownloadMessage(row, storedMsg);
        buf = await downloadMedia(sourceMsg);
      } catch (err) {
        const msg = String(err?.message || err || '');
        const code = /404|410|gone|expired|reupload/i.test(msg) ? 'cdn_gone' : 'fetch_failed';
        const failed = { messageId: row.messageId, chatId: row.chatId, fileName: row.fileName, mediaType: row.mediaType, mime: row.mime, size: row.size ?? null, path: null, fetchedAt: nowSec, fetchedExpiresAt: null, status: 'failed', reason: code };
        index.set(keyOf(row.chatId, row.messageId), failed);
        appendRow(indexFile, failed);
        log(`[media-ondemand] fetch failed ${row.messageId}: ${code}`);
        return { ok: false, error: code, messageId, detail: msg.slice(0, 200), suggestion: 'minta pengirim kirim ulang' };
      }
      if (!buf || !buf.length) {
        return { ok: false, error: 'fetch_failed', messageId, detail: 'empty download' };
      }
      if (buf.length > MAX_FILE_BYTES) {
        return { ok: false, error: 'too_large', messageId, size: buf.length, limit: MAX_FILE_BYTES };
      }
      const dir = cacheDirs[row.mediaType] || documentCacheDir;
      const prefix = PREFIX_BY_MEDIA_TYPE[row.mediaType] || 'doc';
      const fallbackExt = FALLBACK_EXT_BY_MEDIA_TYPE[row.mediaType] || '.bin';
      const ext = typeof mediaExtForMime === 'function' ? mediaExtForMime(row.mime, fallbackExt) : fallbackExt;
      let saved;
      try {
        saved = await writeMediaFile({ buffer: buf, dir, prefix, ext, fileName: row.fileName || undefined });
      } catch (err) {
        log(`[media-ondemand] write failed ${row.messageId}: ${err.message}`);
        return { ok: false, error: 'fetch_failed', messageId, detail: 'write failed' };
      }
      const fetchedAt = Math.floor(Date.now() / 1000);
      const entry = {
        messageId: row.messageId,
        chatId: row.chatId,
        fileName: row.fileName,
        mediaType: row.mediaType,
        mime: row.mime,
        size: buf.length,
        path: saved,
        fetchedAt,
        fetchedExpiresAt: fetchedAt + Math.floor(FETCH_TTL_MS / 1000),
        status: 'ready',
      };
      index.set(keyOf(row.chatId, row.messageId), entry);
      appendRow(indexFile, entry);
      return {
        ok: true,
        cached: false,
        ...manifestRow(entry),
        downloadSeconds: Number(((Date.now() - startedAt) / 1000).toFixed(1)),
      };
    })();
    inflight.set(k, task);
    try { return await task; } finally { inflight.delete(k); }
  }

  /**
   * Build the message object Baileys needs to download. Prefer the full
   * stored message from messageStore (all original fields, incl. fileSha256);
   * otherwise reconstruct from the captured key + url (spec §3.2).
   */
  function buildDownloadMessage(row, storedMsg) {
    try {
      if (storedMsg && storedMsg.message) {
        const content = unwrapEnvelope(storedMsg.message);
        if (content && (content.imageMessage || content.videoMessage || content.audioMessage || content.pttMessage || content.documentMessage || content.stickerMessage)) {
          return storedMsg;
        }
      }
    } catch {}
    const keyBuf = mediaKeyFromBase64(row.mediaKey);
    const field = FIELD_BY_MEDIA_TYPE[row.mediaType] || 'documentMessage';
    const mediaObj = {
      mediaKey: keyBuf,
      mimetype: row.mime || DEFAULT_MIME_BY_MEDIA_TYPE[row.mediaType] || 'application/octet-stream',
    };
    if (row.fileName) mediaObj.fileName = row.fileName;
    // url and directPath are different locators in Baileys:
    // downloadUrl = directPath ? `https://<host>` + directPath : url.
    // A full URL in directPath produces a garbage double URL and a
    // 'fetch failed' download. Rows written before this fix only have
    // the merged `url` field: classify it by shape (http* -> url,
    // path starting with '/' -> directPath).
    if (row.directPath) mediaObj.directPath = row.directPath;
    if (row.url) {
      if (/^https?:\/\//i.test(row.url)) mediaObj.url = row.url;
      else if (!row.directPath) mediaObj.directPath = row.url;
    }
    if (row.size) mediaObj.fileLength = row.size;
    if (row.mediaType === 'ptt') mediaObj.ptt = true;
    if (row.mediaType === 'gif') mediaObj.gifPlayback = true;
    return {
      key: { remoteJid: row.chatId, id: row.messageId, fromMe: false, participant: row.sender || row.chatId },
      messageTimestamp: row.ts,
      message: { [field]: mediaObj },
    };
  }

  return {
    load,
    capture,
    search,
    fetch: fetchMedia,
    status,
    deleteFetched,
    pruneFetched,
    diskFreeBytes,
    findKey,
    keyFile,
    indexFile,
    constants: { KEY_TTL_MS, KEY_PRUNE_AFTER_MS, FETCH_TTL_MS, MAX_FILE_BYTES, MAX_CACHE_BYTES, MAX_CACHE_FILES, DISK_MIN_BYTES },
  };
}
