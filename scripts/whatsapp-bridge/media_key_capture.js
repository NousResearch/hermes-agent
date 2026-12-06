/**
 * Going-forward ingest/parse capture for the WhatsApp empty-mediaKey bucket.
 *
 * WHY THIS EXISTS
 * ---------------
 * The audit of the 2,545 no-body messages could NOT answer the one question
 * that matters: of the ~2,016 failed media messages, how many had an *empty*
 * mediaKey (WhatsApp sent a media stub with a zero-length key) versus a *bad
 * decrypt* (the key was there but the payload never decrypted / the CDN URL
 * expired)? Ingest retention is short and nothing kept the raw payload, so the
 * split is unanswerable RETROACTIVELY — it can only be measured GOING FORWARD.
 *
 * This module is that measurement. It records, at two points:
 *   - INGEST : the raw Baileys envelope, the moment it arrives (upsert) or is
 *              bulk-synced (messaging-history.set). This is the only place the
 *              mediaKey itself is still visible.
 *   - PARSE  : the resolved bridge event (message type, whether media/text
 *              resolved, whether the download failed). This is what the agent
 *              actually saw.
 * and for each it stores the MESSAGE TYPE plus the KEY STATE
 * (`absent` / `zero_length` / `present`) so the empty-key bucket can finally be
 * sized on fresh data.
 *
 * DESIGN CONSTRAINTS (all from the audit's accepted fix):
 *   - sampled          : normal traffic is 1-in-N; the interesting rows
 *                        (non-present key, no payload, stub) are ALWAYS kept,
 *                        so a rare empty-key event is never sampled away.
 *   - short retention  : bounded records, bounded bytes and a TTL; pruned on
 *                        write, so the file cannot grow without bound.
 *   - access-controlled: written 0600 into a 0700 dir; read only over the
 *                        loopback bridge with a shared token.
 *   - killable by flag : an env default AND a runtime toggle (persisted), so
 *                        the capture can be switched off with NO deploy.
 *   - privacy-minimal  : NO message bodies, NO media bytes, NO full JIDs.
 *                        Only a type, a key state, a byte count and booleans.
 *
 * Kept dependency-free and unit-testable (mirrors chat_history.js /
 * owner_presence.js) so the logic is testable without Baileys or Express.
 */

import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'fs';
import path from 'path';

/** The three states a media key can be in. */
export const KEY_STATES = Object.freeze({
  ABSENT: 'absent',          // no mediaKey property at all
  ZERO_LENGTH: 'zero_length', // mediaKey present but empty (0 bytes)
  PRESENT: 'present',        // mediaKey present and non-empty
});

/** Content fields that carry an encrypted media attachment (with a mediaKey). */
export const MEDIA_FIELDS = Object.freeze([
  'imageMessage',
  'videoMessage',
  'audioMessage',
  'pttMessage',
  'documentMessage',
  'documentWithCaptionMessage',
  'stickerMessage',
  'viewOnceMessage',
  'viewOnceMessageV2',
  'viewOnceMessageV2Extension',
]);

/**
 * Classify a media key value into absent / zero_length / present.
 *
 * Baileys hands the key back as a Buffer (Uint8Array) in practice, but a
 * hand-rolled or re-serialised payload can present it as a base64 string, a
 * plain array or an ArrayBuffer — all of which are classified here. An
 * unrecognisable shape is reported as `absent` (we cannot prove a usable key).
 *
 * @param {unknown} value
 * @returns {'absent'|'zero_length'|'present'}
 */
export function mediaKeyState(value) {
  if (value === undefined || value === null) return KEY_STATES.ABSENT;
  let len;
  if (typeof value === 'string') {
    len = value.length;
  } else if (typeof value === 'object') {
    if (typeof value.length === 'number') len = value.length;            // Buffer / Uint8Array / array
    else if (typeof value.byteLength === 'number') len = value.byteLength; // ArrayBuffer / typed array
    else if (typeof value.data === 'object' && value.data !== null && typeof value.data.length === 'number') {
      len = value.data.length; // protobufjs Bytes-like wrapper
    } else {
      return KEY_STATES.ABSENT;
    }
  } else {
    return KEY_STATES.ABSENT;
  }
  if (len === 0) return KEY_STATES.ZERO_LENGTH;
  return len > 0 ? KEY_STATES.PRESENT : KEY_STATES.ABSENT;
}

/** Byte length of a key value (0 when unmeasurable) — never the bytes themselves. */
export function mediaKeyBytes(value) {
  if (value === undefined || value === null) return 0;
  if (typeof value === 'string') return value.length;
  if (typeof value === 'object') {
    if (typeof value.length === 'number') return value.length;
    if (typeof value.byteLength === 'number') return value.byteLength;
    if (value.data && typeof value.data.length === 'number') return value.data.length;
  }
  return 0;
}

/**
 * Peel the common envelope wrappers so the inner media field is reachable.
 * Mirrors bridge_helpers.getMessageContent's unwrap, kept local so this module
 * stays dependency-free.
 */
export function unwrapEnvelope(content, depth = 8) {
  let cur = content;
  for (let i = 0; i < depth && cur; i++) {
    const next = cur.ephemeralMessage?.message
      ?? cur.viewOnceMessage?.message
      ?? cur.viewOnceMessageV2?.message
      ?? cur.viewOnceMessageV2Extension?.message
      ?? cur.documentWithCaptionMessage?.message;
    if (next === undefined) break;
    cur = next;
  }
  return cur;
}

/** First media field name present on a content object, or ''. */
export function mediaFieldOf(content) {
  if (!content || typeof content !== 'object') return '';
  for (const f of MEDIA_FIELDS) {
    if (content[f]) return f;
  }
  return '';
}

/** True when the content carries text (plain, extended or a media caption). */
export function contentHasText(content) {
  if (!content || typeof content !== 'object') return false;
  return Boolean(
    content.conversation
    || content.extendedTextMessage?.text
    || content.imageMessage?.caption
    || content.videoMessage?.caption
    || content.documentMessage?.caption,
  );
}

/**
 * Default chat-id redactor: keep only the last 4 digits and the server tail.
 * The capture is diagnostic, not forensic — a full JID is PII that never needs
 * to be on disk, so the DEFAULT is to redact even if a caller forgets.
 */
export function defaultRedactId(value) {
  const raw = String(value || '').trim();
  if (!raw) return '';
  const [userPart, domainPart = ''] = raw.split('@', 2);
  const bare = userPart.split(':', 1)[0];
  const digits = bare.replace(/\D/g, '');
  const suffix = digits ? digits.slice(-4) : bare.slice(-4);
  return `${suffix ? `…${suffix}` : '…'}${domainPart ? `@${domainPart}` : ''}`;
}

/**
 * Describe a RAW inbound message for the INGEST stage.
 *
 * Deliberately carries no PII: the chat id is redacted by default (see
 * defaultRedactId), and no message text or key bytes are recorded.
 *
 * @param {object} msg  a Baileys WAMessage (may have a null `message`)
 * @param {{stage?:string, source?:string, redactId?:(v:string)=>string}} [opts]
 */
export function describeIngest(msg, { source = 'upsert', redactId = defaultRedactId } = {}) {
  const key = msg?.key || {};
  const rawMessage = msg?.message || null;
  const hasMessage = Boolean(rawMessage);
  const content = hasMessage ? unwrapEnvelope(rawMessage) : null;
  const envelopeKeys = rawMessage && typeof rawMessage === 'object' ? Object.keys(rawMessage) : [];
  const field = mediaFieldOf(content);
  const media = field ? content[field] : null;

  return {
    stage: 'ingest',
    src: source,
    type: field || envelopeKeys[0] || '',
    envelopeKeys,
    hasMsg: hasMessage,
    media: Boolean(field),
    key: media ? mediaKeyState(media.mediaKey) : KEY_STATES.ABSENT,
    keyBytes: media ? mediaKeyBytes(media.mediaKey) : 0,
    hasUrl: Boolean(media && (media.url || media.directPath)),
    stubType: Number.isFinite(Number(msg?.messageStubType)) ? Number(msg.messageStubType) : 0,
    viewOnce: Boolean(key.isViewOnce || envelopeKeys.some((k) => /viewonce/i.test(k))),
    fromMe: Boolean(key.fromMe),
    group: String(key.remoteJid || '').endsWith('@g.us'),
    chat: redactId(key.remoteJid || ''),
  };
}

/**
 * Describe a PARSED bridge event for the PARSE stage.
 * `event` is the object returned by extractBridgeEvent.
 */
export function describeParse(event, { source = 'upsert', redactId = defaultRedactId } = {}) {
  const info = event?.mediaKeyInfo || null;
  return {
    stage: 'parse',
    src: source,
    type: event?.nativeType || '',
    mt: event?.mediaType || '',
    hasMsg: true,
    media: Boolean(event?.hasMedia),
    key: info ? info.state : KEY_STATES.ABSENT,
    keyBytes: info ? info.bytes : 0,
    hasUrl: info ? Boolean(info.hasUrl) : false,
    bodyEmpty: !event?.body,
    mediaFailures: Array.isArray(event?.mediaFailures) ? event.mediaFailures.length : 0,
    fromMe: Boolean(event?.fromMe),
    group: Boolean(event?.isGroup),
    chat: redactId(event?.chatId || ''),
  };
}

/**
 * A row is "interesting" (always kept, never sampled away) when it is anomalous.
 * The key anomaly only applies to a MEDIA message: a plain text message has no
 * mediaKey by design and must not be mistaken for an empty-key failure.
 */
export function isAnomaly(sample) {
  if (!sample) return false;
  if (sample.media && sample.key && sample.key !== KEY_STATES.PRESENT) return true; // media with absent/zero-length key
  if (sample.hasMsg === false) return true;                                        // no payload (bad decrypt / withheld)
  if (sample.stubType) return true;                                                // system/stub message
  if (sample.mediaFailures > 0) return true;                                       // download failed
  return false;
}

/**
 * Parse capture config from an env-like object, with optional overrides.
 * All values are plain env strings, so the whole capture is tunable without a
 * code change; `enabled` can additionally be flipped at runtime.
 */
export function parseCaptureConfig(env = {}, overrides = {}) {
  const truthy = (v, dflt) => (v === undefined || v === null || v === ''
    ? dflt
    : /^(1|true|yes|on)$/i.test(String(v)));
  const num = (v, dflt) => {
    const n = Number.parseInt(String(v ?? ''), 10);
    return Number.isFinite(n) && n >= 0 ? n : dflt;
  };
  return {
    enabled: truthy(env.WHATSAPP_MEDIA_KEY_CAPTURE, true),
    sampleRate: Math.max(1, num(env.WHATSAPP_MEDIA_KEY_CAPTURE_SAMPLE, 20)),
    alwaysAnomalies: truthy(env.WHATSAPP_MEDIA_KEY_CAPTURE_ANOMALIES, true),
    maxRecords: Math.max(1, num(env.WHATSAPP_MEDIA_KEY_CAPTURE_MAX, 1000)),
    maxAgeMs: Math.max(1, num(env.WHATSAPP_MEDIA_KEY_CAPTURE_TTL_HOURS, 6)) * 60 * 60 * 1000,
    maxBytes: Math.max(1024, num(env.WHATSAPP_MEDIA_KEY_CAPTURE_MAX_BYTES, 512 * 1024)),
    token: String(env.WHATSAPP_MEDIA_KEY_CAPTURE_TOKEN || ''),
    dir: env.WHATSAPP_MEDIA_KEY_CAPTURE_DIR || '',
    ...overrides,
  };
}

/**
 * The capture store. Append-only JSONL, bounded, sampled, TTL-pruned.
 *
 * @param {object} cfg
 * @param {string} cfg.dir           directory for the JSONL + runtime state
 * @param {boolean} [cfg.enabled]    initial on/off (env default)
 * @param {number} [cfg.sampleRate]  1-in-N for normal rows
 * @param {boolean}[cfg.alwaysAnomalies]
 * @param {number} [cfg.maxRecords]  retention: max rows
 * @param {number} [cfg.maxAgeMs]    retention: max age
 * @param {number} [cfg.maxBytes]    retention: max file bytes
 * @param {string} [cfg.statePath]   runtime-toggle persistence file
 * @param {(msg:string)=>void} [cfg.log]
 * @param {()=>number} [cfg.now]
 */
export function createMediaKeyCapture({
  dir,
  enabled = true,
  sampleRate = 20,
  alwaysAnomalies = true,
  maxRecords = 1000,
  maxAgeMs = 6 * 60 * 60 * 1000,
  maxBytes = 512 * 1024,
  statePath = null,
  log = () => {},
  now = () => Date.now(),
} = {}) {
  if (!dir) throw new Error('createMediaKeyCapture requires a dir');
  const file = path.join(dir, 'samples.jsonl');
  const stateFile = statePath || path.join(dir, 'enabled.json');

  let isEnabled = Boolean(enabled);
  let counter = 0;
  let loaded = false;

  function ensureDir() {
    try {
      mkdirSync(dir, { recursive: true, mode: 0o700 });
    } catch (err) {
      log(`[bridge] media-key-capture dir unavailable: ${err.message}`);
    }
  }

  /** Load the persisted runtime toggle (survives a restart) + prune stale rows. */
  function load() {
    if (loaded) return;
    loaded = true;
    ensureDir();
    try {
      const raw = JSON.parse(readFileSync(stateFile, 'utf8'));
      if (typeof raw?.enabled === 'boolean') isEnabled = raw.enabled;
    } catch {
      // No runtime override yet — keep the env default.
    }
    prune();
  }

  function persistState() {
    try {
      ensureDir();
      writeFileSync(stateFile, JSON.stringify({ enabled: isEnabled, updatedAt: now() }), { encoding: 'utf8', mode: 0o600 });
    } catch (err) {
      log(`[bridge] media-key-capture state write failed: ${err.message}`);
    }
  }

  function readRows() {
    if (!existsSync(file)) return [];
    try {
      return readFileSync(file, 'utf8')
        .split('\n')
        .filter(Boolean)
        .map((line) => { try { return JSON.parse(line); } catch { return null; } })
        .filter(Boolean);
    } catch (err) {
      log(`[bridge] media-key-capture read failed: ${err.message}`);
      return [];
    }
  }

  function writeRows(rows) {
    const tmp = `${file}.tmp`;
    try {
      writeFileSync(tmp, rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), { encoding: 'utf8', mode: 0o600 });
      renameSync(tmp, file);
    } catch (err) {
      log(`[bridge] media-key-capture rewrite failed: ${err.message}`);
      try { if (existsSync(tmp)) unlinkSync(tmp); } catch {}
    }
  }

  /** Enforce retention: drop rows older than the TTL, then the oldest beyond the caps. */
  function prune() {
    let rows = readRows();
    if (!rows.length) return rows;
    const cutoff = now() - maxAgeMs;
    rows = rows.filter((r) => !Number.isFinite(r?.t) || r.t >= cutoff);
    if (rows.length > maxRecords) rows = rows.slice(-maxRecords);
    // Byte cap: keep dropping from the front until the serialised size fits.
    let bytes = rows.reduce((n, r) => n + JSON.stringify(r).length + 1, 0);
    let start = 0;
    while (bytes > maxBytes && start < rows.length - 1) {
      bytes -= JSON.stringify(rows[start]).length + 1;
      start += 1;
    }
    if (start > 0) rows = rows.slice(start);
    writeRows(rows);
    return rows;
  }

  function fileTooBig() {
    try {
      return existsSync(file) && statSync(file).size > maxBytes;
    } catch {
      return false;
    }
  }

  /**
   * Record one sample. Returns true when it was written.
   * Normal rows are kept 1-in-`sampleRate`; anomalies always (unless disabled).
   */
  function record(sample) {
    load();
    if (!isEnabled || !sample) return false;
    const anomaly = isAnomaly(sample);
    counter += 1;
    if (!anomaly) {
      if (!(counter % Math.max(1, sampleRate) === 0)) return false;
    } else if (!alwaysAnomalies) {
      return false;
    }
    const row = { t: now(), ...sample };
    ensureDir();
    try {
      appendFileSync(file, JSON.stringify(row) + '\n', { encoding: 'utf8', mode: 0o600 });
    } catch (err) {
      log(`[bridge] media-key-capture append failed: ${err.message}`);
      return false;
    }
    // Cheap amortised retention: prune once the file or count crosses the cap.
    let count = 0;
    try { count = existsSync(file) ? readFileSync(file, 'utf8').split('\n').filter(Boolean).length : 0; } catch {}
    if (fileTooBig() || count > maxRecords) prune();
    return true;
  }

  /** Newest `limit` samples, chronological (oldest first). */
  function read({ limit = 200 } = {}) {
    load();
    const rows = readRows().sort((a, b) => (a.t || 0) - (b.t || 0));
    const n = Math.max(1, Math.min(Number(limit) || 200, maxRecords));
    return rows.slice(-n);
  }

  /** Aggregate counts by stage, key state and message type — the actual answer. */
  function stats() {
    load();
    const rows = readRows();
    const by = (field) => rows.reduce((acc, r) => {
      const k = r[field] === undefined || r[field] === null || r[field] === '' ? '(none)' : String(r[field]);
      acc[k] = (acc[k] || 0) + 1;
      return acc;
    }, {});
    return {
      total: rows.length,
      enabled: isEnabled,
      sampleRate,
      byStage: by('stage'),
      bySource: by('src'),
      byKeyState: by('key'),
      byMessageType: by('type'),
      // The headline the audit could not produce: MEDIA rows seen at ingest
      // whose key was absent or zero-length (not a plain text message, which
      // has no key by design).
      emptyKeyAtIngest: rows.filter((r) => r.stage === 'ingest' && r.media && r.key !== KEY_STATES.PRESENT).length,
      noPayload: rows.filter((r) => r.hasMsg === false).length,
      oldest: rows.length ? rows[0].t : null,
      newest: rows.length ? rows[rows.length - 1].t : null,
    };
  }

  function clear() {
    try { if (existsSync(file)) unlinkSync(file); return true; } catch { return false; }
  }

  function setEnabled(value) {
    load();
    isEnabled = Boolean(value);
    persistState();
    return isEnabled;
  }

  return {
    record,
    read,
    stats,
    clear,
    load,
    prune,
    setEnabled,
    isEnabled: () => { load(); return isEnabled; },
    get enabled() { load(); return isEnabled; },
    file,
  };
}
