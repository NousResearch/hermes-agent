/**
 * Download-side instrumentation for the WhatsApp media-failure audit.
 *
 * WHY THIS EXISTS
 * ---------------
 * The audit of the 2,545 no-body messages could not run three of its cuts on
 * old data because the failure rows stored only the MESSAGE's own time and no
 * CDN HTTP status:
 *
 *   - the LAG cut            (message-age-at-failure = attemptTs - msgTs)
 *   - the TYPE x AGE crosstab (needs attempt time + media type together)
 *   - the CDN STATUS split    (needs the HTTP status, separate from the
 *                              decrypt error, so a 403/410 lands in its own
 *                              bucket instead of being smeared into "bad
 *                              decrypt")
 *
 * This module is the instrumentation that makes those three cuts computable
 * GOING FORWARD. It persists, for every failed download, the DOWNLOAD-ATTEMPT
 * TIMESTAMP and the CDN HTTP STATUS as SEPARATE fields (never folded into the
 * error string), together with the media type, the message's own time, the
 * key state and the source (live vs history-sync).
 *
 * The one-sided TTL reporting rule is baked into `cuts()`:
 *   - a single YOUNG failure (lag < the URL TTL) kills the TTL theory outright
 *     — a fresh URL cannot have expired;
 *   - a pile of OLD-only failures is merely SUGGESTIVE and is labelled so.
 *
 * DESIGN CONSTRAINTS (mirrors media_key_capture.js / chat_history.js):
 *   - sampled          : normal rows 1-in-N; every FAILURE is always kept.
 *   - short retention  : bounded rows, bytes and a TTL; pruned on write.
 *   - access-controlled: written 0600 into a 0700 dir; read over the loopback
 *                        bridge behind a shared token.
 *   - killable by flag : env default AND a persisted runtime toggle (no deploy).
 *   - privacy-minimal  : NO bodies, NO media bytes, NO full JIDs, NO keys.
 *
 * Dependency-free and unit-testable (no Baileys, no Express).
 */

import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'fs';
import path from 'path';

/** Coarse classes a download failure falls into. */
export const DL_ERROR_CLASSES = Object.freeze({
  EMPTY_KEY: 'empty_key',     // key missing/zero-length — no fetch was even attempted
  BAD_DECRYPT: 'bad_decrypt', // bytes fetched but the MAC check failed
  CDN_STATUS: 'cdn_status',   // the CDN answered with a non-2xx status
  NETWORK: 'network',         // transport error / fetch failed / timeout
  OTHER: 'other',
});

/** Structured diagnostic tags for download failures. */
export const DL_ERROR_TAGS = Object.freeze({
  MEDIA_EXPIRED: 'media_expired',
  EMPTY_MEDIA_KEY: 'empty_media_key',
  DECRYPTION_FAILED: 'decryption_failed',
  NETWORK_TIMEOUT: 'network_timeout',
  CDN_ERROR: 'cdn_error',
  OTHER: 'other',
});

/** How the persisted `status` value was obtained. */
export const STATUS_SOURCE = Object.freeze({
  LOGGED: 'logged',     // a real HTTP status surfaced by the fetch layer
  INFERRED: 'inferred', // derived from the error signature (backfill only)
  NONE: 'none',         // no CDN response was captured for this failure
});

const CDN_STATUS_RE = /\b(403|404|410|429|500|502|503|504)\b/;

/**
 * Extract a numeric CDN HTTP status from an error object/message, if one is
 * present. Baileys surfaces it either as `err.statusCode`, `err.output.statusCode`
 * (Boom), `err.response.status` (axios/fetch wrapper) or inline in the text.
 * Returns { status, statusSource } — status is null when nothing was captured.
 */
export function extractStatus(err) {
  if (err === undefined || err === null) return { status: null, statusSource: STATUS_SOURCE.NONE };
  const cands = [
    err?.statusCode,
    err?.status,
    err?.output?.statusCode,
    err?.response?.status,
    err?.response?.statusCode,
    err?.cause?.statusCode,
  ];
  for (const c of cands) {
    const n = Number(c);
    if (Number.isFinite(n) && n >= 100 && n < 600) {
      return { status: n, statusSource: STATUS_SOURCE.LOGGED };
    }
  }
  const msg = typeof err === 'string' ? err : String(err?.message || err?.error || '');
  const m = CDN_STATUS_RE.exec(msg);
  if (m) return { status: Number(m[1]), statusSource: STATUS_SOURCE.LOGGED };
  return { status: null, statusSource: STATUS_SOURCE.NONE };
}

/**
 * Classify a download failure into a coarse error class, and pull a CDN status
 * out of it. The status is returned SEPARATELY from the class so a 403/410 can
 * never be smeared into `bad_decrypt` again.
 *
 * @param {unknown} err  an Error, a message string, or a raw error string
 * @returns {{errorClass:string, status:(number|null), statusSource:string, message:string}}
 */
export function classifyDownloadError(err) {
  const message = (typeof err === 'string' ? err : String(err?.message || err?.error || err || '')).trim();
  const lower = message.toLowerCase();
  const { status, statusSource } = extractStatus(err);

  let errorClass = DL_ERROR_CLASSES.OTHER;
  let tag = DL_ERROR_TAGS.OTHER;

  if (/empty media key|cannot derive from empty|no media ?key|missing media ?key/.test(lower)) {
    errorClass = DL_ERROR_CLASSES.EMPTY_KEY;
    tag = DL_ERROR_TAGS.EMPTY_MEDIA_KEY;
  } else if (/bad decrypt|bad mac|unsupported state|invalid mac/.test(lower)) {
    errorClass = DL_ERROR_CLASSES.BAD_DECRYPT;
    tag = DL_ERROR_TAGS.DECRYPTION_FAILED;
  } else if (status !== null) {
    errorClass = DL_ERROR_CLASSES.CDN_STATUS;
    if (
      status === 410
      || status === 404
      || (status === 403 && /expired|url|token|forbidden/i.test(lower))
      || /media_expired|expired|gone/i.test(lower)
    ) {
      tag = DL_ERROR_TAGS.MEDIA_EXPIRED;
    } else {
      tag = DL_ERROR_TAGS.CDN_ERROR;
    }
  } else if (/media_expired|expired|gone/.test(lower)) {
    errorClass = DL_ERROR_CLASSES.CDN_STATUS;
    tag = DL_ERROR_TAGS.MEDIA_EXPIRED;
  } else if (/fetch failed|network|timeout|timed out|econn|enotfound|socket|tls|aborted/.test(lower)) {
    errorClass = DL_ERROR_CLASSES.NETWORK;
    tag = DL_ERROR_TAGS.NETWORK_TIMEOUT;
  }

  return { errorClass, tag, errorTag: tag, status, statusSource, message };
}

/** Parse probe config from an env-like object, with optional overrides. */
export function parseProbeConfig(env = {}, overrides = {}) {
  const truthy = (v, dflt) => (v === undefined || v === null || v === ''
    ? dflt
    : /^(1|true|yes|on)$/i.test(String(v)));
  const num = (v, dflt) => {
    const n = Number.parseInt(String(v ?? ''), 10);
    return Number.isFinite(n) && n >= 0 ? n : dflt;
  };
  const flt = (v, dflt) => {
    const n = Number.parseFloat(String(v ?? ''));
    return Number.isFinite(n) && n >= 0 ? n : dflt;
  };
  return {
    enabled: truthy(env.WHATSAPP_MEDIA_DL_PROBE, true),
    // URL TTL assumed for the one-sided rule (hours). The media directPath is a
    // temporary CDN URL; past this age an expired path would 403/410.
    ttlMs: Math.max(1, flt(env.WHATSAPP_MEDIA_URL_TTL_HOURS, 6)) * 60 * 60 * 1000,
    sampleRate: Math.max(1, num(env.WHATSAPP_MEDIA_DL_PROBE_SAMPLE, 10)),
    keepAllFailures: truthy(env.WHATSAPP_MEDIA_DL_PROBE_KEEP_FAILURES, true),
    maxRecords: Math.max(1, num(env.WHATSAPP_MEDIA_DL_PROBE_MAX, 2000)),
    maxAgeMs: Math.max(1, num(env.WHATSAPP_MEDIA_DL_PROBE_TTL_HOURS, 72)) * 60 * 60 * 1000,
    maxBytes: Math.max(1024, num(env.WHATSAPP_MEDIA_DL_PROBE_MAX_BYTES, 1024 * 1024)),
    token: String(env.WHATSAPP_MEDIA_DL_PROBE_TOKEN || ''),
    dir: env.WHATSAPP_MEDIA_DL_PROBE_DIR || '',
    ...overrides,
  };
}

/** Age buckets used by the type×age crosstab (in ms). */
export const AGE_BUCKETS = Object.freeze([
  { label: 'young', maxMs: null },  // filled from ttlMs at call time
  { label: 'old', maxMs: Infinity },
  { label: 'unknown', maxMs: null }, // lag not computable
]);

function ageBucket(lagMs, ttlMs) {
  if (lagMs === null || lagMs === undefined || !Number.isFinite(lagMs)) return 'unknown';
  return lagMs < ttlMs ? 'young' : 'old';
}

/**
 * The lag cut: message-age-at-failure = attemptTs - msgTs, per failure.
 * Applies the one-sided TTL rule.
 */
export function lagCut(rows, { ttlMs = 6 * 60 * 60 * 1000 } = {}) {
  const lags = [];
  let unknown = 0;
  for (const r of rows) {
    const lag = Number.isFinite(r?.lagMs)
      ? r.lagMs
      : (Number.isFinite(r?.attemptTs) && Number.isFinite(r?.msgTs) ? r.attemptTs - r.msgTs : null);
    if (lag === null || !Number.isFinite(lag)) { unknown += 1; continue; }
    lags.push(lag);
  }
  lags.sort((a, b) => a - b);
  const q = (p) => (lags.length ? lags[Math.min(lags.length - 1, Math.floor(p * lags.length))] : null);
  const young = lags.filter((x) => x < ttlMs).length;
  const old = lags.length - young;
  const ttlFalsified = young > 0;
  return {
    computable: lags.length,
    unknown,
    ttlMs,
    min: lags[0] ?? null,
    p25: q(0.25),
    median: q(0.5),
    p75: q(0.75),
    p90: q(0.9),
    max: lags[lags.length - 1] ?? null,
    youngCount: young,
    oldCount: old,
    youngShare: lags.length ? young / lags.length : null,
    // One-sided rule, stated as a machine-readable verdict:
    verdict: ttlFalsified
      ? 'ttl_falsified' // a young failure kills TTL outright
      : (old > 0 ? 'ttl_suggestive_only' : 'insufficient_data'),
    oneSidedRule: 'a young failure (lag < TTL) kills TTL outright; old-only failures are suggestive, never proof',
  };
}

/**
 * The type×age crosstab: failures by media type × age bucket (young/old/unknown).
 */
export function typeAgeCrosstab(rows, { ttlMs = 6 * 60 * 60 * 1000 } = {}) {
  const table = {};
  for (const r of rows) {
    const type = r?.type || '(none)';
    const lag = Number.isFinite(r?.lagMs)
      ? r.lagMs
      : (Number.isFinite(r?.attemptTs) && Number.isFinite(r?.msgTs) ? r.attemptTs - r.msgTs : null);
    const bucket = ageBucket(lag, ttlMs);
    table[type] = table[type] || { young: 0, old: 0, unknown: 0, total: 0 };
    table[type][bucket] += 1;
    table[type].total += 1;
  }
  return table;
}

/**
 * The CDN status split: failures grouped by the captured HTTP status, with the
 * "never fetched" (empty key) and "no status captured" cases kept separate so a
 * 403/410 can never hide inside bad-decrypt again.
 */
export function cdnStatusSplit(rows) {
  const byStatus = {};
  const byClass = {};
  let withStatus = 0;
  for (const r of rows) {
    const cls = r?.errorClass || 'other';
    byClass[cls] = (byClass[cls] || 0) + 1;
    const s = r?.status;
    const key = (s === null || s === undefined || s === '') ? 'none' : String(s);
    byStatus[key] = (byStatus[key] || 0) + 1;
    if (key !== 'none') withStatus += 1;
  }
  return { byStatus, byClass, withStatus, withoutStatus: rows.length - withStatus, total: rows.length };
}

/**
 * The download-side probe store. Append-only JSONL, bounded, sampled, TTL-pruned.
 */
export function createMediaDownloadProbe({
  dir,
  enabled = true,
  ttlMs = 6 * 60 * 60 * 1000,
  sampleRate = 10,
  keepAllFailures = true,
  maxRecords = 2000,
  maxAgeMs = 72 * 60 * 60 * 1000,
  maxBytes = 1024 * 1024,
  statePath = null,
  log = () => {},
  now = () => Date.now(),
} = {}) {
  if (!dir) throw new Error('createMediaDownloadProbe requires a dir');
  const file = path.join(dir, 'downloads.jsonl');
  const stateFile = statePath || path.join(dir, 'enabled.json');

  let isEnabled = Boolean(enabled);
  let counter = 0;
  let loaded = false;

  function ensureDir() {
    try { mkdirSync(dir, { recursive: true, mode: 0o700 }); }
    catch (err) { log(`[bridge] media-dl-probe dir unavailable: ${err.message}`); }
  }

  function load() {
    if (loaded) return;
    loaded = true;
    ensureDir();
    try {
      const raw = JSON.parse(readFileSync(stateFile, 'utf8'));
      if (typeof raw?.enabled === 'boolean') isEnabled = raw.enabled;
    } catch { /* keep env default */ }
    prune();
  }

  function persistState() {
    try {
      ensureDir();
      writeFileSync(stateFile, JSON.stringify({ enabled: isEnabled, updatedAt: now() }), { encoding: 'utf8', mode: 0o600 });
    } catch (err) { log(`[bridge] media-dl-probe state write failed: ${err.message}`); }
  }

  function readRows() {
    if (!existsSync(file)) return [];
    try {
      return readFileSync(file, 'utf8').split('\n').filter(Boolean)
        .map((l) => { try { return JSON.parse(l); } catch { return null; } })
        .filter(Boolean);
    } catch (err) { log(`[bridge] media-dl-probe read failed: ${err.message}`); return []; }
  }

  function writeRows(rows) {
    const tmp = `${file}.tmp`;
    try {
      writeFileSync(tmp, rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), { encoding: 'utf8', mode: 0o600 });
      renameSync(tmp, file);
    } catch (err) {
      log(`[bridge] media-dl-probe rewrite failed: ${err.message}`);
      try { if (existsSync(tmp)) unlinkSync(tmp); } catch {}
    }
  }

  function prune() {
    let rows = readRows();
    if (!rows.length) return rows;
    const cutoff = now() - maxAgeMs;
    rows = rows.filter((r) => !Number.isFinite(r?.attemptTs) || r.attemptTs >= cutoff);
    if (rows.length > maxRecords) rows = rows.slice(-maxRecords);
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
    try { return existsSync(file) && statSync(file).size > maxBytes; } catch { return false; }
  }

  /**
   * Record ONE failed download.
   *
   * `attemptTs` (the moment the download was attempted) and `status` (the CDN
   * HTTP status) are persisted as SEPARATE fields — never merged into the error
   * string — which is the whole point of this instrumentation.
   *
   * @param {object} f
   * @param {number} [f.attemptTs]  download-attempt time (ms epoch); defaults to now()
   * @param {number} [f.msgTs]      the message's own time (ms epoch) — for the lag
   * @param {string} [f.type]       media type (image/video/audio/ptt/document/sticker/…)
   * @param {number|null} [f.status] CDN HTTP status, if captured
   * @param {string} [f.errorClass]
   * @param {string} [f.source]     'live' | 'history_sync'
   * @param {string} [f.keyState]   absent | zero_length | present
   * @param {string} [f.chat]       already-redacted chat id
   * @param {boolean} [f.failure]   true for a real failure (always kept)
   */
  function recordFailure(f = {}) {
    load();
    if (!isEnabled) return false;
    const failure = f.failure !== false;
    counter += 1;
    if (!failure) {
      if (!(counter % Math.max(1, sampleRate) === 0)) return false;
    } else if (!keepAllFailures) {
      if (!(counter % Math.max(1, sampleRate) === 0)) return false;
    }
    const attemptTs = Number.isFinite(f.attemptTs) ? f.attemptTs : now();
    const msgTs = Number.isFinite(f.msgTs) ? f.msgTs : null;
    const lagMs = (Number.isFinite(attemptTs) && Number.isFinite(msgTs)) ? attemptTs - msgTs : null;
    const inferred = (f.err && (!f.errorClass || (!f.tag && !f.errorTag)))
      ? classifyDownloadError(f.status ? Object.assign(new Error(String(f.err)), { statusCode: f.status }) : f.err)
      : null;
    const errorClass = f.errorClass || inferred?.errorClass || DL_ERROR_CLASSES.OTHER;
    const tag = f.tag || f.errorTag || inferred?.tag || (
      errorClass === DL_ERROR_CLASSES.EMPTY_KEY ? DL_ERROR_TAGS.EMPTY_MEDIA_KEY
      : errorClass === DL_ERROR_CLASSES.BAD_DECRYPT ? DL_ERROR_TAGS.DECRYPTION_FAILED
      : errorClass === DL_ERROR_CLASSES.NETWORK ? DL_ERROR_TAGS.NETWORK_TIMEOUT
      : errorClass === DL_ERROR_CLASSES.CDN_STATUS ? (f.status === 410 || f.status === 404 ? DL_ERROR_TAGS.MEDIA_EXPIRED : DL_ERROR_TAGS.CDN_ERROR)
      : DL_ERROR_TAGS.OTHER
    );
    const row = {
      attemptTs,
      msgTs,
      lagMs,
      status: (f.status === undefined || f.status === null) ? null : Number(f.status),
      statusSource: f.statusSource || (f.status === undefined || f.status === null ? STATUS_SOURCE.NONE : STATUS_SOURCE.LOGGED),
      errorClass,
      errorTag: tag,
      tag,
      type: f.type || '',
      source: f.source || 'live',
      keyState: f.keyState || '',
      chat: f.chat || '',
      err: f.err ? String(f.err).slice(0, 160) : '',
      recordedAt: now(),
    };
    ensureDir();
    try { appendFileSync(file, JSON.stringify(row) + '\n', { encoding: 'utf8', mode: 0o600 }); }
    catch (err) { log(`[bridge] media-dl-probe append failed: ${err.message}`); return false; }
    let count = 0;
    try { count = existsSync(file) ? readFileSync(file, 'utf8').split('\n').filter(Boolean).length : 0; } catch {}
    if (fileTooBig() || count > maxRecords) prune();
    return true;
  }

  function read({ limit = 500 } = {}) {
    load();
    const rows = readRows().sort((a, b) => (a.attemptTs || 0) - (b.attemptTs || 0));
    const n = Math.max(1, Math.min(Number(limit) || 500, maxRecords));
    return rows.slice(-n);
  }

  /** The three forward-looking cuts, computed from the captured failures. */
  function cuts() {
    load();
    const rows = readRows();
    return {
      total: rows.length,
      ttlMs,
      lagCut: lagCut(rows, { ttlMs }),
      crosstab: typeAgeCrosstab(rows, { ttlMs }),
      cdnSplit: cdnStatusSplit(rows),
      byTag: rows.reduce((a, r) => { const k = r.tag || r.errorTag || r.errorClass || 'other'; a[k] = (a[k] || 0) + 1; return a; }, {}),
      bySource: rows.reduce((a, r) => { const k = r.source || 'live'; a[k] = (a[k] || 0) + 1; return a; }, {}),
      byType: rows.reduce((a, r) => { const k = r.type || '(none)'; a[k] = (a[k] || 0) + 1; return a; }, {}),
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
    recordFailure,
    read,
    cuts,
    clear,
    load,
    prune,
    setEnabled,
    isEnabled: () => { load(); return isEnabled; },
    get enabled() { load(); return isEnabled; },
    file,
  };
}

/**
 * Backfill helper: parse `[bridge] failed to download inbound <type>: <err>`
 * lines out of a bridge log, attaching the nearest preceding pino `"time":…`
 * as the attempt timestamp. Returns plain rows ready for `recordFailure`.
 *
 * This is how the probe is primed from the pre-instrumentation log so the cuts
 * can be run on real history while fresh capture accrues.
 */
export function extractFailuresFromLog(logText) {
  const lines = String(logText || '').split('\n');
  const pino = [];
  const fails = [];
  for (let i = 0; i < lines.length; i++) {
    const t = /"time":(\d{13})/.exec(lines[i]);
    if (t) pino.push([i, Number(t[1])]);
    const f = /^\[bridge\] failed to download inbound (\w+): (.*)$/.exec(lines[i]);
    if (f) fails.push([i, f[1], f[2]]);
  }
  const nearest = (idx) => {
    let best = null;
    for (const [j, t] of pino) { if (j <= idx) best = t; else break; }
    if (best === null && pino.length) best = pino[0][1];
    return best;
  };
  return fails.map(([idx, type, err]) => {
    const { errorClass, tag, errorTag, status, statusSource } = classifyDownloadError(err);
    return { attemptTs: nearest(idx), type, err, errorClass, tag, errorTag, status, statusSource };
  });
}
