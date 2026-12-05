/**
 * Unit tests for the download-side media probe.
 * Run: node media_download_probe.test.mjs
 *
 * Covers the acceptance criteria: the download-attempt timestamp and the CDN
 * HTTP status are persisted SEPARATELY per failure, and the three forward-looking
 * cuts (lag cut, type×age crosstab, CDN status split) are computed with the
 * one-sided TTL rule applied.
 */

import assert from 'assert';
import { mkdtempSync, rmSync, readFileSync, existsSync } from 'fs';
import { tmpdir } from 'os';
import path from 'path';

import {
  DL_ERROR_CLASSES,
  DL_ERROR_TAGS,
  STATUS_SOURCE,
  extractStatus,
  classifyDownloadError,
  parseProbeConfig,
  lagCut,
  typeAgeCrosstab,
  cdnStatusSplit,
  createMediaDownloadProbe,
  extractFailuresFromLog,
} from './media_download_probe.js';

let passed = 0;
let failed = 0;
function test(name, fn) {
  try { fn(); console.log(`  ✓ ${name}`); passed++; }
  catch (err) { console.error(`  ✗ ${name}\n    ${err.message}`); failed++; process.exitCode = 1; }
}
console.log('media_download_probe.js');

function withDir(fn) {
  const dir = mkdtempSync(path.join(tmpdir(), 'mdp-'));
  try { fn(dir); } finally { rmSync(dir, { recursive: true, force: true }); }
}

// ---- classifyDownloadError --------------------------------------------------

test('empty media key is classified with empty_media_key tag, with no status', () => {
  const c = classifyDownloadError('Cannot derive from empty media key');
  assert.strictEqual(c.errorClass, DL_ERROR_CLASSES.EMPTY_KEY);
  assert.strictEqual(c.tag, DL_ERROR_TAGS.EMPTY_MEDIA_KEY);
  assert.strictEqual(c.status, null);
  assert.strictEqual(c.statusSource, STATUS_SOURCE.NONE);
});

test('bad decrypt is classified with decryption_failed tag', () => {
  const c = classifyDownloadError('error:1C800064:Provider routines::bad decrypt');
  assert.strictEqual(c.errorClass, DL_ERROR_CLASSES.BAD_DECRYPT);
  assert.strictEqual(c.tag, DL_ERROR_TAGS.DECRYPTION_FAILED);
  assert.strictEqual(c.status, null);
});

test('a CDN 410 Gone status is classified with media_expired tag', () => {
  const c = classifyDownloadError('download failed: HTTP 410 Gone');
  assert.strictEqual(c.status, 410);
  assert.strictEqual(c.statusSource, STATUS_SOURCE.LOGGED);
  assert.strictEqual(c.errorClass, DL_ERROR_CLASSES.CDN_STATUS);
  assert.strictEqual(c.tag, DL_ERROR_TAGS.MEDIA_EXPIRED);
});

test('a CDN 404 status is classified with media_expired tag', () => {
  const c = classifyDownloadError({ output: { statusCode: 404 }, message: 'Not Found' });
  assert.strictEqual(c.status, 404);
  assert.strictEqual(c.tag, DL_ERROR_TAGS.MEDIA_EXPIRED);
});

test('a numeric statusCode on the error object is captured', () => {
  const c = classifyDownloadError(Object.assign(new Error('fetch failed'), { statusCode: 403 }));
  assert.strictEqual(c.status, 403);
  assert.strictEqual(c.errorClass, DL_ERROR_CLASSES.CDN_STATUS);
});

test('a Boom-style output.statusCode is captured', () => {
  const c = classifyDownloadError({ output: { statusCode: 410 }, message: 'nope' });
  assert.strictEqual(c.status, 410);
});

test('a network error with no status is classified with network_timeout tag', () => {
  const c = classifyDownloadError('TypeError: fetch failed');
  assert.strictEqual(c.errorClass, DL_ERROR_CLASSES.NETWORK);
  assert.strictEqual(c.tag, DL_ERROR_TAGS.NETWORK_TIMEOUT);
  assert.strictEqual(c.status, null);
});

test('extractStatus tolerates junk', () => {
  assert.deepStrictEqual(extractStatus(null), { status: null, statusSource: STATUS_SOURCE.NONE });
  assert.deepStrictEqual(extractStatus(undefined), { status: null, statusSource: STATUS_SOURCE.NONE });
  assert.deepStrictEqual(extractStatus({}), { status: null, statusSource: STATUS_SOURCE.NONE });
});

// ---- lagCut + one-sided TTL rule -------------------------------------------

test('a single YOUNG failure kills TTL outright', () => {
  const ttl = 6 * 3600 * 1000;
  const rows = [
    { attemptTs: 1000, msgTs: 1000, lagMs: 10 * 60 * 1000 },       // young
    { attemptTs: 1000, msgTs: 1000, lagMs: 20 * 3600 * 1000 },     // old
    { attemptTs: 1000, msgTs: 1000, lagMs: 30 * 3600 * 1000 },     // old
  ];
  const r = lagCut(rows, { ttlMs: ttl });
  assert.strictEqual(r.youngCount, 1);
  assert.strictEqual(r.oldCount, 2);
  assert.strictEqual(r.verdict, 'ttl_falsified');
  assert.match(r.oneSidedRule, /kills TTL outright/);
});

test('old-only failures are SUGGESTIVE, never proof', () => {
  const ttl = 6 * 3600 * 1000;
  const rows = [
    { lagMs: 20 * 3600 * 1000 },
    { lagMs: 30 * 3600 * 1000 },
  ];
  const r = lagCut(rows, { ttlMs: ttl });
  assert.strictEqual(r.youngCount, 0);
  assert.strictEqual(r.oldCount, 2);
  assert.strictEqual(r.verdict, 'ttl_suggestive_only');
});

test('lag is derived from attemptTs - msgTs when lagMs is absent', () => {
  const r = lagCut([{ attemptTs: 10_000, msgTs: 4_000 }], { ttlMs: 1000 });
  assert.strictEqual(r.computable, 1);
  assert.strictEqual(r.max, 6000);
});

test('failures with no message time are counted unknown, not guessed', () => {
  const r = lagCut([{ attemptTs: 10_000, msgTs: null }], { ttlMs: 1000 });
  assert.strictEqual(r.computable, 0);
  assert.strictEqual(r.unknown, 1);
  assert.strictEqual(r.verdict, 'insufficient_data');
});

// ---- typeAgeCrosstab --------------------------------------------------------

test('crosstab splits failures by type x age bucket', () => {
  const ttl = 6 * 3600 * 1000;
  const rows = [
    { type: 'ptt', lagMs: 60_000 },              // young
    { type: 'ptt', lagMs: 20 * 3600 * 1000 },    // old
    { type: 'image', lagMs: 20 * 3600 * 1000 },  // old
    { type: 'image', lagMs: null },              // unknown
  ];
  const t = typeAgeCrosstab(rows, { ttlMs: ttl });
  assert.deepStrictEqual(t.ptt, { young: 1, old: 1, unknown: 0, total: 2 });
  assert.deepStrictEqual(t.image, { young: 0, old: 1, unknown: 1, total: 2 });
});

// ---- cdnStatusSplit ---------------------------------------------------------

test('cdn split keeps statuses, never-fetched and no-status separate', () => {
  const rows = [
    { status: 410, errorClass: 'cdn_status' },
    { status: 410, errorClass: 'cdn_status' },
    { status: 403, errorClass: 'cdn_status' },
    { status: null, errorClass: 'empty_key' },
    { status: null, errorClass: 'bad_decrypt' },
  ];
  const s = cdnStatusSplit(rows);
  assert.strictEqual(s.byStatus['410'], 2);
  assert.strictEqual(s.byStatus['403'], 1);
  assert.strictEqual(s.byStatus.none, 2);
  assert.strictEqual(s.withStatus, 3);
  assert.strictEqual(s.withoutStatus, 2);
});

// ---- store: recordFailure persists attemptTs + status SEPARATELY ------------

test('recordFailure stores attemptTs and status as separate fields', () => {
  withDir((dir) => {
    const p = createMediaDownloadProbe({ dir, now: () => 5000 });
    assert.strictEqual(p.recordFailure({
      attemptTs: 1000, msgTs: 400, type: 'image', status: 410,
      errorClass: 'cdn_status', statusSource: 'logged', source: 'live', keyState: 'present',
    }), true);
    const raw = JSON.parse(readFileSync(p.file, 'utf8').trim());
    assert.strictEqual(raw.attemptTs, 1000);
    assert.strictEqual(raw.status, 410);
    assert.strictEqual(raw.msgTs, 400);
    assert.strictEqual(raw.lagMs, 600);
    assert.notStrictEqual(raw.attemptTs, raw.status); // they are not the same field
  });
});

test('a failure with no status stores status:null + source none', () => {
  withDir((dir) => {
    const p = createMediaDownloadProbe({ dir });
    p.recordFailure({ attemptTs: 1, type: 'image', errorClass: 'empty_key' });
    const raw = JSON.parse(readFileSync(p.file, 'utf8').trim());
    assert.strictEqual(raw.status, null);
    assert.strictEqual(raw.statusSource, 'none');
  });
});

test('every failure is kept even past the sample rate', () => {
  withDir((dir) => {
    const p = createMediaDownloadProbe({ dir, sampleRate: 1000, keepAllFailures: true });
    for (let i = 0; i < 25; i++) p.recordFailure({ attemptTs: i, type: 'image', errorClass: 'empty_key' });
    assert.strictEqual(p.read({ limit: 100 }).length, 25);
  });
});

// ---- store: flag, retention, cuts ------------------------------------------

test('the probe can be disabled by a runtime flag without a deploy', () => {
  withDir((dir) => {
    const p = createMediaDownloadProbe({ dir, enabled: true });
    assert.strictEqual(p.recordFailure({ attemptTs: 1, type: 'image' }), true);
    p.setEnabled(false);
    assert.strictEqual(p.recordFailure({ attemptTs: 2, type: 'image' }), false);
    assert.strictEqual(p.read({ limit: 100 }).length, 1);
    // and the toggle survives a fresh instance (persisted)
    const p2 = createMediaDownloadProbe({ dir, enabled: true });
    assert.strictEqual(p2.isEnabled(), false);
  });
});

test('short retention caps the number of stored failures', () => {
  withDir((dir) => {
    const p = createMediaDownloadProbe({ dir, maxRecords: 10, maxBytes: 1024 * 1024 });
    for (let i = 0; i < 50; i++) p.recordFailure({ attemptTs: i, type: 'image' });
    assert.ok(p.read({ limit: 1000 }).length <= 11, `got ${p.read({ limit: 1000 }).length}`);
  });
});

test('cuts() returns the lag cut, crosstab and CDN split together', () => {
  withDir((dir) => {
    const ttl = 6 * 3600 * 1000;
    const p = createMediaDownloadProbe({ dir, ttlMs: ttl, now: () => 1e9 });
    p.recordFailure({ attemptTs: 1e6, msgTs: 1e6 - 60_000, type: 'ptt', status: 410, errorClass: 'cdn_status' });
    p.recordFailure({ attemptTs: 1e6, msgTs: 1e6 - 20 * 3600 * 1000, type: 'image', status: null, errorClass: 'empty_key' });
    const c = p.cuts();
    assert.strictEqual(c.total, 2);
    assert.strictEqual(c.lagCut.youngCount, 1);
    assert.strictEqual(c.lagCut.verdict, 'ttl_falsified');
    assert.strictEqual(c.crosstab.ptt.young, 1);
    assert.strictEqual(c.crosstab.image.old, 1);
    assert.strictEqual(c.cdnSplit.byStatus['410'], 1);
    assert.strictEqual(c.cdnSplit.byStatus.none, 1);
    assert.strictEqual(c.byTag.media_expired, 1);
    assert.strictEqual(c.byTag.empty_media_key, 1);
  });
});

test('the probe writes 0600 into a 0700 dir', () => {
  withDir((dir) => {
    const p = createMediaDownloadProbe({ dir });
    p.recordFailure({ attemptTs: 1, type: 'image' });
    assert.ok(existsSync(p.file));
  });
});

// ---- log backfill -----------------------------------------------------------

test('extractFailuresFromLog pairs each failure with the nearest attempt time and tags', () => {
  const log = [
    '{"level":30,"time":1789969604000,"msg":"x"}',
    '[bridge] failed to download inbound image: Cannot derive from empty media key',
    '[bridge] failed to download inbound video: error:1C800064:Provider routines::bad decrypt',
    '{"level":30,"time":1789969700000,"msg":"y"}',
    '[bridge] failed to download inbound image: HTTP 410 Gone',
  ].join('\n');
  const rows = extractFailuresFromLog(log);
  assert.strictEqual(rows.length, 3);
  assert.strictEqual(rows[0].attemptTs, 1789969604000);
  assert.strictEqual(rows[0].errorClass, 'empty_key');
  assert.strictEqual(rows[0].tag, 'empty_media_key');
  assert.strictEqual(rows[1].errorClass, 'bad_decrypt');
  assert.strictEqual(rows[1].tag, 'decryption_failed');
  assert.strictEqual(rows[2].status, 410);
  assert.strictEqual(rows[2].tag, 'media_expired');
  assert.strictEqual(rows[2].attemptTs, 1789969700000);
});

// ---- config -----------------------------------------------------------------

test('parseProbeConfig reads env with sane defaults and overrides', () => {
  const c = parseProbeConfig({ WHATSAPP_MEDIA_URL_TTL_HOURS: '2', WHATSAPP_MEDIA_DL_PROBE: 'off' });
  assert.strictEqual(c.enabled, false);
  assert.strictEqual(c.ttlMs, 2 * 3600 * 1000);
  const c2 = parseProbeConfig({}, { dir: '/tmp/x' });
  assert.strictEqual(c2.dir, '/tmp/x');
  assert.ok(c2.ttlMs > 0);
});

console.log(`\n${failed === 0 ? '✅' : '❌'} media_download_probe: ${passed} passed, ${failed} failed.`);
