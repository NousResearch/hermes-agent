/**
 * Unit tests for the going-forward ingest/parse media-key capture.
 * Run: node media_key_capture.test.mjs
 *
 * These cover the acceptance criteria: capture at ingest AND parse, records
 * message type + key state, is sampled, has short retention, and can be
 * disabled by a flag (runtime, persisted) — plus the privacy guarantees.
 */

import assert from 'assert';
import { mkdtempSync, rmSync, statSync, readFileSync, existsSync } from 'fs';
import { tmpdir } from 'os';
import path from 'path';

import {
  KEY_STATES,
  mediaKeyState,
  mediaKeyBytes,
  unwrapEnvelope,
  mediaFieldOf,
  contentHasText,
  describeIngest,
  describeParse,
  isAnomaly,
  parseCaptureConfig,
  createMediaKeyCapture,
} from './media_key_capture.js';

let passed = 0;
let failed = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`  ✓ ${name}`);
    passed++;
  } catch (err) {
    console.error(`  ✗ ${name}\n    ${err.message}`);
    failed++;
    process.exitCode = 1;
  }
}

console.log('media_key_capture.js');

function withDir(fn) {
  const dir = mkdtempSync(path.join(tmpdir(), 'mkc-'));
  try { fn(dir); } finally { rmSync(dir, { recursive: true, force: true }); }
}

const BUF = (n) => Buffer.alloc(n, 7);

// ---- mediaKeyState ----------------------------------------------------------

test('mediaKeyState classifies absent / zero_length / present', () => {
  assert.strictEqual(mediaKeyState(undefined), KEY_STATES.ABSENT);
  assert.strictEqual(mediaKeyState(null), KEY_STATES.ABSENT);
  assert.strictEqual(mediaKeyState(Buffer.alloc(0)), KEY_STATES.ZERO_LENGTH);
  assert.strictEqual(mediaKeyState(''), KEY_STATES.ZERO_LENGTH);
  assert.strictEqual(mediaKeyState([]), KEY_STATES.ZERO_LENGTH);
  assert.strictEqual(mediaKeyState(BUF(32)), KEY_STATES.PRESENT);
  assert.strictEqual(mediaKeyState('AAAA'), KEY_STATES.PRESENT);
});

test('mediaKeyState handles Buffer / Uint8Array / ArrayBuffer / protobuf Bytes', () => {
  assert.strictEqual(mediaKeyState(new Uint8Array(0)), KEY_STATES.ZERO_LENGTH);
  assert.strictEqual(mediaKeyState(new Uint8Array(16)), KEY_STATES.PRESENT);
  assert.strictEqual(mediaKeyState(new ArrayBuffer(16)), KEY_STATES.PRESENT);
  assert.strictEqual(mediaKeyState({ data: new Uint8Array(32) }), KEY_STATES.PRESENT);
  assert.strictEqual(mediaKeyState({ data: new Uint8Array(0) }), KEY_STATES.ZERO_LENGTH);
  // A shape we cannot measure must not be reported as present.
  assert.strictEqual(mediaKeyState({ nonsense: true }), KEY_STATES.ABSENT);
});

test('mediaKeyBytes reports a length, never the bytes', () => {
  assert.strictEqual(mediaKeyBytes(BUF(32)), 32);
  assert.strictEqual(mediaKeyBytes(Buffer.alloc(0)), 0);
  assert.strictEqual(mediaKeyBytes(undefined), 0);
  assert.strictEqual(mediaKeyBytes({}), 0);
});

// ---- envelope / field helpers ----------------------------------------------

test('unwrapEnvelope peels viewOnce + ephemeral + documentWithCaption', () => {
  const inner = { imageMessage: { mediaKey: BUF(32) } };
  assert.deepStrictEqual(unwrapEnvelope({ viewOnceMessageV2Extension: { message: inner } }), inner);
  assert.deepStrictEqual(unwrapEnvelope({ ephemeralMessage: { message: { viewOnceMessage: { message: inner } } } }), inner);
  assert.deepStrictEqual(unwrapEnvelope({ documentWithCaptionMessage: { message: inner } }), inner);
});

test('mediaFieldOf finds the media field', () => {
  assert.strictEqual(mediaFieldOf({ imageMessage: {} }), 'imageMessage');
  assert.strictEqual(mediaFieldOf({ conversation: 'hi' }), '');
  assert.strictEqual(mediaFieldOf(null), '');
});

test('contentHasText sees plain + extended + caption text', () => {
  assert.ok(contentHasText({ conversation: 'hi' }));
  assert.ok(contentHasText({ extendedTextMessage: { text: 'hi' } }));
  assert.ok(contentHasText({ imageMessage: { caption: 'hi' } }));
  assert.ok(!contentHasText({ imageMessage: {} }));
});

// ---- describeIngest (INGEST stage) -----------------------------------------

test('describeIngest: an empty mediaKey is recorded as zero_length', () => {
  const msg = {
    key: { remoteJid: '628123456789@s.whatsapp.net', fromMe: false },
    message: { imageMessage: { mediaKey: Buffer.alloc(0), url: 'https://mmg.whatsapp.net/x' } },
  };
  const row = describeIngest(msg, { redactId: () => '…6789@s.whatsapp.net' });
  assert.strictEqual(row.stage, 'ingest');
  assert.strictEqual(row.type, 'imageMessage');
  assert.strictEqual(row.key, KEY_STATES.ZERO_LENGTH);
  assert.strictEqual(row.keyBytes, 0);
  assert.ok(row.hasUrl);
  assert.strictEqual(row.hasMsg, true);
  assert.strictEqual(row.chat, '…6789@s.whatsapp.net');
});

test('describeIngest: a message with NO payload (bad decrypt) is captured', () => {
  const msg = { key: { remoteJid: '628123456789@s.whatsapp.net', fromMe: false }, message: null };
  const row = describeIngest(msg);
  assert.strictEqual(row.hasMsg, false);
  assert.strictEqual(row.key, KEY_STATES.ABSENT);
  assert.strictEqual(row.type, '');
});

test('describeIngest: a present key is recorded as present', () => {
  const msg = { key: { remoteJid: 'x@g.us' }, message: { videoMessage: { mediaKey: BUF(32) } } };
  const row = describeIngest(msg);
  assert.strictEqual(row.key, KEY_STATES.PRESENT);
  assert.strictEqual(row.group, true);
});

test('describeIngest: a stub/system message is flagged', () => {
  const msg = { key: { remoteJid: 'x@g.us' }, message: { conversation: '' }, messageStubType: 20 };
  const row = describeIngest(msg);
  assert.strictEqual(row.stubType, 20);
  assert.ok(isAnomaly(row));
});

test('describeIngest: records NO body text and NO key bytes', () => {
  const msg = {
    key: { remoteJid: '628123456789@s.whatsapp.net' },
    message: { imageMessage: { mediaKey: Buffer.from('SUPERSECRETKEYBYTES'), caption: 'my secret caption' } },
  };
  const json = JSON.stringify(describeIngest(msg));
  assert.ok(!json.includes('SUPERSECRETKEYBYTES'));
  assert.ok(!json.includes('my secret caption'));
  assert.ok(!json.includes('628123456789'));
});

// ---- describeParse (PARSE stage) -------------------------------------------

test('describeParse: records resolved type + key state + failures', () => {
  const event = {
    nativeType: 'imageMessage',
    mediaType: 'image',
    hasMedia: true,
    body: '',
    chatId: '628123456789@s.whatsapp.net',
    mediaKeyInfo: { field: 'imageMessage', state: KEY_STATES.PRESENT, bytes: 32, hasUrl: true },
    mediaFailures: ['image'],
  };
  const row = describeParse(event, { redactId: () => '…6789@s.whatsapp.net' });
  assert.strictEqual(row.stage, 'parse');
  assert.strictEqual(row.type, 'imageMessage');
  assert.strictEqual(row.key, KEY_STATES.PRESENT);
  assert.strictEqual(row.mediaFailures, 1);
  assert.strictEqual(row.bodyEmpty, true);
  assert.ok(isAnomaly(row));
});

test('describeParse: tolerates a missing mediaKeyInfo', () => {
  const row = describeParse({ nativeType: 'conversation', body: 'hi' });
  assert.strictEqual(row.key, KEY_STATES.ABSENT);
  assert.strictEqual(row.mediaFailures, 0);
  assert.ok(!isAnomaly(row));
});

// ---- isAnomaly --------------------------------------------------------------

test('isAnomaly: only anomalous rows are always-kept', () => {
  assert.ok(isAnomaly({ media: true, key: KEY_STATES.ZERO_LENGTH }));
  assert.ok(isAnomaly({ media: true, key: KEY_STATES.ABSENT }));
  assert.ok(isAnomaly({ media: true, key: KEY_STATES.PRESENT, hasMsg: false }));
  assert.ok(isAnomaly({ media: true, key: KEY_STATES.PRESENT, stubType: 2 }));
  assert.ok(isAnomaly({ media: true, key: KEY_STATES.PRESENT, mediaFailures: 1 }));
  assert.ok(!isAnomaly({ media: true, key: KEY_STATES.PRESENT, hasMsg: true, bodyEmpty: false }));
  // A plain text message has no mediaKey by design — never an anomaly.
  assert.ok(!isAnomaly({ media: false, key: KEY_STATES.ABSENT, hasMsg: true }));
  assert.ok(!isAnomaly(null));
});

// ---- parseCaptureConfig -----------------------------------------------------

test('parseCaptureConfig: defaults are on, sampled, short retention', () => {
  const c = parseCaptureConfig({});
  assert.strictEqual(c.enabled, true);
  assert.strictEqual(c.sampleRate, 20);
  assert.strictEqual(c.maxRecords, 1000);
  assert.strictEqual(c.maxAgeMs, 6 * 60 * 60 * 1000);
});

test('parseCaptureConfig: env overrides work and the flag can disable it', () => {
  const c = parseCaptureConfig({
    WHATSAPP_MEDIA_KEY_CAPTURE: 'false',
    WHATSAPP_MEDIA_KEY_CAPTURE_SAMPLE: '5',
    WHATSAPP_MEDIA_KEY_CAPTURE_TTL_HOURS: '1',
    WHATSAPP_MEDIA_KEY_CAPTURE_MAX: '50',
    WHATSAPP_MEDIA_KEY_CAPTURE_TOKEN: 's3cret',
  });
  assert.strictEqual(c.enabled, false);
  assert.strictEqual(c.sampleRate, 5);
  assert.strictEqual(c.maxAgeMs, 60 * 60 * 1000);
  assert.strictEqual(c.maxRecords, 50);
  assert.strictEqual(c.token, 's3cret');
});

// ---- createMediaKeyCapture: sampling ---------------------------------------

test('THE FIX: anomalies are captured even under a harsh sample rate', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, sampleRate: 1000, alwaysAnomalies: true });
    // 500 normal rows would all be sampled away; 1 anomaly must survive.
    for (let i = 0; i < 500; i++) {
      cap.record({ stage: 'ingest', src: 'upsert', type: 'conversation', media: false, key: KEY_STATES.PRESENT, hasMsg: true });
    }
    cap.record({ stage: 'ingest', src: 'upsert', type: 'imageMessage', media: true, key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    const rows = cap.read({ limit: 1000 });
    assert.strictEqual(rows.length, 1);
    assert.strictEqual(rows[0].key, KEY_STATES.ZERO_LENGTH);
  });
});

test('sampling keeps roughly 1-in-N of normal rows', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, sampleRate: 10, alwaysAnomalies: false });
    for (let i = 0; i < 100; i++) {
      cap.record({ stage: 'parse', type: 'conversation', key: KEY_STATES.PRESENT, hasMsg: true });
    }
    const rows = cap.read({ limit: 1000 });
    assert.strictEqual(rows.length, 10);
  });
});

// ---- retention --------------------------------------------------------------

test('short retention: maxRecords bounds the store', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, maxRecords: 25, alwaysAnomalies: true, sampleRate: 1 });
    for (let i = 0; i < 200; i++) cap.record({ stage: 'ingest', type: 'imageMessage', key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    assert.ok(cap.read({ limit: 1000 }).length <= 25);
  });
});

test('short retention: TTL prunes rows older than maxAgeMs', () => {
  withDir((dir) => {
    let clock = 1_000_000;
    const cap = createMediaKeyCapture({ dir, maxAgeMs: 60_000, now: () => clock, sampleRate: 1 });
    cap.record({ stage: 'ingest', type: 'imageMessage', key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    assert.strictEqual(cap.read().length, 1);
    clock += 120_000; // two minutes later — the row is stale
    cap.prune();
    assert.strictEqual(cap.read().length, 0);
  });
});

test('short retention: maxBytes caps the on-disk file', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, maxBytes: 4096, maxRecords: 100000, sampleRate: 1 });
    for (let i = 0; i < 500; i++) {
      cap.record({ stage: 'ingest', src: 'upsert', type: 'imageMessage', key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    }
    assert.ok(statSync(cap.file).size <= 4096, `file was ${statSync(cap.file).size} bytes`);
  });
});

// ---- kill switch ------------------------------------------------------------

test('the capture can be disabled at runtime WITHOUT a deploy', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, sampleRate: 1, enabled: true });
    assert.strictEqual(cap.isEnabled(), true);
    cap.record({ stage: 'ingest', type: 'imageMessage', key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    assert.strictEqual(cap.read().length, 1);

    cap.setEnabled(false);
    assert.strictEqual(cap.isEnabled(), false);
    cap.record({ stage: 'ingest', type: 'imageMessage', key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    assert.strictEqual(cap.read().length, 1, 'no new row while disabled');
  });
});

test('the kill switch persists across a restart (new instance, same dir)', () => {
  withDir((dir) => {
    const a = createMediaKeyCapture({ dir, sampleRate: 1, enabled: true });
    a.setEnabled(false);
    const b = createMediaKeyCapture({ dir, sampleRate: 1, enabled: true });
    assert.strictEqual(b.isEnabled(), false, 'runtime off survives restart');
  });
});

// ---- privacy / access -------------------------------------------------------

test('the on-disk sample file carries no message bodies or key bytes', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, sampleRate: 1 });
    const msg = {
      key: { remoteJid: '628999888777@s.whatsapp.net' },
      message: { imageMessage: { mediaKey: Buffer.from('TOPSECRETMEDIAKEYBYTES'), caption: 'rahasia banget' } },
    };
    cap.record(describeIngest(msg, { redactId: () => '…8777@s.whatsapp.net' }));
    const onDisk = readFileSync(cap.file, 'utf8');
    assert.ok(!onDisk.includes('TOPSECRETMEDIAKEYBYTES'));
    assert.ok(!onDisk.includes('rahasia banget'));
    assert.ok(!onDisk.includes('628999888777'));
  });
});

test('the sample file + dir are created with restrictive permissions', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, sampleRate: 1 });
    cap.record({ stage: 'ingest', type: 'imageMessage', key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    assert.ok(existsSync(cap.file));
    const mode = statSync(cap.file).mode & 0o777;
    assert.strictEqual(mode, 0o600, `expected 0600, got ${mode.toString(8)}`);
  });
});

// ---- stats: the actual answer ----------------------------------------------

test('stats() separates the empty-key bucket from the present-key bucket', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, sampleRate: 1 });
    // Realistic describeIngest rows (media flag set for actual media).
    cap.record({ stage: 'ingest', src: 'upsert', type: 'imageMessage', media: true, key: KEY_STATES.ZERO_LENGTH, hasMsg: true });
    cap.record({ stage: 'ingest', src: 'upsert', type: 'imageMessage', media: true, key: KEY_STATES.ABSENT, hasMsg: true });
    cap.record({ stage: 'ingest', src: 'history_sync', type: 'videoMessage', media: true, key: KEY_STATES.PRESENT, hasMsg: true });
    cap.record({ stage: 'ingest', src: 'upsert', type: '', media: false, key: KEY_STATES.ABSENT, hasMsg: false });
    const s = cap.stats();
    assert.strictEqual(s.total, 4);
    assert.strictEqual(s.emptyKeyAtIngest, 2); // zero_length + absent media keys
    assert.strictEqual(s.noPayload, 1);
    assert.strictEqual(s.byKeyState.present, 1);
    assert.strictEqual(s.byKeyState.zero_length, 1);
    assert.strictEqual(s.byKeyState.absent, 2);
  });
});

test('record() is a no-op when the capture is disabled', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, enabled: false, sampleRate: 1 });
    assert.strictEqual(cap.record({ stage: 'ingest', type: 'x', key: KEY_STATES.ZERO_LENGTH, hasMsg: true }), false);
    assert.strictEqual(cap.read().length, 0);
  });
});

test('junk input never throws', () => {
  withDir((dir) => {
    const cap = createMediaKeyCapture({ dir, sampleRate: 1 });
    assert.strictEqual(cap.record(null), false);
    assert.strictEqual(cap.record(undefined), false);
    assert.doesNotThrow(() => cap.stats());
    assert.doesNotThrow(() => cap.read());
    assert.doesNotThrow(() => cap.clear());
  });
});

console.log(`\nmedia_key_capture: ${passed} passed, ${failed} failed.`);
