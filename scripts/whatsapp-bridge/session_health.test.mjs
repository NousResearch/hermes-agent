/**
 * #163178: a bridge whose Signal sessions no longer decrypt must stop reading healthy.
 *
 * The message stubs come from Baileys' real decryptMessageNode + libsignal (an <enc type="msg">
 * for a sender with no session fails with "No session record", the error the issue's bridges looped
 * on), so the classifier is held to what Baileys actually produces, not to a hand-written stub.
 */

import { strict as assert } from 'node:assert';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import pino from 'pino';
import { addTransactionCapability, DEFAULT_CONNECTION_CONFIG, decryptMessageNode, proto, useMultiFileAuthState } from '@whiskeysockets/baileys';

import { createDecryptHealth } from './session_health.js';

const ME = '15550001111:1@s.whatsapp.net';
const SENDER = '15550002222@s.whatsapp.net';
const logger = pino({ level: 'silent' });

const dir = mkdtempSync(path.join(tmpdir(), 'wa-decrypt-health-'));
const { state } = await useMultiFileAuthState(dir);
state.creds.me = { id: ME };
// The libsignal repository a socket builds (makeSocket wraps the key store the same way).
const keys = addTransactionCapability(state.keys, logger, DEFAULT_CONNECTION_CONFIG.transactionOpts);
const repository = DEFAULT_CONNECTION_CONFIG.makeSignalRepository({ creds: state.creds, keys }, logger);

// What messages.upsert carries for this stanza after Baileys decrypts it.
async function upserted(id, content) {
  const stanza = { tag: 'message', attrs: { id, from: SENDER, type: 'text', t: '1764700000' }, content: [content] };
  const { fullMessage, decrypt } = decryptMessageNode(stanza, ME, undefined, repository, logger);
  await decrypt();
  return fullMessage;
}
const desynced = id => upserted(id, { tag: 'enc', attrs: { v: '2', type: 'msg' }, content: Buffer.from('not a whisper message') });
const decrypted = id => upserted(id, { tag: 'plaintext', attrs: {}, content: proto.Message.encode({ conversation: 'hi' }).finish() });

try {
  // Failing only after `threshold` distinct messages fail with a session error; one real decrypt recovers.
  {
    const health = createDecryptHealth({ threshold: 3 });
    const first = await desynced('A1');
    assert.match(first.messageStubParameters[0], /No session record/);
    assert.equal(health.observe(first), null);
    assert.equal(health.observe(await desynced('A1')), null, 'a retry of the same message is not a second failure');
    assert.equal(health.observe(await desynced('A2')), null);
    assert.equal(health.snapshot().state, 'ok');
    assert.equal(health.observe(await desynced('A3')), 'failing');
    assert.equal(health.snapshot().state, 'failing');
    assert.equal(health.snapshot().failedMessages, 3);
    // Our own just-sent copy (Baileys upserts it PENDING) proves nothing about decryption.
    assert.equal(health.observe({ key: { id: 'OWN', fromMe: true }, message: { conversation: 'x' }, status: proto.WebMessageInfo.Status.PENDING }), null);
    assert.equal(health.snapshot().state, 'failing');
    assert.equal(health.observe(await decrypted('A4')), 'recovered');
    assert.equal(health.snapshot().state, 'ok');
    assert.equal(health.snapshot().failedMessages, 0);
  }

  // Failures that say nothing about this session never trip it: an unencrypted placeholder, a missing group sender key.
  {
    const health = createDecryptHealth({ threshold: 1 });
    const placeholder = await upserted('B1', { tag: 'unavailable', attrs: { type: 'hosted_unavailable_fanout' } });
    assert.equal(placeholder.messageStubType, proto.WebMessageInfo.StubType.CIPHERTEXT);
    assert.equal(health.observe(placeholder), null);
    const group = { tag: 'message', attrs: { id: 'B2', from: '120363000000000000@g.us', participant: SENDER, type: 'text', t: '1764700000' },
      content: [{ tag: 'enc', attrs: { v: '2', type: 'skmsg' }, content: Buffer.from('no sender key') }] };
    const { fullMessage, decrypt } = decryptMessageNode(group, ME, undefined, repository, logger);
    await decrypt();
    assert.equal(fullMessage.messageStubType, proto.WebMessageInfo.StubType.CIPHERTEXT);
    assert.equal(health.observe(fullMessage), null, fullMessage.messageStubParameters[0]);
    assert.equal(health.snapshot().state, 'ok');
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
