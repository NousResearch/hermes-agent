/**
 * #163178: a bridge whose Signal sessions no longer decrypt must stop reading healthy.
 *
 * The message stubs come from Baileys' real decryptMessageNode + libsignal (an <enc type="msg">
 * for a sender with no session fails with "No session record", the error the issue's bridges looped
 * on), so the classifier is held to what Baileys actually produces, not to a hand-written stub.
 * A success is a real pairwise decrypt (a second libsignal party encrypts to this identity), and the
 * group-call notice a real, never-connected socket synthesizes must not count as one.
 */

import { strict as assert } from 'node:assert';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import pino from 'pino';
import makeWASocket, { addTransactionCapability, DEFAULT_CONNECTION_CONFIG, decryptMessageNode, encodeWAMessage, generateSignalPubKey,
  getNextPreKeys, proto, useMultiFileAuthState } from '@whiskeysockets/baileys';

import { createDecryptHealth } from './session_health.js';

const ME = '15550001111:1@s.whatsapp.net';
const SENDER = '15550002222@s.whatsapp.net';
const logger = pino({ level: 'silent' });

const dir = mkdtempSync(path.join(tmpdir(), 'wa-decrypt-health-'));
const { state } = await useMultiFileAuthState(dir);
state.creds.me = { id: ME };
// makeSocket wraps the key store the same way.
const keys = addTransactionCapability(state.keys, logger, DEFAULT_CONNECTION_CONFIG.transactionOpts);
const changes = [];
const health = createDecryptHealth({ threshold: 3, onChange: change => changes.push(change) });
// The libsignal repository a socket builds, wrapped as bridge.js wraps it.
const repository = health.wrapRepository(DEFAULT_CONNECTION_CONFIG.makeSignalRepository({ creds: state.creds, keys }, logger));

// What messages.upsert carries for this stanza after Baileys decrypts it.
async function upserted(id, content) {
  const stanza = { tag: 'message', attrs: { id, from: SENDER, type: 'text', t: '1764700000' }, content: [content] };
  const { fullMessage, decrypt } = decryptMessageNode(stanza, ME, undefined, repository, logger);
  await decrypt();
  return fullMessage;
}

// A second libsignal party with a real session to this identity, built from its prekey bundle.
const senderDir = mkdtempSync(path.join(tmpdir(), 'wa-decrypt-sender-'));
const sender = (await useMultiFileAuthState(senderDir)).state;
const senderRepo = DEFAULT_CONNECTION_CONFIG.makeSignalRepository(
  { creds: sender.creds, keys: addTransactionCapability(sender.keys, logger, DEFAULT_CONNECTION_CONFIG.transactionOpts) }, logger);
const { preKeys } = await getNextPreKeys({ creds: state.creds, keys }, 1);
const [[preKeyId, preKey]] = Object.entries(preKeys);
await senderRepo.injectE2ESession({ jid: ME, session: {
  registrationId: state.creds.registrationId,
  identityKey: generateSignalPubKey(state.creds.signedIdentityKey.public),
  signedPreKey: { keyId: state.creds.signedPreKey.keyId, publicKey: generateSignalPubKey(state.creds.signedPreKey.keyPair.public),
    signature: state.creds.signedPreKey.signature },
  preKey: { keyId: Number(preKeyId), publicKey: generateSignalPubKey(preKey.public) },
} });
// A whisper (not pre-key) message SENDER -> identity the receiver has no session with. The 7.x
// core fails it with SessionNotFound (rc13's libsignal said "No session record").
const otherDir = mkdtempSync(path.join(tmpdir(), 'wa-decrypt-other-'));
const other = (await useMultiFileAuthState(otherDir)).state;
const OTHER = '15550003333:1@s.whatsapp.net';
other.creds.me = { id: OTHER };
const otherKeys = addTransactionCapability(other.keys, logger, DEFAULT_CONNECTION_CONFIG.transactionOpts);
const otherRepo = DEFAULT_CONNECTION_CONFIG.makeSignalRepository({ creds: other.creds, keys: otherKeys }, logger);
const { preKeys: otherPreKeys } = await getNextPreKeys({ creds: other.creds, keys: otherKeys }, 1);
const [[otherPreKeyId, otherPreKey]] = Object.entries(otherPreKeys);
await senderRepo.injectE2ESession({ jid: OTHER, session: {
  registrationId: other.creds.registrationId,
  identityKey: generateSignalPubKey(other.creds.signedIdentityKey.public),
  signedPreKey: { keyId: other.creds.signedPreKey.keyId, publicKey: generateSignalPubKey(other.creds.signedPreKey.keyPair.public),
    signature: other.creds.signedPreKey.signature },
  preKey: { keyId: Number(otherPreKeyId), publicKey: generateSignalPubKey(otherPreKey.public) },
} });
async function decryptAt(jid, repo, from, type, content) {
  const stanza = { tag: 'message', attrs: { id: 'H', from, type: 'text', t: '1764700000' }, content: [{ tag: 'enc', attrs: { v: '2', type }, content }] };
  const { fullMessage, decrypt } = decryptMessageNode(stanza, jid, undefined, repo, logger);
  await decrypt();
  return fullMessage;
}
// Handshake with OTHER so the next message SENDER sends is a whisper (msg), not a pre-key message.
const toOther = await senderRepo.encryptMessage({ jid: OTHER, data: encodeWAMessage({ conversation: 'handshake' }) });
await decryptAt(OTHER, otherRepo, SENDER, toOther.type, toOther.ciphertext);
const otherReply = await otherRepo.encryptMessage({ jid: SENDER, data: encodeWAMessage({ conversation: 'ack' }) });
await decryptAt(SENDER, senderRepo, OTHER, otherReply.type, otherReply.ciphertext);
const whisper = await senderRepo.encryptMessage({ jid: OTHER, data: encodeWAMessage({ conversation: 'hi' }) });
const desynced = id => upserted(id, { tag: 'enc', attrs: { v: '2', type: whisper.type }, content: whisper.ciphertext });

async function decrypted(id) {
  const { type, ciphertext } = await senderRepo.encryptMessage({ jid: ME, data: encodeWAMessage({ conversation: 'hi' }) });
  return upserted(id, { tag: 'enc', attrs: { v: '2', type }, content: ciphertext });
}

// What a real socket upserts for a group-call offer: Baileys builds it locally, with a message body.
async function groupCallNotice() {
  const sockDir = mkdtempSync(path.join(tmpdir(), 'wa-decrypt-sock-'));
  const auth = (await useMultiFileAuthState(sockDir)).state;
  auth.creds.me = { id: ME };
  const sock = makeWASocket({ auth, logger, waWebSocketUrl: 'ws://127.0.0.1:9/' });
  sock.ws.on('error', () => {});
  const upsert = new Promise(resolve => sock.ev.on('messages.upsert', ({ messages }) => resolve(messages[0])));
  sock.ws.emit('CB:call', { tag: 'call', attrs: { from: '120363000000000000@g.us', id: 'C1', t: '1764700000' },
    content: [{ tag: 'offer', attrs: { 'call-id': 'CALL1', 'call-creator': SENDER, 'group-jid': '120363000000000000@g.us', type: 'group' } }] });
  const notice = await upsert;
  sock.end(undefined);
  rmSync(sockDir, { recursive: true, force: true });
  return notice;
}

try {
  // Failing only after `threshold` distinct messages fail with a session error; only a real decrypt recovers.
  {
    const first = await desynced('A1');
    assert.match(first.messageStubParameters[0], /SessionNotFound|No session record/);
    health.observe(first);
    health.observe(await desynced('A1')); // a retry of the same message is not a second failure
    health.observe(await desynced('A2'));
    assert.equal(health.snapshot().state, 'ok');
    health.observe(await desynced('A3'));
    assert.deepEqual(changes, ['failing']);
    assert.equal(health.snapshot().failedMessages, 3);
    // Neither our own just-sent copy nor a notice Baileys synthesized proves anything about decryption.
    health.observe({ key: { id: 'OWN', fromMe: true }, message: { conversation: 'x' }, status: proto.WebMessageInfo.Status.PENDING });
    const notice = await groupCallNotice();
    assert.ok(notice.message?.call && notice.messageStubType == null, 'Baileys upserts the call notice with a body and no stub');
    health.observe(notice);
    assert.equal(health.snapshot().state, 'failing');
    const good = await decrypted('A4');
    assert.equal(good.message?.conversation, 'hi');
    health.observe(good);
    assert.deepEqual(changes, ['failing', 'recovered']);
    assert.equal(health.snapshot().failedMessages, 0);
  }

  // Failures that say nothing about this session never trip it: an unencrypted placeholder, a missing group sender key.
  {
    const health = createDecryptHealth({ threshold: 1 });
    const placeholder = await upserted('B1', { tag: 'unavailable', attrs: { type: 'hosted_unavailable_fanout' } });
    assert.equal(placeholder.messageStubType, proto.WebMessageInfo.StubType.CIPHERTEXT);
    health.observe(placeholder);
    const group = { tag: 'message', attrs: { id: 'B2', from: '120363000000000000@g.us', participant: SENDER, type: 'text', t: '1764700000' },
      content: [{ tag: 'enc', attrs: { v: '2', type: 'skmsg' }, content: Buffer.from('no sender key') }] };
    const { fullMessage, decrypt } = decryptMessageNode(group, ME, undefined, repository, logger);
    await decrypt();
    assert.equal(fullMessage.messageStubType, proto.WebMessageInfo.StubType.CIPHERTEXT);
    health.observe(fullMessage);
    assert.equal(health.snapshot().state, 'ok', fullMessage.messageStubParameters[0]);
  }
} finally {
  for (const d of [dir, senderDir, otherDir]) rmSync(d, { recursive: true, force: true });
}
