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

import { createDecryptHealth, GROUP_KEY_GRACE_MS, GROUP_KEY_MAX_TRACKED, GROUP_KEY_RETENTION_MS } from './session_health.js';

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
const desynced = id => upserted(id, { tag: 'enc', attrs: { v: '2', type: 'msg' }, content: Buffer.from('not a whisper message') });

// A group message whose sender's key never reached this device.
const GROUP = '120363000000000000@g.us';
async function missingSenderKey(id, participant = SENDER) {
  const stanza = { tag: 'message', attrs: { id, from: GROUP, participant, type: 'text', t: '1764700000' },
    content: [{ tag: 'enc', attrs: { v: '2', type: 'skmsg' }, content: Buffer.from('no sender key') }] };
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
    assert.match(first.messageStubParameters[0], /No session record/);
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
    const fullMessage = await missingSenderKey('B2');
    assert.equal(fullMessage.messageStubType, proto.WebMessageInfo.StubType.CIPHERTEXT);
    health.observe(fullMessage);
    assert.equal(health.snapshot().state, 'ok', fullMessage.messageStubParameters[0]);
  }

  // #176492: a group message lost to a missing sender key is reported apart from the re-pair state, once per sender.
  {
    let clock = 1_000_000;
    const missing = [];
    const health = createDecryptHealth({ threshold: 1, now: () => clock, onGroupKeyMissing: sender => missing.push(sender) });
    const start = clock;
    const other = '15550003333@s.whatsapp.net';
    health.observe(await missingSenderKey('G1'));
    health.observe(await missingSenderKey('G2'));
    health.observe(await missingSenderKey('G3', other));
    assert.equal(health.snapshot().groupKeys.unrecovered, 0, 'a resend may still recover them');
    // The resend of G3 arrived under the same id; another message from SENDER (their phone, say) recovers nothing.
    health.observe({ key: { remoteJid: GROUP, id: 'G3', participant: other }, message: { conversation: 'hi' } });
    health.observe({ key: { remoteJid: GROUP, id: 'G4', participant: SENDER }, message: { conversation: 'hi' } });

    clock = start + GROUP_KEY_GRACE_MS - 1;
    health.observe(await missingSenderKey('G1')); // a failed retry does not restart the grace period
    clock += 1;
    const lost = health.snapshot();
    assert.deepEqual(lost.groupKeys, { unrecovered: 2, senders: 1, lastFailureAt: start });
    assert.equal(lost.state, 'ok');
    assert.equal(lost.failedMessages, 0);
    health.snapshot();
    assert.deepEqual(missing, [SENDER], 'one report per sender, not per poll');

    // A late resend still clears its message; the other one ages out.
    health.observe({ key: { remoteJid: GROUP, id: 'G1', participant: SENDER }, message: { conversation: 'hi' } });
    assert.equal(health.snapshot().groupKeys.unrecovered, 1);
    clock = start + GROUP_KEY_RETENTION_MS;
    assert.deepEqual(health.snapshot().groupKeys, { unrecovered: 0, senders: 0, lastFailureAt: null });

    const stub = await missingSenderKey('H');
    for (let i = 0; i <= GROUP_KEY_MAX_TRACKED; i += 1) health.observe({ ...stub, key: { ...stub.key, id: `H${i}` } });
    clock += GROUP_KEY_GRACE_MS;
    assert.equal(health.snapshot().groupKeys.unrecovered, GROUP_KEY_MAX_TRACKED);

    // The Rust core in Baileys 7.3 words the same failure differently.
    const rust = createDecryptHealth({ now: () => clock });
    rust.observe({ ...stub, messageStubParameters: ['no sender key record'] });
    clock += GROUP_KEY_GRACE_MS;
    assert.equal(rust.snapshot().groupKeys.unrecovered, 1);
  }
} finally {
  for (const d of [dir, senderDir]) rmSync(d, { recursive: true, force: true });
}
