/**
 * #163178: a bridge whose Signal sessions no longer decrypt must stop reading healthy.
 *
 * The message stubs come from Baileys' real decryptMessageNode + libsignal (a well-formed <enc type="msg">
 * for a sender with no session fails with "SessionNotFound", the failure the issue's bridges looped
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
const strayDirs = [];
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
// A whisper message ("msg") from SENDER that this identity has no session for. libsignal 7 parses the bytes before
// it looks up a session, so arbitrary bytes now fail as an invalid message; the ciphertext must be well formed.
// It is encrypted inside an unrelated session pair (a prekey message, a reply, then the "msg" itself).
let strayWhisper;
async function desynced(id) {
  strayWhisper ??= await (async () => {
    const OTHER = '15550003333:1@s.whatsapp.net';
    const party = async me => {
      const partyDir = mkdtempSync(path.join(tmpdir(), 'wa-decrypt-stray-'));
      strayDirs.push(partyDir);
      const { state: partyState } = await useMultiFileAuthState(partyDir);
      partyState.creds.me = { id: me };
      const partyKeys = addTransactionCapability(partyState.keys, logger, DEFAULT_CONNECTION_CONFIG.transactionOpts);
      return { state: partyState, keys: partyKeys,
        repo: DEFAULT_CONNECTION_CONFIG.makeSignalRepository({ creds: partyState.creds, keys: partyKeys }, logger) };
    };
    const [from, to] = [await party(SENDER), await party(OTHER)];
    const { preKeys: toPreKeys } = await getNextPreKeys({ creds: to.state.creds, keys: to.keys }, 1);
    const [[toPreKeyId, toPreKey]] = Object.entries(toPreKeys);
    await from.repo.injectE2ESession({ jid: OTHER, session: {
      registrationId: to.state.creds.registrationId,
      identityKey: generateSignalPubKey(to.state.creds.signedIdentityKey.public),
      signedPreKey: { keyId: to.state.creds.signedPreKey.keyId, publicKey: generateSignalPubKey(to.state.creds.signedPreKey.keyPair.public),
        signature: to.state.creds.signedPreKey.signature },
      preKey: { keyId: Number(toPreKeyId), publicKey: generateSignalPubKey(toPreKey.public) },
    } });
    const first = await from.repo.encryptMessage({ jid: OTHER, data: encodeWAMessage({ conversation: 'hi' }) });
    await to.repo.decryptMessage({ jid: SENDER, type: first.type, ciphertext: first.ciphertext });
    const reply = await to.repo.encryptMessage({ jid: SENDER, data: encodeWAMessage({ conversation: 'hi' }) });
    await from.repo.decryptMessage({ jid: OTHER, type: reply.type, ciphertext: reply.ciphertext });
    const whisper = await from.repo.encryptMessage({ jid: OTHER, data: encodeWAMessage({ conversation: 'hi' }) });
    assert.equal(whisper.type, 'msg');
    return whisper.ciphertext;
  })();
  return upserted(id, { tag: 'enc', attrs: { v: '2', type: 'msg' }, content: strayWhisper });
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
    assert.match(first.messageStubParameters[0], /SessionNotFound/);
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
  for (const d of [dir, senderDir, ...strayDirs]) rmSync(d, { recursive: true, force: true });
}
