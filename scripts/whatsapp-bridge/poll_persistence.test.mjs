import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createCipheriv, createHash, createHmac, randomBytes } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import {
  decryptPollVote,
  generateWAMessage,
  getAggregateVotesInPollMessage,
  getKeyAuthor,
  proto,
} from '@whiskeysockets/baileys';

import {
  buildPollPayload,
  createBoundedMessageStore,
  pollCreationMessageFromPayload,
  pollUpdateForAggregation,
} from './bridge_helpers.js';
import { createOutboundIdTracker } from './outbound_ids.js';
import {
  buildPersistablePollRecord,
  createPollPersistence,
  isAuthorizedPollUpdate,
  resolvePollCreationMessage,
} from './poll_persistence.js';

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const IS_POSIX = process.platform !== 'win32';

function makeTempSessionDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-wa-poll-test-'));
}

function makeFakeSentPoll({
  chatId = '15550100001@s.whatsapp.net',
  id = 'POLL_TEST_001',
  question = 'Select a slot',
  options = ['Option A', 'Option B'],
  selectableCount = 1,
} = {}) {
  const payload = buildPollPayload({ question, options, selectableCount });
  const sent = {
    key: { remoteJid: chatId, fromMe: true, id },
    message: pollCreationMessageFromPayload(payload),
  };
  return { payload, sent };
}

function encryptRealPollVote({ pollMsgId, pollCreatorJid, voterJid, pollEncKey, optionNames }) {
  const sign = Buffer.concat([
    Buffer.from(pollMsgId),
    Buffer.from(pollCreatorJid),
    Buffer.from(voterJid),
    Buffer.from('Poll Vote'),
    new Uint8Array([1]),
  ]);
  const key0 = createHmac('sha256', new Uint8Array(32)).update(pollEncKey).digest();
  const encKey = createHmac('sha256', key0).update(sign).digest();
  const iv = randomBytes(12);
  const aad = Buffer.from(`${pollMsgId}\u0000${voterJid}`);
  const encoded = proto.Message.PollVoteMessage.encode({
    selectedOptions: optionNames.map((name) => createHash('sha256').update(Buffer.from(name)).digest()),
  }).finish();
  const cipher = createCipheriv('aes-256-gcm', encKey, iv);
  cipher.setAAD(aad);
  const ciphertext = Buffer.concat([cipher.update(encoded), cipher.final(), cipher.getAuthTag()]);
  return { encPayload: ciphertext, encIv: iv };
}

test('saved poll creation message survives across a fresh Node process', () => {
  const sessionDir = makeTempSessionDir();
  try {
    const { sent } = makeFakeSentPoll({ id: 'POLL_CROSS_PROC_1' });
    const secretB64 = Buffer.from(sent.message.messageContextInfo.messageSecret).toString('base64');
    const moduleUrl = new URL('./poll_persistence.js', import.meta.url).href;

    const childScript = `
      import { createPollPersistence } from ${JSON.stringify(moduleUrl)};
      const store = createPollPersistence({ sessionDir: ${JSON.stringify(sessionDir)} });
      store.save({
        key: { remoteJid: '15550100001@s.whatsapp.net', fromMe: true, id: 'POLL_CROSS_PROC_1' },
        message: {
          messageContextInfo: { messageSecret: Buffer.from(${JSON.stringify(secretB64)}, 'base64') },
          pollCreationMessageV3: {
            name: 'Select a slot',
            options: [{ optionName: 'Option A' }, { optionName: 'Option B' }],
            selectableOptionsCount: 1,
          },
        },
      });
    `;
    execFileSync(process.execPath, ['--input-type=module', '-e', childScript], {
      cwd: THIS_DIR,
      stdio: 'pipe',
    });

    const freshStore = createPollPersistence({ sessionDir });
    const loaded = freshStore.get({ remoteJid: '15550100001@s.whatsapp.net', id: 'POLL_CROSS_PROC_1' });
    assert.ok(loaded, 'fresh process should load persisted poll creation message');
    assert.equal(loaded.key.id, 'POLL_CROSS_PROC_1');
    assert.equal(loaded.key.remoteJid, '15550100001@s.whatsapp.net');
    assert.equal(loaded.key.fromMe, true);
    assert.ok(loaded.message.messageContextInfo.messageSecret instanceof Uint8Array);
    assert.equal(
      Buffer.from(loaded.message.messageContextInfo.messageSecret).toString('base64'),
      secretB64,
    );
    assert.equal(loaded.message.pollCreationMessageV3.name, 'Select a slot');
    assert.equal(freshStore.has({ remoteJid: '15550100001@s.whatsapp.net', id: 'POLL_CROSS_PROC_1' }), true);
  } finally {
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});

test('tampered ciphertext, corrupt JSON, and swapped record files fail closed', () => {
  const sessionDir = makeTempSessionDir();
  try {
    const store = createPollPersistence({ sessionDir });
    const { sent } = makeFakeSentPoll({ id: 'POLL_TAMPER_1' });
    store.save(sent);

    const pollDir = path.join(sessionDir, 'poll-material');
    const recordFiles = fs.readdirSync(pollDir).filter(
      (name) => name.endsWith('.json') && name !== 'sent-polls.json',
    );
    assert.equal(recordFiles.length, 1);
    const recordPath = path.join(pollDir, recordFiles[0]);

    // 1. Copy valid ciphertext into another (chat, id) slot — AAD mismatch must return null.
    const otherKey = { remoteJid: '15550100002@s.whatsapp.net', id: 'POLL_TAMPER_1' };
    const otherHash = createHash('sha256')
      .update(JSON.stringify([otherKey.remoteJid, otherKey.id]))
      .digest('hex');
    const swappedPath = path.join(pollDir, `${otherHash}.json`);
    fs.copyFileSync(recordPath, swappedPath);
    if (IS_POSIX) fs.chmodSync(swappedPath, 0o600);
    assert.equal(store.get(otherKey), null);
    assert.equal(store.has(otherKey), false);

    // 2. Flip a byte in ciphertext — GCM tag failure must fail closed.
    const parsed = JSON.parse(fs.readFileSync(recordPath, 'utf8'));
    const rawData = Buffer.from(parsed.data, 'base64');
    rawData[0] ^= 0xff;
    parsed.data = rawData.toString('base64');
    fs.writeFileSync(recordPath, JSON.stringify(parsed), { mode: 0o600 });
    assert.equal(store.get(sent.key), null);
    assert.equal(store.has(sent.key), false);

    // 3. Corrupt JSON completely — must fail closed, never throw out of get/has.
    fs.writeFileSync(recordPath, '{not-valid-json', { mode: 0o600 });
    assert.equal(store.get(sent.key), null);
    assert.equal(store.has(sent.key), false);
  } finally {
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});

test('wrong chat id or wrong message id returns null and is not authorized', () => {
  const sessionDir = makeTempSessionDir();
  try {
    const store = createPollPersistence({ sessionDir });
    const { sent } = makeFakeSentPoll({
      chatId: '15550100010@s.whatsapp.net',
      id: 'POLL_AAD_1',
    });
    store.save(sent);

    assert.equal(store.get({ remoteJid: '15550100099@s.whatsapp.net', id: 'POLL_AAD_1' }), null);
    assert.equal(store.has({ remoteJid: '15550100099@s.whatsapp.net', id: 'POLL_AAD_1' }), false);
    assert.equal(store.get({ remoteJid: '15550100010@s.whatsapp.net', id: 'POLL_AAD_OTHER' }), null);
    assert.equal(store.has({ remoteJid: '15550100010@s.whatsapp.net', id: 'POLL_AAD_OTHER' }), false);
    assert.equal(store.get({ remoteJid: '', id: 'POLL_AAD_1' }), null);
    assert.equal(store.get(null), null);
  } finally {
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});

test('save rejects invalid poll creation messages', () => {
  const sessionDir = makeTempSessionDir();
  try {
    const store = createPollPersistence({ sessionDir });
    const { sent } = makeFakeSentPoll({ id: 'POLL_INVALID_1' });

    assert.throws(
      () => store.save({ ...sent, key: { ...sent.key, fromMe: false } }),
      /invalid poll creation message/i,
    );
    assert.throws(
      () => store.save({
        ...sent,
        message: { ...sent.message, messageContextInfo: { messageSecret: randomBytes(16) } },
      }),
      /invalid poll creation message/i,
    );
    assert.throws(
      () => store.save({
        ...sent,
        message: { ...sent.message, messageContextInfo: { messageSecret: 'not-bytes' } },
      }),
      /invalid poll creation message/i,
    );
  } finally {
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});

test('failed atomic rename throws, cleans up temp file, and does not authorize the poll', () => {
  const sessionDir = makeTempSessionDir();
  try {
    const failingFs = {
      ...fs,
      renameSync() {
        const err = new Error('simulated rename failure');
        err.code = 'EIO';
        throw err;
      },
    };
    const store = createPollPersistence({ sessionDir, fsOps: failingFs });
    const { sent } = makeFakeSentPoll({ id: 'POLL_RENAME_FAIL' });

    assert.throws(() => store.save(sent), /simulated rename failure/);

    const pollDir = path.join(sessionDir, 'poll-material');
    const leftoverTmp = fs.readdirSync(pollDir).filter((name) => name.endsWith('.tmp'));
    assert.deepEqual(leftoverTmp, [], 'failed rename must clean up temp files');

    const verifier = createPollPersistence({ sessionDir });
    assert.equal(verifier.get(sent.key), null);
    assert.equal(verifier.has(sent.key), false);
  } finally {
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});

test('vote on a pre-restart poll passes foreign-poll gate and decrypts with Baileys', async () => {
  const sessionDir = makeTempSessionDir();
  try {
    const chatId = '15550100020@s.whatsapp.net';
    const botJid = '15550199999@s.whatsapp.net';
    const voterJid = chatId;

    // 1. Before restart: create real Baileys poll message and persist it.
    const payload = buildPollPayload({
      question: 'Confirm schedule?',
      options: ['Morning', 'Afternoon'],
      selectableCount: 1,
    });
    const sent = await generateWAMessage(chatId, payload, { userJid: botJid });
    const pollRecord = buildPersistablePollRecord(sent, payload, chatId);

    const storeBeforeRestart = createPollPersistence({ sessionDir });
    storeBeforeRestart.save(pollRecord);

    // 2. Simulate full bridge restart: fresh in-memory stores are empty, fresh persistence instance.
    const freshMessageStore = createBoundedMessageStore(512);
    const freshRecentlySentIds = createOutboundIdTracker(512);
    const storeAfterRestart = createPollPersistence({ sessionDir });

    // Confirm foreign poll is still rejected.
    assert.equal(
      isAuthorizedPollUpdate({
        pollId: 'FOREIGN_POLL_ID',
        chatId,
        recentlySentIds: freshRecentlySentIds,
        pollPersistence: storeAfterRestart,
      }),
      false,
    );

    // Confirm pre-restart poll passes authorization gate after restart.
    assert.equal(
      isAuthorizedPollUpdate({
        pollId: sent.key.id,
        chatId,
        recentlySentIds: freshRecentlySentIds,
        pollPersistence: storeAfterRestart,
      }),
      true,
    );

    // Confirm creation message resolves from persistence even though in-memory store is empty.
    const restoredCreation = resolvePollCreationMessage({
      pollId: sent.key.id,
      chatId,
      messageStore: freshMessageStore,
      pollPersistence: storeAfterRestart,
    });
    assert.ok(restoredCreation, 'persisted poll creation message should resolve after restart');

    // 3. Encrypt a real vote using Baileys' exact protocol and decrypt it via pollUpdateForAggregation + decryptPollVote.
    const encryptedVote = encryptRealPollVote({
      pollMsgId: sent.key.id,
      pollCreatorJid: botJid,
      voterJid,
      pollEncKey: payload.poll.messageSecret,
      optionNames: ['Afternoon'],
    });
    const voteKey = { id: 'VOTE_MSG_1', remoteJid: chatId, fromMe: false };
    const aggregatedInput = pollUpdateForAggregation({
      pollUpdateMessage: {
        pollCreationMessageKey: { remoteJid: chatId, fromMe: true, id: sent.key.id },
        vote: encryptedVote,
        senderTimestampMs: 1700000000000,
      },
      pollUpdateMessageKey: voteKey,
      pollCreation: restoredCreation,
      decryptPollVote,
      getKeyAuthor,
      meId: botJid,
      pollCreatorJids: [botJid],
      voterJids: [voterJid],
    });
    assert.ok(aggregatedInput?.vote?.selectedOptions?.length === 1);

    const aggregation = getAggregateVotesInPollMessage({
      message: restoredCreation.message,
      pollUpdates: [aggregatedInput],
    });
    const chosen = aggregation.filter((opt) => opt.voters.length > 0).map((opt) => opt.name);
    assert.deepEqual(chosen, ['Afternoon']);
  } finally {
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});

test('private permissions are enforced, symlinks are refused, and logs contain no secrets', () => {
  const sessionDir = makeTempSessionDir();
  const captured = [];
  const origLog = console.log;
  const origWarn = console.warn;
  const origError = console.error;
  console.log = (...args) => captured.push(args.map(String).join(' '));
  console.warn = (...args) => captured.push(args.map(String).join(' '));
  console.error = (...args) => captured.push(args.map(String).join(' '));

  try {
    const store = createPollPersistence({ sessionDir });
    const { sent } = makeFakeSentPoll({
      id: 'POLL_PRIV_1',
      question: 'TOP_SECRET_QUESTION_STRING',
    });
    store.save(sent);
    assert.ok(store.get(sent.key));

    const pollDir = path.join(sessionDir, 'poll-material');
    const keyPath = path.join(pollDir, 'storage.key');
    const indexPath = path.join(pollDir, 'sent-polls.json');
    const recordFiles = fs.readdirSync(pollDir).filter(
      (name) => name.endsWith('.json') && name !== 'sent-polls.json',
    );
    const recordPath = path.join(pollDir, recordFiles[0]);

    if (IS_POSIX) {
      assert.equal(fs.lstatSync(pollDir).mode & 0o777, 0o700);
      assert.equal(fs.lstatSync(keyPath).mode & 0o777, 0o600);
      assert.equal(fs.lstatSync(recordPath).mode & 0o777, 0o600);
      assert.equal(fs.lstatSync(indexPath).mode & 0o777, 0o600);

      // Loose permissions on record file must fail closed.
      fs.chmodSync(recordPath, 0o644);
      assert.equal(store.get(sent.key), null);
      assert.equal(store.has(sent.key), false);
      fs.chmodSync(recordPath, 0o600);
      assert.ok(store.get(sent.key));

      // Symlink record file must fail closed.
      const realCopy = path.join(sessionDir, 'outside.json');
      fs.renameSync(recordPath, realCopy);
      fs.symlinkSync(realCopy, recordPath);
      assert.equal(store.get(sent.key), null);
      assert.equal(store.has(sent.key), false);

      // Symlink poll-material directory must be refused on startup.
      const symlinkSessionDir = makeTempSessionDir();
      try {
        const targetDir = path.join(symlinkSessionDir, 'real-dir');
        fs.mkdirSync(targetDir, { mode: 0o700 });
        fs.symlinkSync(targetDir, path.join(symlinkSessionDir, 'poll-material'));
        assert.throws(() => createPollPersistence({ sessionDir: symlinkSessionDir }), /unsafe permissions/i);
      } finally {
        fs.rmSync(symlinkSessionDir, { recursive: true, force: true });
      }
    }

    const masterKey = fs.readFileSync(keyPath);
    const msgSecret = Buffer.from(sent.message.messageContextInfo.messageSecret);
    const allLogs = captured.join('\n');
    for (const forbidden of [
      masterKey.toString('hex'),
      masterKey.toString('base64'),
      msgSecret.toString('hex'),
      msgSecret.toString('base64'),
      'TOP_SECRET_QUESTION_STRING',
    ]) {
      assert.equal(allLogs.includes(forbidden), false, 'logs must never contain keys, secrets, or content');
    }
  } finally {
    console.log = origLog;
    console.warn = origWarn;
    console.error = origError;
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});

test('retention limits evict excess polls by count and expire old polls by age', () => {
  const sessionDir = makeTempSessionDir();
  try {
    let clock = 1_700_000_000_000;
    const store = createPollPersistence({
      sessionDir,
      maxCount: 2,
      maxAgeMs: 10_000,
      now: () => clock,
    });

    const p1 = makeFakeSentPoll({ id: 'POLL_RET_1' }).sent;
    const p2 = makeFakeSentPoll({ id: 'POLL_RET_2' }).sent;
    const p3 = makeFakeSentPoll({ id: 'POLL_RET_3' }).sent;

    store.save(p1);
    clock += 1_000;
    store.save(p2);
    clock += 1_000;
    store.save(p3);

    // Count cap (2) must evict p1 while keeping p2 and p3.
    assert.equal(store.get(p1.key), null);
    assert.equal(store.has(p1.key), false);
    assert.ok(store.get(p2.key));
    assert.ok(store.get(p3.key));

    // Advance past p2's maxAgeMs (saved at t+1000, expires at t+11000) while p3 is still valid.
    clock = 1_700_000_011_500;
    assert.equal(store.get(p2.key), null);
    assert.equal(store.has(p2.key), false);
    assert.ok(store.get(p3.key));

    // Prune removes expired files from disk.
    store.prune();
    const pollDir = path.join(sessionDir, 'poll-material');
    const remainingRecords = fs.readdirSync(pollDir).filter(
      (name) => name.endsWith('.json') && name !== 'sent-polls.json',
    );
    assert.equal(remainingRecords.length, 1);
  } finally {
    fs.rmSync(sessionDir, { recursive: true, force: true });
  }
});
