/**
 * Encrypted at-rest persistence for WhatsApp poll creation material and sent poll IDs.
 *
 * Poll votes in Baileys require the original poll creation message (including its 32-byte
 * `messageSecret` and option list) to decrypt and map option hashes back to option names,
 * and the bridge's foreign-poll gate only admits votes on polls Hermes sent. Persisting
 * this material under `<sessionDir>/poll-material` lets votes on pre-restart polls keep
 * working across bridge restarts and upgrades.
 *
 * Security invariants:
 * - AES-256-GCM with per-record random 96-bit IV and AAD bound to `[remoteJid, id]`.
 * - Atomic writes (temp file `wx` 0600 -> fsync -> rename -> fsync directory).
 * - Private directory (0700) and file (0600) permissions; symlinks and wrong owners refused.
 * - Fail closed on reads: corrupt, tampered, expired, or unreadable records return null
 *   and authorize nothing.
 * - Never logs keys, message secrets, or poll contents.
 */

import fs from 'node:fs';
import path from 'node:path';
import { createCipheriv, createDecipheriv, createHash, randomBytes } from 'node:crypto';
import { deserialize, serialize } from 'node:v8';

import { normalizeWhatsAppId, pollCreationMessageFromPayload } from './bridge_helpers.js';

const DEFAULT_MAX_COUNT = 512;
const DEFAULT_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000; // 30 days
const INDEX_FILENAME = 'sent-polls.json';
const INDEX_AAD = 'hermes-wa-sent-polls-index-v1';
const KEY_FILENAME = 'storage.key';
const POLL_MATERIAL_DIR = 'poll-material';
const IS_POSIX = process.platform !== 'win32';

function assertPrivate(targetPath, isDir, fsOps) {
  const stat = fsOps.lstatSync(targetPath);
  if (stat.isSymbolicLink()) {
    throw new Error('unsafe permissions: symlink refused');
  }
  if (isDir ? !stat.isDirectory() : !stat.isFile()) {
    throw new Error('unsafe permissions: unexpected file type');
  }
  if (IS_POSIX) {
    if (typeof process.getuid === 'function' && stat.uid !== process.getuid()) {
      throw new Error('unsafe permissions: unexpected owner');
    }
    if ((stat.mode & 0o077) !== 0) {
      throw new Error('unsafe permissions: group/other access enabled');
    }
  }
}

function fsyncDirectory(dirPath, fsOps) {
  if (!IS_POSIX) return;
  const fd = fsOps.openSync(dirPath, 'r');
  try {
    fsOps.fsyncSync(fd);
  } finally {
    fsOps.closeSync(fd);
  }
}

function writeAtomicJson(dirPath, targetPath, obj, fsOps) {
  const tmpPath = `${targetPath}.${randomBytes(8).toString('hex')}.tmp`;
  let fd;
  try {
    fd = fsOps.openSync(tmpPath, 'wx', 0o600);
    try {
      fsOps.writeFileSync(fd, JSON.stringify(obj));
      fsOps.fsyncSync(fd);
    } finally {
      fsOps.closeSync(fd);
      fd = undefined;
    }
    fsOps.renameSync(tmpPath, targetPath);
    fsyncDirectory(dirPath, fsOps);
  } catch (err) {
    try {
      if (fsOps.existsSync(tmpPath)) {
        fsOps.unlinkSync(tmpPath);
      }
    } catch {
      // Best-effort cleanup of temp file after a failed write/rename.
    }
    throw err;
  }
}

function encryptBuffer(masterKey, aadString, plaintextBuffer) {
  const iv = randomBytes(12);
  const cipher = createCipheriv('aes-256-gcm', masterKey, iv);
  cipher.setAAD(Buffer.from(aadString, 'utf8'));
  const data = Buffer.concat([cipher.update(plaintextBuffer), cipher.final()]);
  return {
    iv: iv.toString('base64'),
    tag: cipher.getAuthTag().toString('base64'),
    data: data.toString('base64'),
  };
}

function decryptBuffer(masterKey, aadString, envelope) {
  if (!envelope || typeof envelope.iv !== 'string' || typeof envelope.tag !== 'string' || typeof envelope.data !== 'string') {
    throw new Error('invalid encrypted envelope');
  }
  const iv = Buffer.from(envelope.iv, 'base64');
  const tag = Buffer.from(envelope.tag, 'base64');
  const data = Buffer.from(envelope.data, 'base64');
  if (iv.length !== 12 || tag.length !== 16) {
    throw new Error('invalid iv or auth tag length');
  }
  const decipher = createDecipheriv('aes-256-gcm', masterKey, iv);
  decipher.setAAD(Buffer.from(aadString, 'utf8'));
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(data), decipher.final()]);
}

function canonicalKey(key) {
  if (!key || typeof key !== 'object') return null;
  const remoteJid = normalizeWhatsAppId(key.remoteJid || '');
  const id = typeof key.id === 'string' ? key.id.trim() : '';
  if (!remoteJid || !id) return null;
  return { remoteJid, id };
}

function aadForKey(key) {
  const norm = canonicalKey(key);
  if (!norm) return null;
  return JSON.stringify([norm.remoteJid, norm.id]);
}

function recordFilenameForAad(aad) {
  return `${createHash('sha256').update(aad).digest('hex')}.json`;
}

function hasValidPollSecret(message) {
  const secret = message?.messageContextInfo?.messageSecret;
  return secret instanceof Uint8Array && secret.length === 32;
}

/**
 * Normalize a sent poll result into a persistable record, synthesizing the poll creation
 * message from the outbound payload if Baileys omitted `sent.message`.
 */
export function buildPersistablePollRecord(sent, payload, fallbackChatId = '') {
  if (!sent?.key?.id) {
    throw new Error('invalid poll creation message: missing key.id');
  }
  const remoteJid = normalizeWhatsAppId(sent.key.remoteJid || fallbackChatId || '');
  if (!remoteJid) {
    throw new Error('invalid poll creation message: missing remoteJid');
  }
  const message = sent.message && hasValidPollSecret(sent.message)
    ? sent.message
    : pollCreationMessageFromPayload(payload);
  return {
    ...sent,
    key: {
      ...sent.key,
      remoteJid,
      id: sent.key.id,
      fromMe: sent.key.fromMe === true,
    },
    message,
  };
}

export function createPollPersistence({
  sessionDir,
  maxCount = DEFAULT_MAX_COUNT,
  maxAgeMs = DEFAULT_MAX_AGE_MS,
  now = () => Date.now(),
  fsOps = fs,
} = {}) {
  if (!sessionDir || typeof sessionDir !== 'string') {
    throw new Error('sessionDir is required');
  }
  if (!Number.isInteger(maxCount) || maxCount < 1) {
    throw new RangeError('maxCount must be a positive integer');
  }
  if (!Number.isFinite(maxAgeMs) || maxAgeMs < 1) {
    throw new RangeError('maxAgeMs must be a positive number');
  }

  fsOps.mkdirSync(sessionDir, { recursive: true });
  const dir = path.join(sessionDir, POLL_MATERIAL_DIR);
  if (!fsOps.existsSync(dir)) {
    fsOps.mkdirSync(dir, { mode: 0o700 });
  }
  assertPrivate(dir, true, fsOps);

  const keyPath = path.join(dir, KEY_FILENAME);
  if (!fsOps.existsSync(keyPath)) {
    try {
      const fd = fsOps.openSync(keyPath, 'wx', 0o600);
      try {
        fsOps.writeFileSync(fd, randomBytes(32));
        fsOps.fsyncSync(fd);
      } finally {
        fsOps.closeSync(fd);
      }
      fsyncDirectory(dir, fsOps);
    } catch (err) {
      if (err?.code !== 'EEXIST') throw err;
    }
  }
  assertPrivate(keyPath, false, fsOps);
  const masterKey = fsOps.readFileSync(keyPath);
  if (masterKey.length !== 32) {
    throw new Error('invalid storage key');
  }

  const indexPath = path.join(dir, INDEX_FILENAME);

  function loadIndexEntries() {
    try {
      if (!fsOps.existsSync(indexPath)) return [];
      assertPrivate(dir, true, fsOps);
      assertPrivate(indexPath, false, fsOps);
      const envelope = JSON.parse(fsOps.readFileSync(indexPath, 'utf8'));
      const plain = decryptBuffer(masterKey, INDEX_AAD, envelope);
      const entries = JSON.parse(plain.toString('utf8'));
      if (!Array.isArray(entries)) return [];
      return entries.filter(
        (entry) => entry
          && typeof entry.file === 'string'
          && typeof entry.id === 'string'
          && typeof entry.remoteJid === 'string'
          && typeof entry.savedAt === 'number'
          && Number.isFinite(entry.savedAt),
      );
    } catch {
      // Fail closed: a corrupt or unreadable index never crashes startup or authorizes entries.
      return [];
    }
  }

  function writeIndexEntries(entries) {
    const envelope = encryptBuffer(masterKey, INDEX_AAD, Buffer.from(JSON.stringify(entries), 'utf8'));
    writeAtomicJson(dir, indexPath, envelope, fsOps);
  }

  function removeFileQuietly(filename) {
    if (!filename || filename === KEY_FILENAME || filename === INDEX_FILENAME || filename.includes('/') || filename.includes('\\')) {
      return;
    }
    try {
      const target = path.join(dir, filename);
      if (fsOps.existsSync(target)) {
        fsOps.unlinkSync(target);
      }
    } catch {
      // Best-effort cleanup for expired/evicted records.
    }
  }

  function prune() {
    const currentNow = now();
    const entries = loadIndexEntries();
    const kept = [];
    const removed = [];

    for (const entry of entries) {
      if (currentNow - entry.savedAt > maxAgeMs) {
        removed.push(entry.file);
      } else {
        kept.push(entry);
      }
    }
    while (kept.length > maxCount) {
      const evicted = kept.shift();
      removed.push(evicted.file);
    }

    if (removed.length > 0) {
      writeIndexEntries(kept);
      const keptFiles = new Set(kept.map((e) => e.file));
      for (const file of removed) {
        if (!keptFiles.has(file)) {
          removeFileQuietly(file);
        }
      }
    }
    return removed.length;
  }

  function save(sent) {
    assertPrivate(dir, true, fsOps);
    const normKey = canonicalKey(sent?.key);
    if (!normKey || sent.key.fromMe !== true || !hasValidPollSecret(sent.message)) {
      throw new Error('invalid poll creation message');
    }

    const normalizedSent = {
      ...sent,
      key: {
        ...sent.key,
        remoteJid: normKey.remoteJid,
        id: normKey.id,
        fromMe: true,
      },
    };
    const aad = aadForKey(normalizedSent.key);
    const filename = recordFilenameForAad(aad);
    const recordPath = path.join(dir, filename);
    const savedAt = now();

    const envelope = encryptBuffer(masterKey, aad, serialize({ savedAt, sent: normalizedSent }));
    writeAtomicJson(dir, recordPath, envelope, fsOps);

    try {
      const entries = loadIndexEntries().filter(
        (entry) => entry.file !== filename && (savedAt - entry.savedAt <= maxAgeMs),
      );
      entries.push({
        id: normKey.id,
        remoteJid: normKey.remoteJid,
        file: filename,
        savedAt,
      });
      const removed = [];
      while (entries.length > maxCount) {
        removed.push(entries.shift().file);
      }
      writeIndexEntries(entries);
      const keptFiles = new Set(entries.map((e) => e.file));
      for (const oldFile of removed) {
        if (!keptFiles.has(oldFile)) {
          removeFileQuietly(oldFile);
        }
      }
    } catch (err) {
      // Do not leave a newly written record active if updating the persisted index failed.
      removeFileQuietly(filename);
      throw err;
    }
  }

  function get(key) {
    try {
      const aad = aadForKey(key);
      if (!aad) return null;
      assertPrivate(dir, true, fsOps);
      const filePath = path.join(dir, recordFilenameForAad(aad));
      assertPrivate(filePath, false, fsOps);
      const envelope = JSON.parse(fsOps.readFileSync(filePath, 'utf8'));
      const plain = decryptBuffer(masterKey, aad, envelope);
      const record = deserialize(plain);
      if (!record || typeof record !== 'object' || !record.sent) return null;
      if (typeof record.savedAt !== 'number' || !Number.isFinite(record.savedAt)) return null;
      if (now() - record.savedAt > maxAgeMs) return null;
      const { sent } = record;
      if (aadForKey(sent?.key) !== aad || sent.key.fromMe !== true || !hasValidPollSecret(sent.message)) {
        return null;
      }
      return sent;
    } catch {
      return null;
    }
  }

  function has(key) {
    return get(key) !== null;
  }

  // Opportunistic startup cleanup of expired entries; never fail startup on stale index.
  try {
    prune();
  } catch {
    // Ignore startup prune errors; individual reads still enforce expiry and integrity.
  }

  return { save, get, has, prune };
}

function uniqueChatIds(chatId, candidateChatIds) {
  const out = [];
  const seen = new Set();
  for (const raw of [chatId, ...(candidateChatIds || [])]) {
    const normalized = normalizeWhatsAppId(raw || '');
    if (!normalized || seen.has(normalized)) continue;
    seen.add(normalized);
    out.push(normalized);
  }
  return out;
}

/**
 * Resolve a poll creation message from the in-memory cache first, then encrypted persistence.
 */
export function resolvePollCreationMessage({
  pollId,
  chatId = '',
  candidateChatIds = [],
  messageStore = null,
  pollPersistence = null,
} = {}) {
  if (!pollId) return null;
  const cached = messageStore?.get?.(pollId);
  if (cached) return cached;
  if (!pollPersistence?.get) return null;
  for (const jid of uniqueChatIds(chatId, candidateChatIds)) {
    const persisted = pollPersistence.get({ remoteJid: jid, id: pollId });
    if (persisted) return persisted;
  }
  return null;
}

/**
 * Foreign-poll gate: authorize a poll vote only when the poll was sent by this bridge
 * (either in the live in-memory tracker or verified from encrypted persistence).
 */
export function isAuthorizedPollUpdate({
  pollId,
  chatId = '',
  candidateChatIds = [],
  recentlySentIds = null,
  pollPersistence = null,
} = {}) {
  if (!pollId) return false;
  if (recentlySentIds?.has?.(pollId)) return true;
  if (!pollPersistence?.has) return false;
  for (const jid of uniqueChatIds(chatId, candidateChatIds)) {
    if (pollPersistence.has({ remoteJid: jid, id: pollId })) {
      return true;
    }
  }
  return false;
}
