/**
 * Signal-session health for /health and the adapter (#163178).
 *
 * After some reconnects the bridge's Signal sessions no longer match the senders' ratchets: every
 * inbound message fails with `Bad MAC` / `No session record`, Baileys logs the error, upserts a
 * CIPHERTEXT stub and keeps the socket open, so the bridge looked connected while delivering nothing.
 * A transient failure right after a reconnect is normal (Baileys' retry receipt usually gets the
 * message re-sent and decrypted), so the state only turns `failing` once `threshold` distinct
 * messages failed with a pairwise-session error and none decrypted since; one success clears it.
 *
 * A success is a pairwise Signal decrypt the socket's repository completed (`wrapRepository`), never an
 * upsert with a body: Baileys also upserts messages it builds locally (call notices, plaintext
 * newsletter posts, group notifications), which prove nothing about the sessions.
 *
 * Errors other than pairwise-session ones are not counted: a missing group sender key, a duplicate
 * delivery ("Key used already") or an unencrypted placeholder says nothing about this session.
 *
 * A missing group sender key is reported apart, as `groupKeys` (#176492): one member's messages are lost
 * while everyone else's decrypt, and re-pairing is not the remedy, so it never touches `state`. Baileys'
 * retry receipt or placeholder resend often recovers the message, upserted again under the same id, so a
 * failure counts as `unrecovered` only after a grace period. Recovery is judged per message, not per
 * sender: Baileys strips the device from `participant`, and a member's phone can work while their
 * linked device does not.
 *
 * Memory is O(threshold): any WhatsApp peer can push failing stubs at the bridge, allowlisted or
 * not, so only the last `threshold` failed ids are kept to dedupe retries and `failedMessages`
 * counts every failure not already in that window. `groupKeys` likewise keeps the newest
 * GROUP_KEY_MAX_TRACKED failures of the last day.
 */

import { proto } from '@whiskeysockets/baileys';

const CIPHERTEXT = proto.WebMessageInfo.StubType.CIPHERTEXT;
const SESSION_ERROR = /Bad MAC|No session record|No matching sessions|No open session/i;
export const DECRYPT_FAILURE_THRESHOLD = 5;

// Baileys 7.0's JS group cipher, then the 7.3 Rust core's wording.
const GROUP_KEY_ERROR = /No SenderKeyRecord found|No session found to decrypt message|no sender key record/i;
export const GROUP_KEY_GRACE_MS = 10 * 60 * 1000;
export const GROUP_KEY_RETENTION_MS = 24 * 60 * 60 * 1000;
export const GROUP_KEY_MAX_TRACKED = 200;

// Same wording as the adapter's not-paired preflight error.
export const REPAIR_HINT = 'Re-pair from the dashboard or run `hermes whatsapp`.';

/** `onChange('failing' | 'recovered')` fires on each state change; `onGroupKeyMissing(sender)` once when a
 * group member first has an unrecovered message, and again only after all of theirs recovered or aged out. */
export function createDecryptHealth({ threshold = DECRYPT_FAILURE_THRESHOLD, now = Date.now, onChange = () => {},
  onGroupKeyMissing = () => {} } = {}) {
  const recentFailedIds = new Set(); // insertion-ordered: the oldest id is evicted first
  let failedMessages = 0;
  let lastError = null;
  let lastFailureAt = null;
  let lastSuccessAt = null;
  let failing = false;
  const groupFailures = new Map(); // chat/id -> { sender, at }, insertion-ordered: the oldest is evicted first
  let reportedSenders = new Set();

  function groupKeys() {
    const senders = new Set();
    let unrecovered = 0;
    let lastFailureAt = null;
    for (const [id, { sender, at }] of groupFailures) {
      const age = now() - at;
      if (age >= GROUP_KEY_RETENTION_MS) groupFailures.delete(id);
      else if (age >= GROUP_KEY_GRACE_MS) {
        unrecovered += 1;
        senders.add(sender);
        lastFailureAt = at;
      }
    }
    const newSenders = [...senders].filter(sender => !reportedSenders.has(sender));
    reportedSenders = senders;
    newSenders.forEach(sender => onGroupKeyMissing(sender));
    return { unrecovered, senders: senders.size, lastFailureAt };
  }

  // Polled by the adapter (/messages) and /health, which is what ages `groupKeys`: no timer needed.
  const snapshot = () => ({
    state: failing ? 'failing' : 'ok',
    failedMessages,
    threshold,
    lastError,
    lastFailureAt,
    lastSuccessAt,
    groupKeys: groupKeys(),
  });

  /** Feed one messages.upsert entry: counts decrypt failures, and clears a group failure whose message arrived. */
  function observe(msg) {
    const id = `${msg?.key?.remoteJid || ''}/${msg?.key?.id || ''}`;
    if (msg?.messageStubType !== CIPHERTEXT) {
      if (msg?.message) groupFailures.delete(id);
      return;
    }
    const error = String(msg.messageStubParameters?.[0] || '');
    if (msg.key?.remoteJid?.endsWith('@g.us') && GROUP_KEY_ERROR.test(error)) {
      if (groupFailures.has(id)) return; // a failed retry keeps the first failure's time
      groupFailures.set(id, { sender: msg.key.participant || '', at: now() });
      if (groupFailures.size > GROUP_KEY_MAX_TRACKED) groupFailures.delete(groupFailures.keys().next().value);
      return;
    }
    if (!SESSION_ERROR.test(error)) return;
    lastError = error;
    lastFailureAt = now();
    if (recentFailedIds.has(id)) return;
    recentFailedIds.add(id);
    if (recentFailedIds.size > threshold) recentFailedIds.delete(recentFailedIds.values().next().value);
    failedMessages += 1;
    if (failing || failedMessages < threshold) return;
    failing = true;
    onChange('failing');
  }

  function decrypted() {
    lastSuccessAt = now();
    recentFailedIds.clear();
    failedMessages = 0;
    if (!failing) return;
    failing = false;
    onChange('recovered');
  }

  /** Wrap the socket's Signal repository (`makeSignalRepository`): each completed pairwise decrypt, the
   * class the failures are counted in, is a success. A group sender-key decrypt is not: those keys keep
   * working after the pairwise sessions broke. */
  function wrapRepository(repository) {
    const decrypt = repository.decryptMessage.bind(repository);
    repository.decryptMessage = async args => {
      const plaintext = await decrypt(args);
      decrypted();
      return plaintext;
    };
    return repository;
  }

  return { observe, snapshot, wrapRepository };
}
