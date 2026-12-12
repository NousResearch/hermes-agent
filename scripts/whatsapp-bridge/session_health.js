/**
 * Signal-session health for /health and the adapter (#163178).
 *
 * After some reconnects the bridge's Signal sessions no longer match the senders' ratchets: every
 * inbound message fails with `BadMac` / `SessionNotFound`, Baileys logs the error, upserts a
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
 * Memory is O(threshold): any WhatsApp peer can push failing stubs at the bridge, allowlisted or
 * not, so only the last `threshold` failed ids are kept to dedupe retries and `failedMessages`
 * counts every failure not already in that window.
 */

import { proto } from '@whiskeysockets/baileys';

const CIPHERTEXT = proto.WebMessageInfo.StubType.CIPHERTEXT;
// libsignal 7 (Baileys 7.1.0 and later) words these `decryptWhisper failed: BadMac` and `... SessionNotFound`;
// libsignal 6 (Baileys 7.0.2 and earlier) said `Bad MAC` and `No session record`.
const SESSION_ERROR = /Bad ?MAC|SessionNotFound|No session record|No matching sessions|No open session/i;
export const DECRYPT_FAILURE_THRESHOLD = 5;

// Same wording as the adapter's not-paired preflight error.
export const REPAIR_HINT = 'Re-pair from the dashboard or run `hermes whatsapp`.';

/** `onChange('failing' | 'recovered')` fires on each state change. */
export function createDecryptHealth({ threshold = DECRYPT_FAILURE_THRESHOLD, now = Date.now, onChange = () => {} } = {}) {
  const recentFailedIds = new Set(); // insertion-ordered: the oldest id is evicted first
  let failedMessages = 0;
  let lastError = null;
  let lastFailureAt = null;
  let lastSuccessAt = null;
  let failing = false;

  const snapshot = () => ({
    state: failing ? 'failing' : 'ok',
    failedMessages,
    threshold,
    lastError,
    lastFailureAt,
    lastSuccessAt,
  });

  /** Feed one messages.upsert entry: counts pairwise-session decrypt failures. */
  function observe(msg) {
    if (msg?.messageStubType !== CIPHERTEXT) return;
    const error = String(msg.messageStubParameters?.[0] || '');
    if (!SESSION_ERROR.test(error)) return;
    lastError = error;
    lastFailureAt = now();
    const id = `${msg.key?.remoteJid || ''}/${msg.key?.id || ''}`;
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
