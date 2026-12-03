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
 * Errors other than pairwise-session ones are not counted: a missing group sender key, a duplicate
 * delivery ("Key used already") or an unencrypted placeholder says nothing about this session.
 *
 * Memory is O(threshold): any WhatsApp peer can push failing stubs at the bridge, allowlisted or
 * not, so only the last `threshold` failed ids are kept to dedupe retries and `failedMessages`
 * counts every failure not already in that window.
 */

import { proto } from '@whiskeysockets/baileys';

const CIPHERTEXT = proto.WebMessageInfo.StubType.CIPHERTEXT;
const PENDING = proto.WebMessageInfo.Status.PENDING;
const SESSION_ERROR = /Bad MAC|No session record|No matching sessions|No open session/i;
export const DECRYPT_FAILURE_THRESHOLD = 5;

// Same wording as the adapter's not-paired preflight error.
export const REPAIR_HINT = 'Re-pair from the dashboard or run `hermes whatsapp`.';

export function createDecryptHealth({ threshold = DECRYPT_FAILURE_THRESHOLD, now = Date.now } = {}) {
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

  /** Feed one messages.upsert entry; returns 'failing' or 'recovered' on a state change, else null. */
  function observe(msg) {
    if (msg?.messageStubType === CIPHERTEXT) {
      const error = String(msg.messageStubParameters?.[0] || '');
      if (!SESSION_ERROR.test(error)) return null;
      lastError = error;
      lastFailureAt = now();
      const id = `${msg.key?.remoteJid || ''}/${msg.key?.id || ''}`;
      if (recentFailedIds.has(id)) return null;
      recentFailedIds.add(id);
      if (recentFailedIds.size > threshold) recentFailedIds.delete(recentFailedIds.values().next().value);
      failedMessages += 1;
      if (failing || failedMessages < threshold) return null;
      failing = true;
      return 'failing';
    }
    // A message object that is not our own just-sent copy (PENDING) was decrypted from the wire.
    if (!msg?.message || msg.status === PENDING) return null;
    lastSuccessAt = now();
    recentFailedIds.clear();
    failedMessages = 0;
    if (!failing) return null;
    failing = false;
    return 'recovered';
  }

  return { observe, snapshot };
}
