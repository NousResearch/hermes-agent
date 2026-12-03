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
 */

import { proto } from '@whiskeysockets/baileys';

const CIPHERTEXT = proto.WebMessageInfo.StubType.CIPHERTEXT;
const PENDING = proto.WebMessageInfo.Status.PENDING;
const SESSION_ERROR = /Bad MAC|No session record|No matching sessions|No open session/i;
export const DECRYPT_FAILURE_THRESHOLD = 5;

// Same wording as the adapter's not-paired preflight error.
export const REPAIR_HINT = 'Re-pair from the dashboard or run `hermes whatsapp`.';

export function createDecryptHealth({ threshold = DECRYPT_FAILURE_THRESHOLD, now = Date.now } = {}) {
  const failedIds = new Set();
  let lastError = null;
  let lastFailureAt = null;
  let lastSuccessAt = null;
  let failing = false;

  const snapshot = () => ({
    state: failing ? 'failing' : 'ok',
    failedMessages: failedIds.size,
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
      failedIds.add(`${msg.key?.remoteJid || ''}/${msg.key?.id || ''}`);
      lastError = error;
      lastFailureAt = now();
      if (failing || failedIds.size < threshold) return null;
      failing = true;
      return 'failing';
    }
    // A message object that is not our own just-sent copy (PENDING) was decrypted from the wire.
    if (!msg?.message || msg.status === PENDING) return null;
    lastSuccessAt = now();
    failedIds.clear();
    if (!failing) return null;
    failing = false;
    return 'recovered';
  }

  return { observe, snapshot };
}
