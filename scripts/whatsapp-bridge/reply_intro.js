/**
 * Remembers, per chat, whether the assistant has already told this contact that
 * Pahri is away ("this is an automatic message, Pahri hasn't had a chance to
 * reply yet").
 *
 * The inbound context line asks the model to open with that note. Because the
 * line is re-sent on EVERY turn, the model dutifully repeats it forever, so a
 * friend who is actively chatting keeps being told "Pahri is probably asleep" —
 * which reads as a broken recording rather than a helpful assistant. The note
 * belongs at the TOP of a conversation, once.
 *
 * Two-phase, so a failed send cannot silently swallow the intro:
 *   - `markPending(chatId)`     at release time, when we ASK for the intro
 *   - `confirmDelivered(chatId)` on a successful send, which promotes it
 *
 * A TTL forgets the state after `ttlMs`, so a conversation resumed much later is
 * treated as fresh and gets the note again.
 *
 * Kept dependency-free and unit-testable (mirrors conversation_mode.js).
 */

import { normalizeChatKey } from './conversation_mode.js';

export function createReplyIntro({
  ttlMs = 6 * 60 * 60 * 1000,
  now = () => Date.now(),
  log = () => {},
} = {}) {
  /** chatId -> epoch ms when the intro was first delivered */
  const introducedAt = new Map();
  /** chats we asked for an intro but have not yet seen delivered */
  const pending = new Set();

  function forgetExpired() {
    if (!(ttlMs > 0)) return;
    const t = now();
    for (const [key, at] of [...introducedAt]) {
      if (t - at >= ttlMs) introducedAt.delete(key);
    }
  }

  /** We are about to send a reply that carries the intro for this chat. */
  function markPending(chatId) {
    const key = normalizeChatKey(chatId);
    if (key) pending.add(key);
  }

  /** A send succeeded; promote a pending intro. Returns true when promoted. */
  function confirmDelivered(chatId) {
    const key = normalizeChatKey(chatId);
    if (!key) return false;
    if (!pending.delete(key)) return false;
    introducedAt.set(key, now());
    log(`[bridge] reply intro recorded for ${key}`);
    return true;
  }

  /** Has this chat already been told Pahri is away (within the TTL)? */
  function hasIntroduced(chatId) {
    const key = normalizeChatKey(chatId);
    if (!key) return false;
    forgetExpired();
    return introducedAt.has(key);
  }

  /** Forget one chat (undefined = all). */
  function reset(chatId) {
    if (chatId === undefined) {
      introducedAt.clear();
      pending.clear();
      return;
    }
    const key = normalizeChatKey(chatId);
    introducedAt.delete(key);
    pending.delete(key);
  }

  return {
    markPending,
    confirmDelivered,
    hasIntroduced,
    reset,
    introducedCount: () => introducedAt.size,
    pendingCount: () => pending.size,
  };
}
