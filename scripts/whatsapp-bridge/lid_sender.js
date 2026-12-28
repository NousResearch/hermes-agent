/**
 * Whether the allowlist admits a sender WhatsApp names only by a hidden ID (LID).
 *
 * A first message can arrive with the sender's LID and no phone number: no alt id on the message key and
 * no lid-mapping file yet. Operators list phone numbers, so an allowed person was dropped. WhatsApp only
 * answers in the other direction (Baileys' `getLIDsForPNs`, phone -> LID), so this asks for the LIDs of
 * the listed numbers. Baileys stores each answer as lid-mapping files, which this and Python then read.
 *
 * A LID and a phone number are different namespaces: equal digits prove nothing. A sender whose LID
 * merely spells a listed number is refused once a mapping shows that number has another LID. Without one
 * the entry may be a LID the operator listed, and keeps matching as before.
 */

import { matchesAllowedSender, storedLidForPhone, storedPhoneForLid } from './allowlist.js';
import { createOutboundIdTracker } from './outbound_ids.js';

const LOOKUP_TIMEOUT_MS = 10_000;
// Any stranger can trigger a lookup: one answer covers everyone for a while, a failed one for less.
const REASK_AFTER_ANSWER_MS = 10 * 60_000;
const REASK_AFTER_ERROR_MS = 60_000;

export function createLidSenderCheck({ allowedUsers, sessionDir, getLidMapping, now = Date.now, timeoutMs = LOOKUP_TIMEOUT_MS, log = console.warn }) {
  const phoneJids = allowedUsers.has('*') ? [] : [...allowedUsers].filter((entry) => /^\d+$/.test(entry)).map((entry) => `${entry}@s.whatsapp.net`);
  const reported = createOutboundIdTracker(512);
  let askAgainAt = -Infinity;
  let lastError = '';
  let pending = null;

  async function ask() {
    let timer;
    lastError = '';
    try {
      const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('no answer in time')), timeoutMs);
      });
      await Promise.race([getLidMapping().getLIDsForPNs(phoneJids), timeout]);
    } catch (err) {
      lastError = err?.message || String(err);
    } finally {
      clearTimeout(timer);
      pending = null;
      askAgainAt = now() + (lastError ? REASK_AFTER_ERROR_MS : REASK_AFTER_ANSWER_MS);
    }
  }

  /** `{ allowed, phoneJid }`; `phoneJid` is set when this lookup found the phone behind a bare LID. */
  return async function checkSender(senderId, senderAltId) {
    const allowed = matchesAllowedSender(senderId, senderAltId, allowedUsers, sessionDir);
    if (!senderId.endsWith('@lid') || senderAltId || !phoneJids.length || storedPhoneForLid(senderId, sessionDir)) {
      return { allowed, phoneJid: '' };
    }
    if (now() >= askAgainAt) await (pending ??= ask());
    const phone = storedPhoneForLid(senderId, sessionDir);
    if (phone) return { allowed: allowedUsers.has(phone), phoneJid: `${phone}@s.whatsapp.net` };
    if (allowed && !storedLidForPhone(senderId, sessionDir)) return { allowed, phoneJid: '' };
    if (!reported.has(senderId)) {
      reported.remember(senderId);
      log(`[bridge] ${senderId} wrote with a hidden WhatsApp ID and no phone number, and `
        + (lastError ? `looking up the hidden IDs of the allowed numbers failed (${lastError})` : 'WhatsApp does not link that ID to any allowed number')
        + '; treated as not on WHATSAPP_ALLOWED_USERS.');
    }
    return { allowed: false, phoneJid: '' };
  };
}
