/**
 * Owner-presence tracker for the WhatsApp bridge.
 *
 * Answers one question: "is the owner at his phone right now?"
 * The bridge uses the answer to decide whether the assistant should stay
 * silent (owner is around — he will answer himself) or step in with an
 * auto-reply (owner has been away longer than the threshold).
 *
 * Signals — both only fire for the owner's own account, which is the account
 * this bridge is linked to as a companion device:
 *   - messages.upsert with key.fromMe (and not an echo of our own /send)
 *     -> the owner typed something on his phone
 *   - message-receipt.update with a READ timestamp on the owner's own
 *     self-chat -> the owner looked at his phone
 *
 * State is persisted to disk so a bridge restart does not reset the clock.
 *
 * Kept in its own module (mirroring owner_message_gate.js) so the decision
 * logic is unit-testable without spinning up Baileys or Express.
 */

import { mkdirSync, readFileSync, writeFileSync } from 'fs';
import path from 'path';

export const DEFAULT_IDLE_MINUTES = 30;
export const DEFAULT_WAKE_TRIGGERS = ['!', '.'];

export function parseIdleMinutes(value) {
  const n = Number.parseInt(String(value ?? ''), 10);
  return Number.isFinite(n) && n > 0 ? n : DEFAULT_IDLE_MINUTES;
}

export function parseWakeTriggers(value) {
  if (typeof value !== 'string' || !value.trim()) return DEFAULT_WAKE_TRIGGERS;
  const parsed = value.split(',').map((s) => s.trim()).filter(Boolean);
  return parsed.length ? parsed : DEFAULT_WAKE_TRIGGERS;
}

/**
 * True ONLY when the message explicitly calls the assistant:
 * 1. A wake prefix ("!", ".", "/")
 * 2. The bot's explicit handle or name ("@jarvis" or "jarvis")
 *
 * Strict policy: NO arbitrary user tags. Critically, a tag on ANY OTHER
 * user (e.g. "@99179921686567 cuy", which tags the owner's own LID in a group)
 * MUST NOT count — in companion-device mode the bot's LID IS the owner's LID,
 * so matching "any @mention" made the assistant answer whenever someone tagged
 * Pahri.
 */
export function isWakeTrigger(body, triggers = DEFAULT_WAKE_TRIGGERS) {
  const text = String(body || '').trim();
  if (!text) return false;

  // Must contain at least one alphanumeric character — bare punctuation
  // like '.', '...', '!', '?' is chatter / nyimak / typo, never a bot command.
  if (!/[a-zA-Z0-9]/.test(text)) return false;

  // Ellipsis like '...kenapa ya' or '..' is casual chatter, not a prefix command.
  if (/^\.{2,}/.test(text)) return false;

  // 1. Wake prefixes: "!", ".", "/"
  // A prefix must be followed by alphanumeric content (e.g. '!halo', '.menu', '/start', '. rangkum').
  const hasPrefix = triggers.some((t) => {
    if (!text.startsWith(t)) return false;
    const rest = text.slice(t.length).trim();
    return /[a-zA-Z0-9]/.test(rest);
  }) || (text.startsWith('/') && /[a-zA-Z0-9]/.test(text.slice(1).trim()));

  if (hasPrefix) return true;

  // 2. The bot's display handle or name — with or without @
  if (/(?:^|[^\w@])@?jarvis\b(?![@.])/i.test(text)) return true;
  return false;
}

/**
 * Normalise a proto timestamp (number | Long | string | undefined) to ms.
 * Baileys hands back Long instances whose truthiness lies about zero.
 */
export function receiptStamp(value) {
  if (value === null || value === undefined) return 0;
  const n = typeof value === 'object' && typeof value.toNumber === 'function'
    ? value.toNumber()
    : Number(value);
  return Number.isFinite(n) && n > 0 ? n : 0;
}

export function createOwnerPresence({
  statePath,
  idleMinutes = DEFAULT_IDLE_MINUTES,
  now = () => Date.now(),
  log = () => {},
} = {}) {
  let lastActivity = 0;
  let loaded = false;

  function load() {
    if (loaded) return;
    loaded = true;
    if (statePath) {
      try {
        const raw = JSON.parse(readFileSync(statePath, 'utf8'));
        const ts = Number(raw?.lastActivity);
        if (Number.isFinite(ts) && ts > 0) {
          lastActivity = ts;
          return;
        }
      } catch {
        // First run, unreadable, or corrupt file — fall through to cold start.
      }
    }
    // Cold start with no usable state: assume the owner is present RIGHT NOW.
    //
    // This is the safe default. Treating "no data" as offline would make the
    // bridge open the gate on boot and fire "Pahri belum sempat bales" at
    // everyone while he is actually holding his phone — far worse than staying
    // quiet for one idle window. If he really is away, the auto-reply simply
    // starts one threshold later.
    lastActivity = now();
    persist();
  }

  function persist() {
    if (!statePath) return;
    try {
      mkdirSync(path.dirname(statePath), { recursive: true });
      writeFileSync(statePath, JSON.stringify({ lastActivity }), 'utf8');
    } catch (err) {
      log(`[bridge] could not persist owner presence: ${err.message}`);
    }
  }

  /** Record owner activity now (or at specified timestampMs). */
  function mark(reason, timestampMs) {
    const actTime = Number.isFinite(timestampMs) && timestampMs > 0 ? timestampMs : now();
    if (actTime >= lastActivity) {
      lastActivity = actTime;
      persist();
      log(`[bridge] owner activity (${reason}) at ${new Date(lastActivity).toISOString()}`);
    } else {
      log(`[bridge] owner activity (${reason}) ignored past timestamp ${new Date(actTime).toISOString()} (current: ${new Date(lastActivity).toISOString()})`);
    }
  }

  /** Current state: `online` is true while the owner has been active recently. */
  function snapshot() {
    load();
    const ts = now();
    const idleMs = lastActivity > 0 ? ts - lastActivity : Number.POSITIVE_INFINITY;
    const finite = Number.isFinite(idleMs);
    return {
      online: finite && idleMs < idleMinutes * 60_000,
      lastActivity: lastActivity || null,
      idleMinutes: finite ? Math.floor(idleMs / 60_000) : null,
      thresholdMinutes: idleMinutes,
    };
  }

  return { mark, snapshot, load };
}
