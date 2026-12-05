/**
 * Conversation mode: an EXPLICITLY-activated fast-reply window.
 *
 * The default inbound debounce is deliberately slow (~5 minutes) so a cold
 * message gets ONE considered reply instead of five bot-looking ones. That is
 * right for someone starting a conversation — and wrong once the assistant is
 * mid-exchange with them, where a two-word answer should not take five minutes.
 *
 * Activation is DELIBERATE: the contact must open a message with the trigger
 * prefix (default "!"). Nothing activates it implicitly — not a quote of our
 * reply, not our own outbound send. An implicit rule was tried first and kept
 * switching the fast lane on for chats nobody had asked to hurry; an explicit
 * trigger keeps it under the owner's control. "!" is already a wake trigger in
 * the bridge, so it reads naturally: "answer me now, and keep answering fast".
 *
 * While the window is open it SLIDES: each new message extends it, so a live
 * exchange stays fast and ends `windowMs` after the LAST message rather than
 * snapping back to five minutes mid-conversation.
 *
 * The window is only ever consulted while the owner is away, and every window is
 * closed the moment he returns — he answers himself then.
 *
 * Kept dependency-free and unit-testable (mirrors inbound_debounce.js).
 */

/**
 * Canonical chat key: drop the device suffix so `<user>:<device>@lid` and
 * `<user>@lid` are the same chat. Baileys reports the bot's own ids
 * device-qualified while inbound ids are not, so without this an outbound window
 * could be filed under a key the inbound lookup never queries.
 */
export function normalizeChatKey(value) {
  return String(value ?? '').replace(/:\d+(?=@)/, '').replace(/:\d+$/, '').trim();
}

/** Does this message explicitly switch the chat to the fast lane? */
export function isActivation(body, trigger = '!') {
  const text = String(body ?? '').trim();
  if (!text) return false;
  if (!trigger) return false;
  return text.startsWith(trigger);
}

/**
 * Create the tracker.
 *
 * @param {object}   opts
 * @param {number}   opts.windowMs   how long the fast window stays open (0 = off)
 * @param {string}   opts.trigger    activation prefix
 * @param {Function} opts.now        injectable clock (tests)
 */
export function createConversationMode({
  windowMs = 120 * 1000,
  trigger = '!',
  now = () => Date.now(),
  log = () => {},
} = {}) {
  /** chatId -> epoch ms until which the fast window is open */
  const openUntil = new Map();

  /**
   * Record an inbound message. Returns the delay the caller should use:
   * `shortDelayMs` while the fast lane is active, else `null` (meaning "use the
   * normal long debounce").
   */
  function observe(chatId, event, shortDelayMs) {
    // windowMs 0 (or negative) switches the feature OFF entirely: never open,
    // never shorten — the caller always falls back to the normal debounce.
    if (!(windowMs > 0)) return null;
    const key = normalizeChatKey(chatId);
    if (!key) return null;

    if (isActivation(event?.body, trigger)) {
      openUntil.set(key, now() + windowMs);
      log(`[bridge] conversation mode ACTIVATED for ${key} (${Math.round(windowMs / 1000)}s)`);
      return shortDelayMs;
    }

    const until = openUntil.get(key);
    if (until === undefined) return null;
    if (now() >= until) {
      openUntil.delete(key);
      return null;
    }
    // Sliding window: an ongoing exchange keeps the fast lane open.
    openUntil.set(key, now() + windowMs);
    return shortDelayMs;
  }

  /** Is the fast window currently open for this chat? */
  function isOpen(chatId) {
    const key = normalizeChatKey(chatId);
    const until = openUntil.get(key);
    if (until === undefined) return false;
    if (now() >= until) {
      openUntil.delete(key);
      return false;
    }
    return true;
  }

  /** Close the window immediately (owner came back). */
  function close(chatId) {
    if (chatId === undefined) openUntil.clear();
    else openUntil.delete(normalizeChatKey(chatId));
  }

  /** Milliseconds left in the window, 0 when closed. */
  function remainingMs(chatId) {
    const until = openUntil.get(normalizeChatKey(chatId));
    if (until === undefined) return 0;
    return Math.max(0, until - now());
  }

  return { observe, isOpen, close, remainingMs, openChats: () => openUntil.size };
}
