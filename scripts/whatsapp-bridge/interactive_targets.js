/**
 * Interactive Choices Target & Anti-Double Tracker.
 *
 * WHY THIS EXISTS:
 * When Jarvis presents interactive buttons / choices in a group chat,
 * 1) Only the user who was given the choices (the participant being replied to)
 *    should be allowed to select an option. Other group members shouldn't hijack it.
 * 2) Once a choice on an interactive prompt has been picked, subsequent taps
 *    (double clicks, clicking other buttons on the same prompt) must be ignored
 *    so the bot doesn't reply multiple times ("biar ga dobel-dobel").
 *
 * Zero external dependencies — pure functions and unit testable.
 */

function cleanId(raw) {
  return String(raw || '')
    .trim()
    .replace(/:.*@/, '@')
    .replace(/@.*/, '')
    .replace(/^\+/, '');
}

export function createInteractiveTargetTracker({
  limit = 512,
  ttlMs = 24 * 60 * 60 * 1000, // 24 hours
  now = () => Date.now(),
} = {}) {
  const store = new Map();

  function record(messageId, { chatId, targetParticipant, promptText, buttons } = {}) {
    const id = String(messageId || '').trim();
    if (!id) return;
    store.set(id, {
      chatId: String(chatId || ''),
      targetParticipant: targetParticipant ? String(targetParticipant).trim() : null,
      promptText: promptText ? String(promptText).trim() : '',
      buttons: Array.isArray(buttons) ? buttons : [],
      isGroup: String(chatId || '').endsWith('@g.us'),
      consumed: false,
      createdAt: now(),
    });
    while (store.size > limit) {
      const oldest = store.keys().next().value;
      store.delete(oldest);
    }
  }

  function get(messageId) {
    const id = String(messageId || '').trim();
    if (!id) return null;
    const entry = store.get(id);
    if (!entry) return null;
    if (ttlMs > 0 && now() - entry.createdAt > ttlMs) {
      store.delete(id);
      return null;
    }
    return entry;
  }

  function has(messageId) {
    return Boolean(get(messageId));
  }

  function isAllowed(messageId, candidateIds = [], isOwner = false) {
    const entry = get(messageId);
    if (!entry) {
      return { allowed: true, entry: null, reason: 'unknown_interactive_id' };
    }

    // 1) Anti-double check: if a choice was already selected for this prompt, reject
    if (entry.consumed) {
      return { allowed: false, entry, reason: 'already_consumed' };
    }

    // 2) Owner override: Pahri can always participate / answer any prompt in the group
    if (isOwner) {
      return { allowed: true, entry, reason: 'owner_override' };
    }

    // 3) Group participant check: only the targeted participant can pick
    if (entry.isGroup && entry.targetParticipant) {
      const targetClean = cleanId(entry.targetParticipant);
      const matches = Array.isArray(candidateIds) && candidateIds.some((cand) => {
        if (!cand) return false;
        return cleanId(cand) === targetClean;
      });
      if (!matches) {
        return { allowed: false, entry, reason: 'unauthorized_user' };
      }
    }

    return { allowed: true, entry, reason: 'authorized' };
  }

  function consume(messageId) {
    const entry = get(messageId);
    if (entry) {
      entry.consumed = true;
      return true;
    }
    return false;
  }

  function clear() {
    store.clear();
  }

  return {
    record,
    get,
    has,
    isAllowed,
    consume,
    clear,
    size: () => store.size,
  };
}
