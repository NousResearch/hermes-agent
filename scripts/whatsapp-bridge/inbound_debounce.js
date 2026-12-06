/**
 * Fixed-delay inbound debounce for the WhatsApp bridge.
 *
 * Problem: when a friend fires off five short messages in a row ("mas", "cok",
 * "gw ketiduran", "gimana", "maaffff") the assistant answers each one as a
 * separate turn. It looks nothing like a human — a person waits for the other
 * side to finish, then replies once, with the whole thing in context. Worse,
 * the back-to-back turns collide and the second one triggers an internal
 * "Interrupting current task" notice that leaks to the contact.
 *
 * Fix: hold inbound messages per chat and release them TOGETHER after a fixed
 * delay measured from the FIRST message of the burst. The delay does NOT reset
 * on later messages — that is deliberate: someone who types for 20 minutes
 * still gets an answer at the 5-minute mark rather than never.
 *
 * Design notes:
 *   - Fixed delay from first message (not idle-reset). Chosen so a fast typist
 *     is never starved.
 *   - The clock/timer functions are injected so the logic is unit-testable
 *     without real timers.
 *   - Bursts are keyed per chat: two friends messaging at once never merge.
 *   - The caller decides what bypasses the debounce (owner self-chat, wake
 *     calls, groups) by passing `immediate: true`.
 */

/** Merge a burst of events into one, so the agent sees the whole thing at once. */
export function mergeInboundEvents(events) {
  const list = (Array.isArray(events) ? events : [events]).filter(Boolean);
  if (!list.length) return null;
  if (list.length === 1) return { ...list[0] };

  const [first, ...rest] = list;
  const merged = { ...first };

  const bodies = list.map((e) => String(e?.body ?? '').trim()).filter(Boolean);
  merged.body = bodies.join('\n');

  merged.mediaUrls = list.flatMap((e) => e.mediaUrls || []);
  merged.mediaTypes = list.flatMap((e) => e.mediaTypes || []);
  merged.hasMedia = list.some((e) => e.hasMedia);
  merged.mediaType = list.find((e) => e.mediaType)?.mediaType ?? first.mediaType ?? null;

  // Keep every source message id (useful for receipts/anchors); the reply
  // anchor stays on the first message so the answer threads to the start of
  // the burst rather than the tail.
  merged.messageIds = list.map((e) => e.messageId).filter(Boolean);
  merged.messageId = first.messageId;

  // Observable marker: how many messages this turn represents.
  merged.debouncedCount = list.length;

  void rest;
  return merged;
}

export function createInboundDebounce({
  delayMs,
  now = () => Date.now(),
  setTimer = setTimeout,
  clearTimer = clearTimeout,
  onFlush = () => {},
  log = () => {},
} = {}) {
  const buckets = new Map(); // key -> { items, firstAt, timer }
  let enabled = Number(delayMs) > 0;

  function release(key, items, firstAt) {
    const merged = mergeInboundEvents(items.map((i) => i.event ?? i));
    if (!merged) return;
    const waited = firstAt ? Math.round((now() - firstAt) / 1000) : 0;
    log(`[bridge] debounce: releasing ${items.length} message(s) for ${key} after ${waited}s`);
    onFlush(key, items, merged, { firstAt, waitedSeconds: waited });
  }

  /**
   * Hold one inbound message. Returns the number of messages now held, or 0
   * when the burst was released immediately.
   *
   * `immediate: true` flushes the bucket (including this message) right away —
   * used for wake calls, so "! tolong" is never stuck behind the delay.
   * `delayMs: number` allows overriding default delay (e.g. conversation fast lane).
   */
  function hold(key, item, { immediate = false, delayMs: itemDelayMs } = {}) {
    if (!enabled) {
      release(key, [item], now());
      return 0;
    }

    const bucket = buckets.get(key);
    if (immediate) {
      if (bucket) {
        buckets.delete(key);
        if (bucket.timer) clearTimer(bucket.timer);
        release(key, [...bucket.items, item], bucket.firstAt);
      } else {
        release(key, [item], now());
      }
      return 0;
    }

    if (bucket) {
      // Fixed delay: the original timer keeps running, so a long typist is
      // still answered at the first-message deadline.
      bucket.items.push(item);
      log(`[bridge] debounce: holding message ${bucket.items.length} for ${key}`);
      return bucket.items.length;
    }

    const effectiveDelay = Number.isFinite(itemDelayMs) && itemDelayMs > 0
      ? Number(itemDelayMs)
      : Number(delayMs);

    const fresh = { items: [item], firstAt: now(), timer: null };
    fresh.timer = setTimer(() => {
      const current = buckets.get(key);
      if (!current) return;
      buckets.delete(key);
      release(key, current.items, current.firstAt);
    }, effectiveDelay);
    buckets.set(key, fresh);
    log(`[bridge] debounce: started ${effectiveDelay}ms window for ${key}`);
    return 1;
  }

  /** Release one chat's burst now (e.g. a wake call arrived mid-burst). */
  function flush(key) {
    const bucket = buckets.get(key);
    if (!bucket) return false;
    buckets.delete(key);
    if (bucket.timer) clearTimer(bucket.timer);
    release(key, bucket.items, bucket.firstAt);
    return true;
  }

  /** Cancel and discard a held burst without releasing it (e.g. owner replied manually). */
  function cancel(key) {
    const bucket = buckets.get(key);
    if (!bucket) return false;
    buckets.delete(key);
    if (bucket.timer) clearTimer(bucket.timer);
    log(`[bridge] debounce: cancelled pending burst for ${key} (owner replied)`);
    return true;
  }

  /** Release every held burst (bridge shutdown / test teardown). */
  function flushAll() {
    for (const key of [...buckets.keys()]) flush(key);
  }

  function has(key) {
    return buckets.has(key);
  }

  function pendingKeys() {
    return [...buckets.keys()];
  }

  function heldCount() {
    let n = 0;
    for (const b of buckets.values()) n += b.items.length;
    return n;
  }

  return { hold, cancel, flush, flushAll, has, pendingKeys, heldCount, isEnabled: () => enabled };
}
