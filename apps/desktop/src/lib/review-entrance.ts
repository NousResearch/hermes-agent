/**
 * One-shot entrance bookkeeping for the self-improvement review row
 * (HADESK-590).
 *
 * A review reaches the transcript two ways: live, through the gateway's
 * `review.summary` event, and again every time that row remounts (thread
 * switch, scroll-back virtualization, a history reload, a text update). Only
 * the first is news. The live handler marks the message id here the moment it
 * appends the row; the row claims it on mount. Anything never marked — or
 * marked too long ago to still be "arriving" — renders settled.
 *
 * Per-message memory is renderer-only presentation state: it is a module
 * map, not a store, and it forgets an id once its entrance has played.
 */

/** The whole entrance: icon 0–200ms, title sweep from 35ms, details 550–950ms. */
export const REVIEW_ENTRANCE_DURATION_MS = 950

/**
 * How long after arrival a first mount still counts as "arriving". A review
 * that landed in a background chat and is only opened later is history by
 * then, not a new event.
 */
export const REVIEW_ENTRANCE_FRESH_MS = 1500

/** Bound on remembered arrivals, so reviews in never-opened chats can't pile up. */
const PRUNE_AFTER_MS = 60_000

interface Entrance {
  arrivedAt: number
  startedAt: null | number
}

const entrances = new Map<string, Entrance>()

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

/** Called by the live `review.summary` handler as it appends the row. */
export function markReviewArrival(messageId: string, now = nowMs()): void {
  for (const [id, entrance] of entrances) {
    if (now - entrance.arrivedAt > PRUNE_AFTER_MS) {
      entrances.delete(id)
    }
  }

  entrances.set(messageId, { arrivedAt: now, startedAt: null })
}

/**
 * Claim the row's entrance on mount. Returns how far into the entrance this
 * mount starts (0 for the first mount), or null to render settled.
 *
 * The timeline is single: a remount while it is still running — React's
 * StrictMode double mount, or a row virtualized out and back within the same
 * second — continues from where the clock is, never from zero. Once the
 * timeline has run out the id is forgotten and every later mount is settled.
 */
export function claimReviewEntrance(messageId: string, now = nowMs()): null | number {
  const entrance = entrances.get(messageId)

  if (!entrance) {
    return null
  }

  if (entrance.startedAt === null) {
    if (now - entrance.arrivedAt > REVIEW_ENTRANCE_FRESH_MS) {
      entrances.delete(messageId)

      return null
    }

    entrance.startedAt = now

    return 0
  }

  const elapsed = now - entrance.startedAt

  if (elapsed >= REVIEW_ENTRANCE_DURATION_MS) {
    entrances.delete(messageId)

    return null
  }

  return Math.max(0, elapsed)
}

/** The entrance finished or was cut short (reduced motion, paused renderer): never play it again. */
export function settleReviewEntrance(messageId: string): void {
  entrances.delete(messageId)
}

/** Test seam. */
export function resetReviewEntrancesForTests(): void {
  entrances.clear()
}
