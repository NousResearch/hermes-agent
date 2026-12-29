import { type RefObject, useEffect, useRef } from 'react'

/**
 * A call the wake phrase started ends itself when nobody speaks. The phrase can fire with nobody
 * there (a false detection), and a call with no end of its own then kept the microphone, and a
 * paid live call, open for hours (#159337). A call started by hand has no such limit.
 */

/** How long a wake-started call may go with nobody speaking. The time Hermes works or talks does
 *  not count: the count starts over when it is the user's turn again. */
export const WAKE_CALL_QUIET_MS = 30_000

/** The shortest listening take a nearly used-up limit leaves. */
const MIN_QUIET_TAKE_MS = 1_000

/** How often a live call looks whether its quiet limit is reached. */
const QUIET_CHECK_MS = 1_000

/** The quiet count of a call that listens in takes (speech-to-text voice chat). */
export interface QuietCount {
  /** How long nobody may speak before the call ends; null: the call has no limit. */
  limitMs: null | number
  /** The limit was reached: the call is over. */
  onEnd?: () => void
  /** When the listening began in which nobody has spoken yet. Null: someone spoke, or the count
   *  stopped (Hermes works or talks, the call is muted, a new call); the next listen starts it. */
  since: null | number
}

/** Nobody has spoken for the call's limit: judged when a take ends with nothing said. */
export function quietOver({ limitMs, since }: QuietCount, now: number): boolean {
  return limitMs !== null && since !== null && now - since >= limitMs
}

/** How long a take opening at `now` waits for speech: `idleMs`, cut short so that it ends when
 *  the call's limit does. */
export function quietTakeMs({ limitMs, since }: QuietCount, idleMs: number, now: number): number {
  return limitMs === null ? idleMs : Math.max(MIN_QUIET_TAKE_MS, Math.min(idleMs, limitMs - (now - (since ?? now))))
}

/**
 * The quiet count of a live call: `onLimit` runs once when nobody has spoken for `limitMs`.
 * `limitMs` is null while the count does not run (no limit, or not the user's turn: Hermes works,
 * the voice talks, the call is muted or not up yet); each time it runs again it starts over.
 * `floor` knows how long nobody has spoken.
 */
export function useQuietHangUp(
  limitMs: null | number,
  floor: RefObject<{ quietFor: (now: number) => number }>,
  onLimit: () => void
): void {
  const onLimitRef = useRef(onLimit)
  onLimitRef.current = onLimit

  useEffect(() => {
    if (limitMs === null) {
      return
    }

    const since = Date.now()

    const timer = window.setInterval(() => {
      const now = Date.now()
      const lastSpokenAt = now - floor.current.quietFor(now)

      if (now - Math.max(since, lastSpokenAt) >= limitMs) {
        window.clearInterval(timer)
        onLimitRef.current()
      }
    }, QUIET_CHECK_MS)

    return () => window.clearInterval(timer)
  }, [floor, limitMs])
}
