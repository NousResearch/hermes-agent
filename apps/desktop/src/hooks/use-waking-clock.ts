import { useEffect, useState } from 'react'

/** setTimeout caps its delay at ~24.8 days; a later wake simply re-arms on that render. */
const MAX_TIMEOUT_MS = 2_147_483_000

/**
 * The current time as render state, for a view whose contents change on their own: re-read at
 * `nextChangeAt(now)` (a window reset, a reading's expiry, the next tick of a relative age) and
 * whenever `source` changes, so a new reading never renders against an old clock. The clock is
 * state, not a bare Date.now(): the compiler memoizes reads on their inputs.
 */
export function useWakingClock(nextChangeAt: (nowMs: number) => null | number, source: unknown): number {
  const [now, setNow] = useState(() => Date.now())
  const [seen, setSeen] = useState(source)

  if (seen !== source) {
    setSeen(source)
    setNow(Date.now())
  }

  const wake = nextChangeAt(now)

  useEffect(() => {
    if (wake === null) {
      return
    }

    const timer = setTimeout(() => setNow(Date.now()), Math.min(Math.max(0, wake - Date.now()) + 50, MAX_TIMEOUT_MS))

    return () => clearTimeout(timer)
  }, [wake])

  return now
}
