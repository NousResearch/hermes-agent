// A clock step smaller than this is NTP noise, or the rounding of `Date.now()`.
const CLOCK_STEP_MS = 1_000

/**
 * A `Date.now()` that never runs backwards, for measuring how long something has taken.
 *
 * `Date.now()` follows the computer's clock: when that is set back an hour, an elapsed time stays
 * negative for an hour. `performance.now()` cannot step back, but on some systems it stands still
 * while the computer sleeps, which would hide the sleep. This reads the wall clock and adds back
 * whatever it lost against the monotonic one, so sleep still counts and a step back does not.
 */
export function createSteadyClock(): () => number {
  let wall = Date.now()
  let monotonic = performance.now()
  let addedBack = 0

  return () => {
    const nextWall = Date.now()
    const nextMonotonic = performance.now()
    const lost = nextMonotonic - monotonic - (nextWall - wall)

    if (lost >= CLOCK_STEP_MS) {
      addedBack += lost
    }

    wall = nextWall
    monotonic = nextMonotonic

    return nextWall + addedBack
  }
}
