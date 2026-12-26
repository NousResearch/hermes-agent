/** How many times a barge-in monitor that failed before it heard speech is armed again. */
const MAX_RETRIES = 1

/** Wait before arming it again, so audio teardown or a device route change can settle first. */
const RETRY_DELAY_MS = 250

export interface BargeMonitorRetry {
  /** The monitor failed before it heard speech: arm it again shortly, or give up (once). */
  failed: (rearm: () => void, giveUp: () => void) => void
  /** A retry is scheduled, or they are used up: do not arm another monitor. */
  holdsMonitor: () => boolean
  /** The monitor heard speech or its turn is over: forget the failures and any scheduled retry. */
  reset: () => void
}

/** Keeps one failed barge-in monitor from silently ending voice interruptions for the turn. */
export function createBargeMonitorRetry(): BargeMonitorRetry {
  let failures = 0
  let timer: null | ReturnType<typeof setTimeout> = null

  const clearTimer = () => {
    if (timer !== null) {
      clearTimeout(timer)
      timer = null
    }
  }

  return {
    failed: (rearm, giveUp) => {
      failures += 1
      clearTimer()

      if (failures > MAX_RETRIES) {
        giveUp()

        return
      }

      timer = setTimeout(() => {
        timer = null
        rearm()
      }, RETRY_DELAY_MS)
    },
    holdsMonitor: () => timer !== null || failures > MAX_RETRIES,
    reset: () => {
      failures = 0
      clearTimer()
    }
  }
}
