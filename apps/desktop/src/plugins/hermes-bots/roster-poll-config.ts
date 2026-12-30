/** Active Bots-pane backstop when the window is viewed; `sessions.changed` carries
 *  live preview/canonical-session updates inside a few seconds, and local mutations
 *  invalidate `ROSTER_KEY` immediately. */
export const ROSTER_POLL_VISIBLE_MS = 30_000
/** Headless background publisher backstop when no Bots pane is mounted. */
export const ROSTER_POLL_BACKSTOP_MS = 120_000
/** Window-focus catch-up cooldown (matches other idle-backstop timers) and TanStack freshness window. */
export const ROSTER_FOCUS_MIN_GAP_MS = 5_000
export const ROSTER_STALE_MS = 15_000
/** Limit the pane's wait after a failed poll without speeding up the slower headless publisher. */
const ROSTER_VISIBLE_BACKOFF_MAX_MS = 60_000
export const ROSTER_ERROR_BACKOFF_MAX_MS = 300_000
/** Coalesce bursty `sessions.changed` notifications (e.g. many running subagents). The gap is also the
 *  longest a bot's status can lag: "running" uses up one refresh and "finished" waits for the next. */
export const ROSTER_SESSION_CHANGE_DEBOUNCE_MS = 2_000
export const ROSTER_SESSION_CHANGE_GAP_MS = 10_000

export interface RosterQueryOptions {
  /** Base polling interval in ms, or `false` for passive/hidden observers that
   *  read the shared cache without driving their own timer. */
  pollMs?: false | number
}

export function rosterWindowIsViewed(): boolean {
  return typeof document === 'undefined' || (document.visibilityState === 'visible' && document.hasFocus())
}

// TanStack Query retains errorUpdateCount for a query's lifetime across successes.
const errorsAtLastSuccess = new WeakMap<object, number>()

export function rosterRefetchInterval(basePollMs: false | number) {
  if (basePollMs === false) {
    return false as const
  }

  const cap = basePollMs <= ROSTER_VISIBLE_BACKOFF_MAX_MS ? ROSTER_VISIBLE_BACKOFF_MAX_MS : ROSTER_ERROR_BACKOFF_MAX_MS

  return (query: { state: { errorUpdateCount: number; status: string } }) => {
    const { errorUpdateCount, status } = query.state

    if (status === 'success') {
      errorsAtLastSuccess.set(query, errorUpdateCount)

      return basePollMs
    }

    if (status === 'error') {
      const failures = errorUpdateCount - (errorsAtLastSuccess.get(query) ?? 0)

      return Math.min(cap, basePollMs * 2 ** Math.max(0, failures - 1))
    }

    return basePollMs
  }
}
