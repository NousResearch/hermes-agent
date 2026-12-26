/**
 * Bot Mode `useRoster` poll cadence.
 *
 * The Bots pane refetches `profiles.list` on a short interval while mounted.
 * Against a sleeping or RAM-starved cloud agent that is the same hammer as
 * fleet-roster: a 5s loop on a hung `/api/profiles`. Back off exponentially on
 * consecutive failed polls (capped at 60s so recovery is noticed promptly) and
 * pause polling while the window is in the background.
 */

export const BOT_ROSTER_POLL_MS = 5_000
export const BOT_ROSTER_POLL_CAP_MS = 60_000
// Bounded retries. `retry: true` keeps React Query in isLoading until the
// first success, so a stalled profiles.list (live state.db write lock, SSH
// flap) leaves the Bots sidebar on a spinner with no error card. The poll
// interval (5s while healthy, backoff on error) and the gateway-open effect
// already recover drops.
export const ROSTER_QUERY_RETRY = 2

// React Query resets `fetchFailureCount` to 0 at the start of every fetch, so
// with `retry: 2` it always ends at 3 and keeps backoff flat. Track each query
// instance's `errorUpdateCount` at its last success so consecutive failed polls
// grow the interval and a recovery resets the streak.
const errorCountAtLastSuccess = new WeakMap<object, number>()

export function botRosterPollBackoffMs(failStreak: number): number {
  if (failStreak <= 1) {
    return BOT_ROSTER_POLL_MS
  }

  return Math.min(BOT_ROSTER_POLL_CAP_MS, BOT_ROSTER_POLL_MS * 2 ** (failStreak - 1))
}

export function botRosterPollInterval(query: { state: { errorUpdateCount: number; status: string } }): number {
  if (query.state.status === 'error') {
    const baseline = errorCountAtLastSuccess.get(query) ?? 0
    const failedPolls = Math.max(1, query.state.errorUpdateCount - baseline)

    return botRosterPollBackoffMs(failedPolls)
  }

  if (query.state.status === 'success') {
    errorCountAtLastSuccess.set(query, query.state.errorUpdateCount)
  }

  return BOT_ROSTER_POLL_MS
}
