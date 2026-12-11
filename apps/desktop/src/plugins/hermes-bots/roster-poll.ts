/**
 * Bot Mode `useRoster` poll cadence.
 *
 * The Bots pane refetches `profiles.list` on a short interval while mounted.
 * Against a sleeping or RAM-starved cloud agent that is the same hammer as
 * fleet-roster: a 5s loop on a hung `/api/profiles`. Back off on error, pause
 * in the background, and let operators turn the interval off without unmounting
 * the pane (mount/focus still fetch).
 *
 *   localStorage hermes.desktop.bot-roster-poll=off
 *   localStorage hermes.desktop.fleet-roster=off   (same quiet switch as #162519)
 */

export const BOT_ROSTER_POLL_MS = 5_000
export const BOT_ROSTER_POLL_CAP_MS = 300_000

const OFF = new Set(['0', 'false', 'off', 'no'])

function storageFlagOff(key: string): boolean {
  try {
    const value = window.localStorage?.getItem(key)

    return Boolean(value && OFF.has(value.trim().toLowerCase()))
  } catch {
    return false
  }
}

/** True when the 5s interval should not run (initial fetch still happens). */
export function botRosterPollDisabled(): boolean {
  return storageFlagOff('hermes.desktop.bot-roster-poll') || storageFlagOff('hermes.desktop.fleet-roster')
}

export function botRosterPollBackoffMs(failStreak: number): number {
  if (failStreak <= 1) {
    return BOT_ROSTER_POLL_MS
  }

  return Math.min(BOT_ROSTER_POLL_CAP_MS, BOT_ROSTER_POLL_MS * 2 ** (failStreak - 1))
}

export function botRosterPollInterval(query: {
  state: { status: string; fetchFailureCount: number }
}): number | false {
  if (botRosterPollDisabled()) {
    return false
  }

  if (query.state.status === 'error') {
    return botRosterPollBackoffMs(Math.max(1, query.state.fetchFailureCount))
  }

  return BOT_ROSTER_POLL_MS
}
