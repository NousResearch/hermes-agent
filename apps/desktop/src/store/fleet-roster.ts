import { atom } from 'nanostores'

import type { DesktopAgentRoster } from '@/global'

// The union agent roster — every profile on every registered gateway — as
// Electron enumerates it over REST/SSH (`hermes:agents:roster`). Bot Mode and
// the Capabilities scope selector already read it; the Sessions profile rail
// is its third consumer. Fetched on demand only (mount / focus / registry
// change), never on a timer: the multi-connection docs rule out periodic
// fleet polling from the sidebar.
export const $fleetRoster = atom<DesktopAgentRoster | null>(null)

export const FLEET_ROSTER_STALE_MS = 60_000
// Focus/mount may retry a partial result sooner, but never on every event.
// The first retry stays at 5s so a flaky source recovers quickly; repeated
// misses back off so a sleeping/overloaded cloud agent is not re-dialed every
// 5s from window-focus churn (#fleet-roster-backoff).
export const FLEET_ROSTER_RETRY_MS = 5_000
export const FLEET_ROSTER_RETRY_CAP_MS = 300_000

let fetchedAt = 0
let inflight: null | Promise<void> = null
let forcedRefresh: null | Promise<void> = null
let incompleteStreak = 0

export function fleetRosterRetryDelayMs(streak: number): number {
  if (streak <= 1) {
    return FLEET_ROSTER_RETRY_MS
  }

  return Math.min(FLEET_ROSTER_RETRY_CAP_MS, FLEET_ROSTER_RETRY_MS * 2 ** (streak - 1))
}

function rosterDisabled(): boolean {
  try {
    const value = window.localStorage?.getItem('hermes.desktop.fleet-roster')

    return Boolean(value && ['0', 'false', 'off', 'no'].includes(value.trim().toLowerCase()))
  } catch {
    return false
  }
}

function rosterIsIncomplete(roster: DesktopAgentRoster | null): boolean {
  return Boolean(roster?.sources.some(source => !source.reachable && source.error !== 'connect-on-demand'))
}

export async function refreshFleetRoster(options: { force?: boolean } = {}): Promise<void> {
  const bridge = window.hermesDesktop?.getAgentRoster

  if (!bridge) {
    return
  }

  if (rosterDisabled() && !options.force) {
    return
  }

  const current = $fleetRoster.get()
  const incomplete = rosterIsIncomplete(current)
  const staleMs = incomplete ? fleetRosterRetryDelayMs(Math.max(1, incompleteStreak)) : FLEET_ROSTER_STALE_MS

  if (!options.force && current && Date.now() - fetchedAt < staleMs) {
    return
  }

  if (inflight) {
    if (options.force) {
      forcedRefresh ??= inflight.then(() => {
        forcedRefresh = null

        return refreshFleetRoster({ force: true })
      })

      return forcedRefresh
    }

    return inflight
  }

  inflight = bridge()
    .then(roster => {
      $fleetRoster.set(roster)
      fetchedAt = Date.now()
      incompleteStreak = rosterIsIncomplete(roster) ? incompleteStreak + 1 : 0
    })
    .catch((error: unknown) => {
      // A failed enumeration keeps the last roster: the rail should not lose
      // a machine's squares because one refresh hit a sleeping box.
      console.warn('[fleet-roster] enumeration failed; keeping the previous roster', error)
      incompleteStreak += 1
    })
    .finally(() => {
      inflight = null
    })

  return inflight
}

/** @internal */
export function _resetFleetRosterForTests(): void {
  $fleetRoster.set(null)
  fetchedAt = 0
  inflight = null
  forcedRefresh = null
  incompleteStreak = 0
}
