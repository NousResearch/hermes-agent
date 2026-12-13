import { computed } from 'nanostores'

import { stableRecord } from '@/lib/stable-array'
import type { SessionInfo } from '@/types/hermes'

import { $cronSessions, $messagingSessions, $sessions, lineageAliases } from './session'
import { $sessionsWaitingOnCard, sessionNeedsInput } from './session-card-wait'
import { type SessionOwnerRoute, sessionOwnerRouteFromScope } from './session-request-router'
import { $sessionStates, $sessionTiles, knownOwnerForSession } from './session-states'

export function settlementOwnerKey(row: Pick<SessionInfo, 'connection_id' | 'profile' | 'id'>): string {
  return JSON.stringify([row.connection_id, row.profile || 'default', row.id])
}

// Bit 1 keeps an error visible; bit 2 is confirmed attention that durably
// wakes a receipt. Optimistic busy and a refused send never supply bit 2.
let attention: Readonly<Record<string, number>> = {}
export const $settlementRuntimeAttention = computed(
  [$sessionStates, $sessionTiles, $sessionsWaitingOnCard, $sessions, $messagingSessions, $cronSessions],
  (states, tiles, _cards, sessions, messaging, cron) => {
    const next: Record<string, number> = {}
    const rows = [...sessions, ...messaging, ...cron]
    const claim = (id: string, owner: SessionOwnerRoute | undefined, flags: number) => {
      if (!owner || !flags) {
        return
      }
      const ownedRows = rows.filter(
        row => row.connection_id === owner.connectionId && (row.profile || 'default') === owner.profile
      )
      for (const alias of lineageAliases(id, ownedRows)) {
        const key = settlementOwnerKey({ id: alias, connection_id: owner.connectionId, profile: owner.profile })
        next[key] = (next[key] || 0) | flags
      }
    }
    for (const [id, state] of Object.entries(states)) {
      const last = state.messages.at(-1)
      const error = Boolean(last?.error)
      const confirmed = (state.busy && state.turnLive) || sessionNeedsInput(state, id)
      if (!error && !confirmed) {
        continue
      }
      const owner = sessionOwnerRouteFromScope(state.owner ?? knownOwnerForSession(id))
      const row = rows.find(
        candidate =>
          candidate.connection_id === owner?.connectionId &&
          (candidate.profile || 'default') === owner?.profile &&
          lineageAliases(candidate.id, [candidate]).includes(state.storedSessionId || id)
      )
      const newError =
        error && !last?.failedSend && (last?.timestamp || 0) > (row?.settled_at ?? Number.POSITIVE_INFINITY)
      claim(state.storedSessionId || id, owner, (error ? 1 : 0) | (confirmed || newError ? 2 : 0))
    }
    for (const tile of tiles) {
      if (tile.error) {
        claim(tile.storedSessionId, tile.ownerRoute, 3)
      }
    }
    return (attention = stableRecord(attention, next))
  }
)
