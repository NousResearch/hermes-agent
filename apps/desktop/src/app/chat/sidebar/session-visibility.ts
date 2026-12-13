import { useCallback, useMemo } from 'react'

import type { SessionDotState } from '@/store/session-dot-state'
import { isSessionSettled } from '@/store/session-settlement-policy'
import type { SessionInfo } from '@/types/hermes'

function pinnedIdentityIds(ids: readonly string[], sessions: readonly SessionInfo[]): Set<string> {
  const result = new Set(ids)
  for (const session of sessions) {
    result.add(session.id)
    if (session._lineage_root_id) {
      result.add(session._lineage_root_id)
    }
  }
  return result
}

export function restingSessionRows(
  rows: SessionInfo[],
  states: Readonly<Record<string, SessionDotState>>,
  includeSettled: boolean,
  attention?: Readonly<Record<string, number>>
): SessionInfo[] {
  return includeSettled ? rows : rows.filter(row => !isSessionSettled(row, states[row.id], attention))
}

export function usePinnedSessionIdentity(ids: readonly string[], sessions: readonly SessionInfo[]) {
  const identities = useMemo(() => pinnedIdentityIds(ids, sessions), [ids, sessions])
  return useCallback(
    (session: SessionInfo) =>
      identities.has(session.id) || (session._lineage_root_id != null && identities.has(session._lineage_root_id)),
    [identities]
  )
}

export function currentVisibilityRow(row: SessionInfo, loaded: readonly SessionInfo[]): SessionInfo {
  return (
    loaded.find(
      candidate =>
        candidate.connection_id === row.connection_id &&
        (candidate.profile || 'default') === (row.profile || 'default') &&
        (candidate.id === row.id || candidate.id === row._lineage_root_id || candidate._lineage_root_id === row.id)
    ) ?? row
  )
}
