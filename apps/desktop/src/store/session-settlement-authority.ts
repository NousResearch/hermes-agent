import { atom } from 'nanostores'

import type { SessionInfo } from '@/types/hermes'

interface SettlementListCommit {
  rows: readonly SessionInfo[]
  connectionId: null | string
  excludedConnections?: readonly string[]
  excludedProfiles?: readonly string[]
}

const slices = new Map<string, Map<string, SessionInfo>>()
export const $settlementListAuthority = atom<ReadonlyMap<string, SessionInfo>>(new Map())

function rowKey(row: SessionInfo, fallback = 'local'): string {
  return JSON.stringify([row.connection_id?.trim() || fallback, row.profile?.trim() || 'default', row.id])
}

/** Only raw rows from a successfully committed list response grant authority.
 * Reconciled survivors and disk snapshots never do. This state is not persisted. */
export function recordSettlementListAuthority(slice: string, commit: SettlementListCommit): void {
  const owner = commit.connectionId || 'local'
  const rows = commit.rows.filter(
    row =>
      !commit.excludedConnections?.includes(row.connection_id || owner) &&
      !commit.excludedProfiles?.includes('all') &&
      !commit.excludedProfiles?.includes(row.profile || 'default')
  )
  slices.set(
    slice,
    new Map(rows.map(row => [rowKey(row, owner), { ...row, connection_id: row.connection_id || owner }]))
  )
  $settlementListAuthority.set(new Map([...slices.values()].flatMap(rows => [...rows])))
}

/** A matching id alone cannot authorize an older copy kept by reconciliation. */
export function hasSettlementListAuthority(row: SessionInfo): boolean {
  const live = $settlementListAuthority.get().get(rowKey(row))
  return Boolean(
    live &&
    (live.last_active || live.started_at) === (row.last_active || row.started_at) &&
    (live.settled_at ?? null) === (row.settled_at ?? null) &&
    (live.settlement_active_at ?? null) === (row.settlement_active_at ?? null) &&
    live.message_count === row.message_count &&
    Boolean(live.pinned) === Boolean(row.pinned) &&
    Boolean(live.unread) === Boolean(row.unread)
  )
}

export function clearSettlementListAuthority(): void {
  slices.clear()
  if ($settlementListAuthority.get().size) {
    $settlementListAuthority.set(new Map())
  }
}
