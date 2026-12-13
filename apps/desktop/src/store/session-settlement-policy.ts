import type { SessionInfo } from '@/types/hermes'

import type { SessionDotState } from './session-dot-state'
import { $settlementRuntimeAttention, settlementOwnerKey } from './session-settlement-attention'

export function canSettleSession(
  row: SessionInfo,
  state?: SessionDotState,
  attention: Readonly<Record<string, number>> = $settlementRuntimeAttention.get()
): boolean {
  return (
    !row.archived &&
    !row.provisional &&
    !row.unread &&
    !row.handoff_error &&
    !((attention[settlementOwnerKey(row)] || 0) & 1) &&
    (state === undefined || state === 'idle' || state === 'draft')
  )
}

export function isSessionSettled(
  row: SessionInfo,
  state?: SessionDotState,
  attention: Readonly<Record<string, number>> = $settlementRuntimeAttention.get()
): boolean {
  return Boolean(row.settled_at) && canSettleSession(row, state, attention)
}

export function inactivitySettlementDue(
  row: SessionInfo,
  state: SessionDotState | undefined,
  now: number,
  days: number,
  archiveDays: number
): boolean {
  if (days <= 0 || row.settled_at || row.pinned || state === 'draft' || !canSettleSession(row, state)) {
    return false
  }
  const activity = row.last_active || row.started_at
  const age = now - Math.max(activity, row.settlement_active_at || 0)
  return age >= days * 86400 && (archiveDays <= 0 || now - activity < archiveDays * 86400)
}
