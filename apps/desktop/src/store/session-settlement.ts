import { atom } from 'nanostores'

import { $apiRequestScope, ambientOwnerConnectionId } from '@/api/client'
import { mutateSessionHttp } from '@/api/sessions'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { settlementCopy } from '@/i18n/session-settlement-copy'
import type { SessionInfo } from '@/types/hermes'

import { notify, notifyError } from './notifications'
import { $pinnedSessionIds } from './pinned-sessions'
import { $cronSessions, $messagingSessions, $sessions, lineageAliases } from './session'
import { $sessionDotStateById } from './session-dot-state'
import { sessionOwnerRouteFromRow } from './session-request-router'
import { settlementOwnerKey } from './session-settlement-attention'
import { hasSettlementListAuthority } from './session-settlement-authority'
import { isSettlementEligibilityConflict } from './session-settlement-conflict'
import { hasUnsentSettlementDraft } from './session-settlement-draft'
import { canSettleSession } from './session-settlement-policy'

export const $sessionSettlementPending = atom<ReadonlySet<string>>(new Set())

function sameOwner(a: SessionInfo, b: SessionInfo): boolean {
  return (
    a.connection_id === b.connection_id &&
    (a.profile || 'default') === (b.profile || 'default') &&
    lineageAliases(a.id, [a, b]).includes(b.id)
  )
}

function optimisticReceipt(row: SessionInfo, settled: boolean): () => void {
  const now = Date.now() / 1000
  const patch = { settled_at: settled ? now : null, ...(!settled ? { settlement_active_at: now } : {}) }
  const originals = new Map<SessionInfo, SessionInfo>()
  for (const store of [$sessions, $messagingSessions, $cronSessions]) {
    store.set(
      store.get().map(candidate => {
        if (!sameOwner(candidate, row)) {
          return candidate
        }
        const optimistic = { ...candidate, ...patch }
        originals.set(optimistic, candidate)
        return optimistic
      })
    )
  }
  const inserted = !$sessions.get().some(candidate => sameOwner(candidate, row)) ? { ...row, ...patch } : null
  if (inserted) {
    $sessions.set([...$sessions.get(), inserted])
  }
  return () => {
    for (const store of [$sessions, $messagingSessions, $cronSessions]) {
      store.set(
        store
          .get()
          .filter(candidate => candidate !== inserted)
          .map(candidate => originals.get(candidate) ?? candidate)
      )
    }
  }
}

export async function setSessionSettled(
  row: SessionInfo,
  settled: boolean,
  undo = true,
  background = false,
  onFailure?: () => void
): Promise<boolean> {
  const automatic = background && settled
  const key = settlementOwnerKey(row)
  const copy = settlementCopy(getRuntimeI18nLocale())
  if ($sessionSettlementPending.get().has(key)) {
    return false
  }
  if (settled && !canSettleSession(row, $sessionDotStateById.get()[row.id])) {
    if (!background) {
      notify({ kind: 'info', message: copy.protected })
    }
    return false
  }
  const observedActivity = Math.max(row.last_active || row.started_at, row.settlement_active_at || 0)
  const canAutoSettle = () => {
    const candidates = [$sessions, $messagingSessions, $cronSessions]
      .flatMap(store => store.get())
      .filter(candidate => sameOwner(candidate, row))
    const scope = $apiRequestScope.get()
    return (
      candidates.length > 0 &&
      hasSettlementListAuthority(row) &&
      (row.connection_id || ambientOwnerConnectionId()) === ambientOwnerConnectionId() &&
      (row.profile || 'default') === (scope.profile || 'default') &&
      candidates.every(
        current =>
          canSettleSession(current, $sessionDotStateById.get()[current.id]) &&
          !current.pinned &&
          Math.max(current.last_active || current.started_at, current.settlement_active_at || 0) <= observedActivity &&
          !lineageAliases(current.id, [current]).some(id => $pinnedSessionIds.get().includes(id)) &&
          $sessionDotStateById.get()[current.id] !== 'draft' &&
          !hasUnsentSettlementDraft(current)
      )
    )
  }
  if (automatic && !canAutoSettle()) {
    return false
  }
  $sessionSettlementPending.set(new Set([...$sessionSettlementPending.get(), key]))
  const rollback = optimisticReceipt(row, settled)
  try {
    if (automatic) {
      await mutateSessionHttp(
        row.id,
        'PATCH',
        { settled, auto_settle_before: observedActivity },
        sessionOwnerRouteFromRow(row),
        undefined,
        async () => {
          if (!canAutoSettle()) {
            throw new Error('session_busy: automatic settlement eligibility changed')
          }
        }
      )
    } else {
      await mutateSessionHttp(row.id, 'PATCH', { settled }, sessionOwnerRouteFromRow(row))
    }
    if (undo && settled) {
      notify({
        message: copy.settled,
        durationMs: 6000,
        action: {
          label: copy.undo,
          onClick: () => {
            void setSessionSettled(row, false, false)
          }
        }
      })
    }
    return true
  } catch (error) {
    rollback()
    if (background && isSettlementEligibilityConflict(error)) {
      return false
    }
    onFailure?.()
    notifyError(error, copy.failed)
    return false
  } finally {
    $sessionSettlementPending.set(new Set([...$sessionSettlementPending.get()].filter(value => value !== key)))
  }
}
