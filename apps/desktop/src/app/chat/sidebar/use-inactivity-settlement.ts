import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { $apiRequestScope, ambientOwnerConnectionId } from '@/api/client'
import { getHermesConfigRecord } from '@/hermes'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { setSessionSettled } from '@/store/session-settlement'
import { $settlementListAuthority, hasSettlementListAuthority } from '@/store/session-settlement-authority'
import { inactivitySettlementDue } from '@/store/session-settlement-policy'
import type { SessionInfo } from '@/types/hermes'

export function useInactivitySettlement(rows: readonly SessionInfo[]): void {
  const scope = useStore($apiRequestScope)
  const authority = useStore($settlementListAuthority)
  const latest = useRef(rows)
  latest.current = rows
  const connectionId = scope.connectionId || ambientOwnerConnectionId()
  const profile = scope.profile || 'default'
  const live = [...authority.values()].some(
    row => row.connection_id === connectionId && (row.profile || 'default') === profile
  )
  useEffect(() => {
    let alive = true
    let sweeping = false
    const sweep = async () => {
      if (!live || sweeping || !latest.current.length || !connectionId) {
        return
      }
      sweeping = true
      try {
        const record = await getHermesConfigRecord({ connectionId, profile })
        const settings = record.sessions as Record<string, unknown> | undefined
        const days = Number(settings?.auto_settle_days) || 0
        const archiveDays = settings?.auto_archive ? Number(settings.auto_archive_days) || 3 : 0
        let failed = false
        for (const row of latest.current) {
          if (!alive || failed) {
            break
          }
          if (
            hasSettlementListAuthority(row) &&
            (row.profile || 'default') === profile &&
            (row.connection_id || connectionId) === connectionId &&
            inactivitySettlementDue(row, $sessionDotStateById.get()[row.id], Date.now() / 1000, days, archiveDays)
          ) {
            await setSessionSettled(row, true, false, true, () => {
              failed = true
            })
          }
        }
      } catch {
        // An unavailable configuration never opts the user into an automatic action.
      } finally {
        sweeping = false
      }
    }
    void sweep()
    // Row refreshes and optimistic rollbacks cannot restart failed requests. A
    // single sweep per minute also bounds retries when an owner is unavailable.
    const timer = setInterval(() => {
      void sweep()
    }, 60_000)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [connectionId, profile, live])
}
