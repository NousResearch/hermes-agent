import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { settlementCopy } from '@/i18n/session-settlement-copy'
import { sessionTitle } from '@/lib/chat-runtime'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { $sessionSettlementPending, setSessionSettled } from '@/store/session-settlement'
import { $settlementRuntimeAttention, settlementOwnerKey } from '@/store/session-settlement-attention'
import { isSessionSettled } from '@/store/session-settlement-policy'
import type { SessionInfo } from '@/types/hermes'

import { SessionSettlementControl, settleRowKey } from './session-settlement-control'
import { useInactivitySettlement } from './use-inactivity-settlement'

interface SettledSessionsProps {
  hidden?: boolean
  rows: readonly SessionInfo[]
  query?: string
  onResumeSession: (id: string, row?: SessionInfo) => void
}

export function SettledSessions({ hidden = false, rows, query = '', onResumeSession }: SettledSessionsProps) {
  useInactivitySettlement(rows)
  const { locale } = useI18n()
  const states = useStore($sessionDotStateById)
  const attention = useStore($settlementRuntimeAttention)
  const pending = useStore($sessionSettlementPending)
  const [open, setOpen] = useState(false)
  const copy = settlementCopy(locale)
  const settled = rows.filter(row => isSessionSettled(row, states[row.id]))
  const matching = settled.filter(row =>
    sessionTitle(row).toLocaleLowerCase().includes(query.trim().toLocaleLowerCase())
  )

  const wakeAttempts = useRef(new Map<string, number>())
  useEffect(() => {
    const present = new Set(rows.map(settlementOwnerKey))
    for (const key of wakeAttempts.current.keys()) {
      if (!present.has(key)) {
        wakeAttempts.current.delete(key)
      }
    }
    for (const row of rows) {
      const key = settlementOwnerKey(row)
      if (!row.settled_at || pending.has(key)) {
        continue
      }
      const needsAttention = row.unread || row.handoff_error || Boolean((attention[key] || 0) & 2)
      if (needsAttention && wakeAttempts.current.get(key) !== row.settled_at) {
        // The same refused receipt stays visible, without retrying on rollback
        // or each list refresh. Explicit Return to Active remains available.
        wakeAttempts.current.set(key, row.settled_at)
        void setSessionSettled(row, false, false, true)
      }
    }
  }, [rows, attention, pending])

  if (hidden || !settled.length) {
    return null
  }
  return (
    <details
      className="shrink-0 px-2 py-1"
      onToggle={event => setOpen(event.currentTarget.open)}
      open={open || Boolean(query.trim())}
    >
      <summary className="cursor-pointer rounded-sm py-2 text-sm text-(--ui-text-secondary) focus-visible:ring-2 focus-visible:ring-sidebar-ring">
        {copy.settled} ({settled.length})
      </summary>
      <div aria-label={copy.settled} className="max-h-64 overflow-y-auto" role="group">
        {matching.map(row => (
          <div className="group flex items-center gap-1" key={JSON.stringify([row.connection_id, row.profile, row.id])}>
            <button
              className="min-w-0 flex-1 truncate rounded-sm py-2 text-left text-sm focus-visible:ring-2 focus-visible:ring-sidebar-ring"
              onClick={() => onResumeSession(row.id, row)}
              onKeyDown={event => settleRowKey(event, row)}
              type="button"
            >
              {sessionTitle(row)}
            </button>
            <SessionSettlementControl row={row} />
          </div>
        ))}
      </div>
    </details>
  )
}
