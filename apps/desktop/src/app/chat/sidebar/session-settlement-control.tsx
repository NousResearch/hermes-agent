import type { KeyboardEvent } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { settlementCopy } from '@/i18n/session-settlement-copy'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { setSessionSettled } from '@/store/session-settlement'
import { $settlementRuntimeAttention, settlementOwnerKey } from '@/store/session-settlement-attention'
import { canSettleSession } from '@/store/session-settlement-policy'
import type { SessionInfo } from '@/types/hermes'

export function settleRowKey(event: KeyboardEvent, row: SessionInfo): void {
  if (
    event.target !== event.currentTarget &&
    (event.target as HTMLElement).closest('input, textarea, [contenteditable=true]')
  ) {
    return
  }
  if (event.key.toLowerCase() !== 'e' || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) {
    return
  }
  event.preventDefault()
  event.stopPropagation()
  void setSessionSettled(row, !row.settled_at)
}

interface SessionSettlementControlProps {
  row: SessionInfo
  className?: string
}

export function SessionSettlementControl({ row, className }: SessionSettlementControlProps) {
  const { locale } = useI18n()
  const state = useStoreSelector($sessionDotStateById, states => states[row.id])
  useStoreSelector($settlementRuntimeAttention, states => states[settlementOwnerKey(row)])
  const copy = settlementCopy(locale)
  const settled = Boolean(row.settled_at)
  if (row.archived || row.provisional) {
    return null
  }
  const allowed = settled || canSettleSession(row, state)
  return (
    <Button
      aria-disabled={!allowed}
      aria-label={settled ? copy.restore : copy.settle}
      className={cn(
        'opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100',
        className
      )}
      data-session-settle=""
      onClick={event => {
        event.stopPropagation()
        void setSessionSettled(row, !settled)
      }}
      onPointerDown={event => event.stopPropagation()}
      size="icon-xs"
      title={allowed ? (settled ? copy.restore : `${copy.settle} (E)`) : copy.protected}
      variant="ghost"
    >
      <Codicon name={settled ? 'arrow-up' : 'check'} size="0.875rem" />
    </Button>
  )
}
