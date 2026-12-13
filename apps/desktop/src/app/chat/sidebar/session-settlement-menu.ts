import { useStore } from '@nanostores/react'

import type { ActionItemSpec } from '@/components/ui/actions-menu'
import { useI18n } from '@/i18n'
import { settlementCopy } from '@/i18n/session-settlement-copy'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { setSessionSettled } from '@/store/session-settlement'
import { $settlementRuntimeAttention } from '@/store/session-settlement-attention'
import { canSettleSession } from '@/store/session-settlement-policy'
import type { SessionInfo } from '@/types/hermes'

export function useSettlementMenuItems(row?: SessionInfo): ActionItemSpec[] {
  const { locale } = useI18n()
  const copy = settlementCopy(locale)
  const states = useStore($sessionDotStateById)
  useStore($settlementRuntimeAttention)
  if (!row || row.archived) {
    return []
  }
  const settled = Boolean(row.settled_at)
  return [
    {
      label: settled ? copy.restore : copy.settle,
      icon: settled ? 'arrow-up' : 'check',
      disabled: !settled && !canSettleSession(row, states[row.id]),
      onSelect: () => {
        void setSessionSettled(row, !settled)
      }
    }
  ]
}
