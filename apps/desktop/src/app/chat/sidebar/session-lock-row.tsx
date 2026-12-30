import type { SessionInfo } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { enChatLock } from '@/i18n/en_chat_lock'
import { Lock } from '@/lib/icons'
import { useIsSessionLockedHidden } from '@/store/chat-lock'
import type { SessionDotState } from '@/store/session-dot-state'

export function maskPortalRowTitle(locked: boolean, rawTitle: string, t: Translations): string {
  return locked ? (t.chatLock ?? enChatLock).lockedChatTitle : rawTitle
}

export function useMaskedPortalRow(row: SessionInfo, rawTitle: string): { locked: boolean; title: string } {
  const { t } = useI18n()
  const locked = useIsSessionLockedHidden(row.id, row._lineage_root_id)

  return {
    locked,
    title: maskPortalRowTitle(locked, rawTitle, t)
  }
}

export function LockedPortalRowMark() {
  return (
    <span className="portal-row-mark flex items-center justify-center" data-slot="session-lock-icon">
      <Lock aria-hidden className="size-3.5 shrink-0 text-(--ui-text-tertiary)" />
    </span>
  )
}

export type PortalRowDotState = SessionDotState
