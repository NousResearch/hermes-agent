import type { ActionItemSpec } from '@/components/ui/actions-menu'
import { enChatLock } from '@/i18n/en_chat_lock'
import { triggerHaptic } from '@/lib/haptics'
import { hostHas } from '@/lib/host-capabilities'
import {
  lockChatSession,
  openChatLockSetupDialog,
  openRemoveChatLockDialog
} from '@/store/chat-lock'

export interface SessionLockActionLabels {
  lockChat: string
  lockNow: string
  removeLock: string
}

/** Shared lock/remove-lock menu items, mirroring `buildSessionPinActionItem`.
 *  Hidden when `hostHas('chatLock')` is false (browser-hosted Webapp). */
export function buildSessionLockActionItems({
  configured,
  hasPasscode,
  hidden,
  labels,
  onOpenDialog,
  sessionId
}: {
  configured: boolean
  hasPasscode: boolean
  hidden: boolean
  labels?: SessionLockActionLabels
  onOpenDialog?: () => void
  sessionId: string
}): ActionItemSpec[] {
  if (!hostHas('chatLock') || !sessionId) {
    return []
  }

  const resolvedLabels = labels ?? enChatLock

  if (!configured) {
    return [
      {
        disabled: !sessionId,
        icon: 'lock',
        label: resolvedLabels.lockChat,
        onSelect: () => {
          triggerHaptic('selection')

          if (!hasPasscode) {
            onOpenDialog?.()
            openChatLockSetupDialog(sessionId)

            return
          }

          void lockChatSession(sessionId)
        }
      }
    ]
  }

  return [
    ...(!hidden
      ? [
          {
            disabled: !sessionId,
            icon: 'lock',
            label: resolvedLabels.lockNow,
            onSelect: () => {
              triggerHaptic('selection')
              void lockChatSession(sessionId)
            }
          } satisfies ActionItemSpec
        ]
      : []),
    {
      disabled: !sessionId,
      icon: 'unlock',
      label: resolvedLabels.removeLock,
      onSelect: () => {
        triggerHaptic('selection')
        onOpenDialog?.()
        openRemoveChatLockDialog(sessionId)
      }
    }
  ]
}
