import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { enChatLock } from '@/i18n/en_chat_lock'
import { triggerHaptic } from '@/lib/haptics'
import { hostHas } from '@/lib/host-capabilities'
import { Lock, LockOpen } from '@/lib/icons'
import {
  lockChatSession,
  openChatLockSetupDialog,
  requestUnlockInputFocus,
  useSessionLockState
} from '@/store/chat-lock'
import { notifyError } from '@/store/notifications'
import { $selectedStoredSessionId } from '@/store/session'

interface ChatLockButtonProps {
  lineageRootId?: string | null
  sessionId: string | null | undefined
  variant?: 'classic' | 'portal' | 'portal-simple'
}

export function ChatLockButton({ lineageRootId, sessionId, variant = 'classic' }: ChatLockButtonProps) {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const { configured, hasPasscode, hidden } = useSessionLockState(sessionId, lineageRootId)

  if (!hostHas('chatLock') || !sessionId) {
    return null
  }

  const label = hidden ? c.unlockChat : configured ? c.lockNow : c.lockChat

  const handleClick = () => {
    triggerHaptic('selection')

    if (hidden) {
      requestUnlockInputFocus()

      return
    }

    if (!hasPasscode) {
      openChatLockSetupDialog(sessionId)

      return
    }

    void lockChatSession(sessionId, lineageRootId).then(res => {
      if (!res.ok) {
        notifyError(new Error(res.error ?? 'lock_failed'), c.actionFailed)
      }
    })
  }

  const icon = hidden ? <Lock aria-hidden /> : <LockOpen aria-hidden />

  if (variant === 'portal-simple') {
    return (
      <Tip label={label} placement="toolbar">
        <button
          aria-label={label}
          aria-pressed={hidden}
          className="portal-simple-panel-toggle [-webkit-app-region:no-drag]"
          data-active={hidden || undefined}
          data-slot="chat-lock-toggle"
          onClick={handleClick}
          onPointerDown={event => event.stopPropagation()}
          type="button"
        >
          {icon}
        </button>
      </Tip>
    )
  }

  return (
    <Tip label={label} placement="toolbar">
      <Button
        aria-label={label}
        aria-pressed={hidden}
        className={
          variant === 'portal'
            ? 'portal-chrome-button [-webkit-app-region:no-drag]'
            : 'pointer-events-auto text-(--ui-text-tertiary) hover:text-foreground [-webkit-app-region:no-drag]'
        }
        data-slot="chat-lock-toggle"
        onClick={handleClick}
        onPointerDown={event => event.stopPropagation()}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        {icon}
      </Button>
    </Tip>
  )
}

export function PortalChatLockButton({
  paneId,
  variant = 'portal'
}: {
  paneId: string
  variant?: 'portal' | 'portal-simple'
}) {
  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const sessionId =
    paneId === 'workspace'
      ? selectedStoredSessionId
      : paneId.startsWith('session-tile:')
        ? paneId.slice('session-tile:'.length)
        : null

  return <ChatLockButton sessionId={sessionId} variant={variant} />
}
