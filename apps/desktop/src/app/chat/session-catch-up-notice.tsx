import { useStore } from '@nanostores/react'

import { useDelayedLoading } from '@/components/assistant-ui/thread/use-delayed-loading'
import { useI18n } from '@/i18n'
import { $sessionCatchUps } from '@/store/session-catch-up'

import { useSessionCatchUpCopy } from './session-catch-up-copy'

/** A gap filled within this long never paints: only a sustained mismatch is news. */
export const CATCH_UP_NOTICE_DELAY_MS = 1_500

/**
 * Shown in a live chat while frames this window missed are being fetched from
 * its owner, with the last time the chat was known to be current. In flow above
 * the thread, never over it; nothing to click: it clears once the chat is caught up.
 */
export function SessionCatchUpNotice({ sessionId }: { sessionId: null | string }) {
  const catchUps = useStore($sessionCatchUps)
  const catchUp = sessionId ? catchUps.get(sessionId) : undefined
  const sustained = useDelayedLoading(Boolean(catchUp), CATCH_UP_NOTICE_DELAY_MS)
  const copy = useSessionCatchUpCopy()
  const { locale } = useI18n()

  if (!catchUp || !sustained) {
    return null
  }

  const confirmed = catchUp.lastConfirmedAt
    ? new Date(catchUp.lastConfirmedAt).toLocaleTimeString(locale, {
        hour: 'numeric',
        minute: '2-digit',
        second: '2-digit'
      })
    : null

  return (
    <div
      className="mx-2 mt-2 shrink-0 rounded-lg border border-(--ui-stroke-secondary) bg-(--ui-chat-surface-background) px-2 py-1 text-[0.7rem] text-muted-foreground shadow-sm"
      data-slot="session-catch-up"
      role="status"
    >
      {confirmed ? copy.catchingUp(confirmed) : copy.catchingUpUnknown}
    </div>
  )
}
