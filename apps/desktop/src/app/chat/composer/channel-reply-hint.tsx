import { useStore } from '@nanostores/react'

import { useSessionView } from '@/app/chat/session-view'
import { PlatformSourceGlyph } from '@/app/messaging/platform-icon'
import { composerFloatingPill } from '@/components/chat/composer-dock'
import { useI18n } from '@/i18n'
import { channelReplyState } from '@/lib/channel-reply-hint'
import { messagingSessionSource, sessionSourceLabel } from '@/lib/session-source'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $channelSendOutcome } from '@/store/channel-send-outcome'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import { $messagingSessions, $sessions, sessionMatchesStoredId } from '@/store/session'

/**
 * A chat that came from a messaging platform (Telegram, WhatsApp...) says above the composer
 * which channel it is and where a reply to what you type here goes: the gateway that owns the
 * chat answers on the platform AND here, while your own message shows only here. A send waiting
 * behind the platform's turn, refused, or unconfirmed says so instead.
 */
export function ChannelReplyHint({ queueKey }: { queueKey: null | string }) {
  const { t } = useI18n()
  const view = useSessionView()
  const storedId = useStore(view.$storedId)

  // Messaging-origin chats are listed in their own slice; recents can hold one too (a reopened chat).
  const messagingRows = useStore($messagingSessions)
  const recentRows = useStore($sessions)

  const source = storedId
    ? messagingSessionSource(
        [...messagingRows, ...recentRows].find(row => sessionMatchesStoredId(row, storedId))?.source
      )
    : null

  const outcome = useStoreSelector($channelSendOutcome, map => (storedId ? map[storedId] : undefined))

  const queuedOnOwner = useStoreSelector($queuedPromptsBySession, queues =>
    [queueKey, storedId].some(key => key && queues[key]?.some(entry => entry.serverStatus === 'queued'))
  )

  if (!source) {
    return null
  }

  const platform = sessionSourceLabel(source) ?? source
  const state = channelReplyState({ outcome, queuedOnOwner })
  const warn = state === 'busy' || state === 'unconfirmed'

  return (
    <span
      className={cn(
        composerFloatingPill,
        'cursor-default hover:bg-(--composer-fill) hover:text-(--ui-text-secondary)',
        warn && 'text-warning hover:text-warning'
      )}
      data-channel-reply={state}
      data-slot="composer-channel-reply"
      role="status"
    >
      <PlatformSourceGlyph
        aria-hidden="true"
        className="inline-flex size-3.5 shrink-0 items-center justify-center [&_svg]:size-3.5"
        platformId={source}
        platformName={platform}
      />
      {t.composer.channelReply[state](platform)}
    </span>
  )
}
