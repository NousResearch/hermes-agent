import { useEffect, useState } from 'react'

import { useContributions } from '@/contrib'
import {
  CHAT_HEADER_IDENTITY_AREA,
  type ChatHeaderIdentity,
  type ChatHeaderIdentityContribution,
  type ChatHeaderIdentityProps
} from '@/lib/chat-header-identity'

import { TitleMenuTrigger } from './ui/title-menu-trigger'

function contributionData(value: unknown): ChatHeaderIdentityContribution | undefined {
  const data = value as ChatHeaderIdentityContribution | undefined

  return typeof data?.resolve === 'function' ? data : undefined
}

/** First registration that claims the session; every contribution declines for
 *  chats it does not own. A plugin bug is contained here — that contribution is
 *  skipped (and logged) instead of taking the header down with it. */
function firstIdentity(
  contributions: readonly { data?: unknown; id: string }[],
  props: ChatHeaderIdentityProps
): ChatHeaderIdentity | null {
  for (const contribution of contributions) {
    const resolve = contributionData(contribution.data)?.resolve

    if (!resolve) {
      continue
    }

    try {
      const identity = resolve(props)

      if (identity) {
        return identity
      }
    } catch (error) {
      console.warn(`[chat-header-identity] ${contribution.id} failed to resolve`, error)
    }
  }

  return null
}

/**
 * The chat header's contributed identity: a plugin-owned name and compact
 * artwork (a bot's real name and badge) in place of the generic stored title,
 * inside the same session-actions trigger so rename/pin/delete stay put.
 *
 * The slot mounts every registration and lets each answer for its session —
 * a plugin's roster loads after the chat, so it must be able to subscribe and
 * repaint. Contributions that do not claim the session leave core's title
 * exactly as it was.
 */
export function ChatHeaderIdentitySlot({ sessionId, title }: ChatHeaderIdentityProps) {
  const contributions = useContributions(CHAT_HEADER_IDENTITY_AREA)
  const [, setEpoch] = useState(0)

  useEffect(() => {
    const disposers: (() => void)[] = []

    for (const contribution of contributions) {
      const subscribe = contributionData(contribution.data)?.subscribe

      if (!subscribe) {
        continue
      }

      try {
        disposers.push(subscribe(() => setEpoch(epoch => epoch + 1)))
      } catch (error) {
        console.warn(`[chat-header-identity] ${contribution.id} failed to subscribe`, error)
      }
    }

    return () => disposers.forEach(dispose => dispose())
  }, [contributions])

  const identity = firstIdentity(contributions, { sessionId, title })

  return <TitleMenuTrigger leading={identity?.badge}>{identity?.title ?? title}</TitleMenuTrigger>
}
