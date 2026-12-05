import type { ChatHeaderIdentityProps } from '@/lib/chat-header-identity'

import { useChatHeaderIdentity } from './chat-header-identity-slot'

/**
 * The compact, persistent identity of the chat on screen, rendered IN FLOW at
 * the top of the conversation stage.
 *
 * `ChatHeader` is CSS-hidden inside the layout tree (a zero-height titlebar
 * band), and split-pane tiles never mount it. This bar is the visible surface:
 * the same contributed identity the header resolves, but placed inside the
 * chat the user is actually looking at — primary or tile.
 *
 * Rendered only once the chat has messages: an empty canonical Bot Chat is
 * already introduced by `BotChatEmpty`, so showing the owner twice would be
 * noise. Non-bot chats resolve no identity and render nothing.
 */
export function ChatIdentityBar({
  enabled,
  sessionId,
  title
}: ChatHeaderIdentityProps & { enabled: boolean }) {
  const identity = useChatHeaderIdentity({ sessionId, title })

  if (!enabled || !identity) {
    return null
  }

  return (
    <div
      className="flex h-8 shrink-0 items-center gap-2 border-b border-(--ui-stroke-tertiary) bg-(--ui-chat-surface-background) px-3 text-(--ui-text-secondary)"
      data-slot="chat-identity-bar"
      data-testid="chat-identity-bar"
    >
      {identity.badge ? <span className="flex shrink-0 items-center">{identity.badge}</span> : null}
      <span className="min-w-0 truncate text-xs font-medium leading-none">{identity.title}</span>
    </div>
  )
}
