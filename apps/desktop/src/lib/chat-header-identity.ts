import type { ReactNode } from 'react'

/**
 * CHAT HEADER IDENTITY — whose chat is open, as a contribution area.
 *
 * Core titles a session from its stored row (`sessionTitle`). That title is
 * the session's identity, not necessarily its owner's: a canonical bot chat is
 * named "Bot Chat" by the gateway's UNIQUE(title) registry, so the generic
 * heading is all core can know. The plugin that owns the chat is the only one
 * who can say what it should read as, and what artwork belongs beside it.
 *
 * A contribution resolves a session to a display identity, or declines with
 * `null` so core's title stands untouched. Ownership is per session; entries
 * are asked in registration order and the first claim wins (a header has ONE
 * heading, not a stack).
 *
 * `resolve` runs during render and must be synchronous and side-effect free.
 * It may read a plugin's live stores, and a contribution whose data arrives
 * later supplies `subscribe` so the header re-resolves when that data changes
 * — the same asynchrony as the chat-empty slot, without re-registering on
 * every store tick.
 */

export const CHAT_HEADER_IDENTITY_AREA = 'chat.header.identity'

/** Props handed to a chat-header identity contribution's `resolve`. */
export interface ChatHeaderIdentityProps {
  /** Stored id of the chat on screen (the lineage tip when it matches one). */
  sessionId: string
  /** The stored title core would show if every contribution declines. */
  title: string
}

/** What a claiming contribution wants the header to show. */
export interface ChatHeaderIdentity {
  /** Display name for the chat, replacing {@link ChatHeaderIdentityProps.title}. */
  title: string
  /** Compact artwork shown before the name, e.g. a bot badge. */
  badge?: ReactNode
  /** The profile that owns the chat, when the contributor knows it. A surface
   *  that offers "open this agent's settings" builds its route from it. */
  profile?: string
  /** Registry connection serving {@link profile}, when it is not the active one. */
  connectionId?: string
}

/** Payload of a `chat.header.identity` contribution's `data`. */
export interface ChatHeaderIdentityContribution {
  /** Resolves the session's owner, or returns `null` to leave core's title
   *  alone. Called during render; keep it synchronous and side-effect free. */
  resolve: (props: ChatHeaderIdentityProps) => ChatHeaderIdentity | null
  /** Optional change signal for `resolve`'s sources. The header re-resolves
   *  whenever it fires; return a disposer. A contribution that reads only
   *  props can omit it. */
  subscribe?: (onChange: () => void) => () => void
}
