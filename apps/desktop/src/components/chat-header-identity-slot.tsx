import { forwardRef, useEffect, useState, useSyncExternalStore } from 'react'
import type * as React from 'react'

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
 *  skipped (and logged) instead of taking the header down with it.
 *  `_storeVersion` is what the answer depends on besides its props: a contribution reads its
 *  plugin's stores, and without it the React Compiler keeps the first answer, so a chat restored
 *  before the roster loaded never got its agent's face. */
function firstIdentity(
  contributions: readonly { data?: unknown; id: string }[],
  props: ChatHeaderIdentityProps,
  _storeVersion: number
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

interface IdentityBridge {
  emit: () => void
  get: () => number
  subscribe: (onChange: () => void) => () => void
}

/** Bridges plugin-store subscriptions into React without a per-render version
 *  atom owned by one component: every contribution's `subscribe` wakes the
 *  same listener set `useSyncExternalStore` observes. */
function createBridge(): IdentityBridge {
  let version = 0
  const listeners = new Set<() => void>()

  return {
    emit: () => {
      version += 1
      listeners.forEach(listener => listener())
    },
    get: () => version,
    subscribe: onChange => {
      listeners.add(onChange)

      return () => {
        listeners.delete(onChange)
      }
    }
  }
}

/**
 * Resolve the chat's contributed identity and keep it live while the plugin's
 * own data loads. Shared by the in-flow identity bar (the visible surface) and
 * the session-actions trigger (standalone ChatHeader).
 */
export function useChatHeaderIdentity({ sessionId, title }: ChatHeaderIdentityProps): ChatHeaderIdentity | null {
  const contributions = useContributions(CHAT_HEADER_IDENTITY_AREA)
  const [bridge] = useState(createBridge)

  // Subscribe before the plugin-store effect below: React's external-store
  // subscription must exist before the post-subscribe resync can reach it.
  const storeVersion = useSyncExternalStore(bridge.subscribe, bridge.get, bridge.get)

  useEffect(() => {
    let active = true
    const disposers: (() => void)[] = []

    for (const contribution of contributions) {
      const subscribe = contributionData(contribution.data)?.subscribe

      if (typeof subscribe !== 'function') {
        continue
      }

      try {
        const dispose = subscribe(() => {
          if (active) {
            bridge.emit()
          }
        })

        if (typeof dispose === 'function') {
          disposers.push(dispose)
        } else {
          console.warn(`[chat-header-identity] ${contribution.id} subscribe returned no disposer`)
        }
      } catch (error) {
        console.warn(`[chat-header-identity] ${contribution.id} failed to subscribe`, error)
      }
    }

    // A store that changed between render and this commit has already fired
    // past us; re-resolve once now that every subscription is in place.
    bridge.emit()

    return () => {
      active = false

      for (const dispose of disposers) {
        try {
          dispose()
        } catch (error) {
          console.warn(`[chat-header-identity] dispose failed`, error)
        }
      }
    }
  }, [bridge, contributions])

  return firstIdentity(contributions, { sessionId, title }, storeVersion)
}

type TriggerProps = Omit<React.ComponentProps<typeof TitleMenuTrigger>, 'children' | 'leading' | 'title'>

export interface ChatHeaderIdentitySlotProps extends ChatHeaderIdentityProps, TriggerProps {}

/**
 * The chat header's contributed identity: a plugin-owned name and compact
 * artwork (a bot's real name and badge) in place of the generic stored title,
 * inside the same session-actions trigger so rename/pin/delete stay put.
 *
 * `SessionActionsMenu` clones this as its trigger, so every DOM prop and the
 * ref it hands down (pointer/key handlers, ARIA state) must land on the button
 * that Radix anchors the menu to.
 */
export const ChatHeaderIdentitySlot = forwardRef<HTMLButtonElement, ChatHeaderIdentitySlotProps>(
  function ChatHeaderIdentitySlot({ sessionId, title, ...triggerProps }, ref) {
    const identity = useChatHeaderIdentity({ sessionId, title })

    return (
      <TitleMenuTrigger {...triggerProps} leading={identity?.badge} ref={ref}>
        {identity?.title ?? title}
      </TitleMenuTrigger>
    )
  }
)
