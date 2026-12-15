import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { currentSessionId } from '@/store/preview-ownership'
import { $sessionStates } from '@/store/session-states'

const NO_MESSAGES: ChatMessage[] = []

/** The transcript of the chat that owns a preview tab. Preview panes sit
 *  beside chat tiles, outside any tile's session view, so the owner comes
 *  from the tab's stored session id (followed through compression
 *  rotations), never from whichever chat is primary. A tab with no owner
 *  (pinned, or opened before its chat was stored) reads the primary chat it
 *  is shown beside; an owner with no live transcript reads nothing. */
export function useOwnerMessages(sessionId?: string): readonly ChatMessage[] {
  const { $messages: $primary } = useSessionView()

  const $owned = useMemo(
    () =>
      computed([$sessionStates, $primary], (states, primary) => {
        if (!sessionId) {
          return primary
        }

        const owner = currentSessionId(sessionId)
        const state = Object.values(states).find(candidate => candidate?.storedSessionId === owner)

        return state?.messages ?? NO_MESSAGES
      }),
    [$primary, sessionId]
  )

  return useStore($owned)
}
