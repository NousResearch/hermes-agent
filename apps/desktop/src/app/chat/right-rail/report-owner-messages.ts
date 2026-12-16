import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useMemo } from 'react'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { $rotatedSessionIds, latestSessionId } from '@/store/preview-ownership'
import { $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionStates } from '@/store/session-states'

/** The transcript of the chat that owns a preview tab, or `null` when that
 *  chat's transcript is not loaded here (its reads are unknown, not none).
 *
 *  Preview panes sit beside chat tiles, outside any tile's session view, so the
 *  owner is the tab's stored session id; a tab with none (pinned, or opened on
 *  a fresh draft) belongs to the drawer showing it: the focused chat. Both
 *  follow compression rotations as they land. The primary chat is read through
 *  its view (which covers an unsent draft); any other chat through its live
 *  runtime slice. */
export function useOwnerMessages(sessionId?: string): null | readonly ChatMessage[] {
  const $owned = useMemo(
    () =>
      computed(
        [
          $sessionStates,
          PRIMARY_SESSION_VIEW.$messages,
          $selectedStoredSessionId,
          $focusedStoredSessionId,
          $rotatedSessionIds
        ],
        (states, primary, selected, focused, rotated) => {
          const owner = latestSessionId(sessionId ?? focused, rotated)

          if (!owner || owner === latestSessionId(selected, rotated)) {
            return primary
          }

          let best: null | readonly ChatMessage[] = null

          for (const state of Object.values(states)) {
            if (state && latestSessionId(state.storedSessionId, rotated) === owner) {
              // Two runtimes can hold one chat (a cold resume beside a tile): the fuller transcript wins.
              best = !best || state.messages.length > best.length ? state.messages : best
            }
          }

          return best
        }
      ),
    [sessionId]
  )

  return useStore($owned)
}
