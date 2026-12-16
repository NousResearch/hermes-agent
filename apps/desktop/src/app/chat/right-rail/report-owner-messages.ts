import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useMemo } from 'react'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { $rotatedSessionIds, latestSessionId } from '@/store/preview-ownership'
import { $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionStates } from '@/store/session-states'
import { $transcriptTailBySessionId, type TranscriptTailState } from '@/store/transcript-tail'

/** The owning chat's loaded transcript. `complete` is false while it is empty
 *  (loading, released) or its tail page left older rows unloaded, so a source
 *  missing from it may still have been read. */
export interface OwnerTranscript {
  complete: boolean
  messages: readonly ChatMessage[]
}

/** The stored session id a tail-paging key names (bare id or scoped tuple). */
function tailKeySession(key: string): string {
  if (!key.startsWith('[')) {
    return key
  }

  try {
    const parsed = JSON.parse(key)

    return Array.isArray(parsed) && typeof parsed[2] === 'string' ? parsed[2] : key
  } catch {
    return key
  }
}

function olderRowsUnloaded(
  tails: Record<string, TranscriptTailState>,
  owner: string,
  rotated: Parameters<typeof latestSessionId>[1]
): boolean {
  return Object.entries(tails).some(
    ([key, tail]) => tail.possiblyTruncated && latestSessionId(tailKeySession(key), rotated) === owner
  )
}

/** The transcript of the chat that owns a preview tab, or `null` when that
 *  chat's transcript is not loaded here (its reads are unknown, not none).
 *  A loaded one is `complete` only when non-empty and fully paged in.
 *
 *  Preview panes sit beside chat tiles, outside any tile's session view, so the
 *  owner is the tab's stored session id; a tab with none (pinned, or opened on
 *  a fresh draft) belongs to the drawer showing it: the focused chat. Both
 *  follow compression rotations as they land. The primary chat is read through
 *  its view (which covers an unsent draft); any other chat through its live
 *  runtime slice. */
export function useOwnerMessages(sessionId?: string): null | OwnerTranscript {
  const $owned = useMemo(
    () =>
      computed(
        [
          $sessionStates,
          PRIMARY_SESSION_VIEW.$messages,
          $selectedStoredSessionId,
          $focusedStoredSessionId,
          $rotatedSessionIds,
          $transcriptTailBySessionId
        ],
        (states, primary, selected, focused, rotated, tails): null | OwnerTranscript => {
          const owner = latestSessionId(sessionId ?? focused, rotated)

          const loaded = (messages: readonly ChatMessage[]): OwnerTranscript => ({
            complete: messages.length > 0 && !(owner && olderRowsUnloaded(tails, owner, rotated)),
            messages
          })

          if (!owner || owner === latestSessionId(selected, rotated)) {
            return loaded(primary)
          }

          let best: null | readonly ChatMessage[] = null

          for (const state of Object.values(states)) {
            if (state && latestSessionId(state.storedSessionId, rotated) === owner) {
              // Two runtimes can hold one chat (a cold resume beside a tile): the fuller transcript wins.
              best = !best || state.messages.length > best.length ? state.messages : best
            }
          }

          return best && loaded(best)
        }
      ),
    [sessionId]
  )

  return useStore($owned)
}
