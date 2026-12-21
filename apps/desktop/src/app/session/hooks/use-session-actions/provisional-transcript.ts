import { atom } from 'nanostores'

import type { SessionInfo } from '@/hermes'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { $messages, setMessages } from '@/store/session'
import type { SessionProfileRoute } from '@/store/session-request-router'
import { loadTranscriptTail, sameTranscriptScope, type TranscriptTailScope } from '@/store/transcript-tail-cache'

import type { HoistedTranscriptPrefetch } from './resume-prefetch'

export function transcriptRestScope(
  owner: SessionProfileRoute | undefined,
  stored: SessionInfo | undefined,
  ambientConnectionId: string
): TranscriptTailScope | undefined {
  const connectionId = owner ? owner.connectionId : stored?.connection_id || ambientConnectionId
  const profile = owner?.targetProfile || owner?.profile || stored?.profile

  return connectionId ? { connectionId, profile: profile || 'default' } : profile || undefined
}

/** The transcript array a cache paint last put on screen. The cache holds only
 *  a bounded tail, so while this exact array is shown, older rows may be
 *  missing; the authoritative read replaces it with a new array. */
export const $provisionalTranscript = atom<null | readonly ChatMessage[]>(null)

/** Display-only cache paint: never becomes runtime or persisted-display authority. */
export function provisionalTranscriptPaint(storedSessionId: string, isCurrent: () => boolean) {
  let messages: ChatMessage[] | null = null
  let scopeKey: string | undefined
  let currentScope: TranscriptTailScope | undefined

  return {
    get messages() {
      return messages
    },
    paint(scope: TranscriptTailScope | undefined) {
      if (!isCurrent()) {
        return
      }

      const nextKey = JSON.stringify(scope)

      if (messages !== null && nextKey !== scopeKey) {
        if ($messages.get() === messages) {
          setMessages([])
        }

        if ($provisionalTranscript.get() === messages) {
          $provisionalTranscript.set(null)
        }

        messages = null
      }

      scopeKey = nextKey
      currentScope = scope

      // An unknown owner is not permission to read a legacy unscoped entry.
      if (!scope || messages !== null || $messages.get().length > 0) {
        return
      }

      messages = loadTranscriptTail(storedSessionId, scope)

      if (messages) {
        $provisionalTranscript.set(messages)
        setMessages(messages)
      }
    },
    /** The click-time REST read, painted the same display-only way when nothing is on screen yet.
     *  A read from an owner the resume has since moved off (a later `paint` with another scope) is dropped. */
    paintRead(scope: TranscriptTailScope | undefined, read: ChatMessage[]) {
      if (!isCurrent() || !scope || !read.length || messages !== null || $messages.get().length > 0) {
        return
      }

      if (scopeKey !== undefined && !sameTranscriptScope(currentScope, scope)) {
        return
      }

      scopeKey = JSON.stringify(scope)
      currentScope = scope
      messages = read
      setMessages(read)
    }
  }
}

/**
 * Cache-paint `scope`, then paint the click-time read the moment it lands until
 * the returned close runs. A first open of an agent's chat holds that read while
 * the gateway swaps to the agent (route probe + descriptor IPC); after the swap
 * the cold path takes the read over. No scope (an unknown owner) paints nothing.
 */
export function paintEarlyRead(
  provisional: ReturnType<typeof provisionalTranscriptPaint>,
  scope: TranscriptTailScope | undefined,
  hoisted: HoistedTranscriptPrefetch | null,
  listedSessionId: string | undefined
): () => void {
  if (!scope) {
    return () => {}
  }

  let open = true
  provisional.paint(scope)
  void hoisted?.promise.then(page => {
    if (page && open && (!page.session_id || page.session_id === listedSessionId)) {
      // Paint under the scope the read came from, so the painter can reject a superseded owner.
      provisional.paintRead(hoisted.scope, toChatMessages(page.messages))
    }
  })

  return () => {
    open = false
  }
}
