import type { SessionInfo } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { $messages, setMessages } from '@/store/session'
import type { SessionProfileRoute } from '@/store/session-request-router'
import { loadTranscriptTail, type TranscriptTailScope } from '@/store/transcript-tail-cache'

export function transcriptRestScope(
  owner: SessionProfileRoute | undefined,
  stored: SessionInfo | undefined,
  ambientConnectionId: string
): TranscriptTailScope | undefined {
  const connectionId = owner ? owner.connectionId : stored?.connection_id || ambientConnectionId
  const profile = owner?.targetProfile || owner?.profile || stored?.profile

  return connectionId ? { connectionId, profile: profile || 'default' } : profile || undefined
}

/** True when two REST transcript scopes name the same backend entry (both
 *  normalize to `{connectionId, profile}`; `default` is the empty profile). */
export function sameTranscriptScope(a: TranscriptTailScope | undefined, b: TranscriptTailScope | undefined): boolean {
  const normalize = (scope: TranscriptTailScope | undefined) =>
    typeof scope === 'string'
      ? { connectionId: '', profile: scope.trim() || 'default' }
      : scope
        ? {
            connectionId: String(scope.connectionId ?? '').trim(),
            profile: String(scope.profile ?? '').trim() || 'default'
          }
        : null

  return JSON.stringify(normalize(a)) === JSON.stringify(normalize(b))
}

/** Display-only cache paint: never becomes runtime or persisted-display authority. */
export function provisionalTranscriptPaint(storedSessionId: string, isCurrent: () => boolean) {
  let messages: ChatMessage[] | null = null
  let scopeKey: string | undefined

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

        messages = null
      }

      scopeKey = nextKey

      // An unknown owner is not permission to read a legacy unscoped entry.
      if (!scope || messages !== null || $messages.get().length > 0) {
        return
      }

      messages = loadTranscriptTail(storedSessionId, scope)

      if (messages) {
        setMessages(messages)
      }
    }
  }
}
