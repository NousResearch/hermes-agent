import type { ChatMessage } from '@/lib/chat-messages'

export type ThreadLoadingState = 'response' | 'session'

export function lastVisibleMessageIsUser(messages: ChatMessage[]): boolean {
  // Allocation-free reverse scan — runs in a hot $messages computed.
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (!messages[i].hidden) {
      return messages[i].role === 'user'
    }
  }

  return false
}

export function threadLoadingState(
  loadingSession: boolean,
  busy: boolean,
  awaitingResponse: boolean,
  lastVisibleIsUser: boolean
): ThreadLoadingState | undefined {
  if (loadingSession) {
    return 'session'
  }

  if (busy && awaitingResponse && lastVisibleIsUser) {
    return 'response'
  }

  return undefined
}

/** Whether the chat bar stays mounted for this render.
 *
 *  A loader is not a reason to unmount the composer. It used to hide during
 *  every cold load, so switching A→B dropped the input (draft, attachments,
 *  caret, focus), the docked bar vanished, and it popped back in once B
 *  resumed — the chat-switch flicker in HADESK-620. The transient-list-refresh
 *  case (#117375) is the same bug at a smaller scale: once the surface had
 *  rendered its composer, a loader frame must not unmount it.
 *
 *  The composer stays docked through chat switches and only the states with no
 *  live runtime to send to (exhausted resume, spectator watch window) hide it. */
export function composerStaysMounted({ hideComposer }: { hideComposer: boolean }): boolean {
  return !hideComposer
}

export function routedSessionIsLoading({
  activeSessionId,
  knownHistory,
  messagesEmpty,
  resumeExhausted,
  routeSessionMismatch,
  routedSessionView
}: {
  activeSessionId: string | null
  knownHistory: boolean
  messagesEmpty: boolean
  resumeExhausted: boolean
  routeSessionMismatch: boolean
  routedSessionView: boolean
}): boolean {
  if (resumeExhausted || !routedSessionView) {
    return false
  }

  if (routeSessionMismatch) {
    return true
  }

  if (!messagesEmpty) {
    return false
  }

  // Brand-new routed drafts are empty on purpose. A session the list already
  // knows has history must keep the loader up until a display-authoritative
  // transcript arrives — including the unproven warm-cache hold, where the
  // runtime is bound but messages are still suppressed.
  return !activeSessionId || knownHistory
}
