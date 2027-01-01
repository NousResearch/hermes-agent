/**
 * A message sent from this window is drawn at once, but another client's turn can start before it: both
 * sent at the same moment, or this window missed that turn and its events are read back after the send.
 * The owner stores the turns in the order they start, so that turn belongs above the waiting message.
 */

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages'
import { sentSubmissionWaits } from '@/store/sent-submissions'

/** Where the run of rows at the end of the transcript that *waits* accepts begins. */
function trailingRunStart(messages: readonly ChatMessage[], waits: (message: ChatMessage) => boolean): number {
  let start = messages.length

  while (start > 0 && waits(messages[start - 1])) {
    start -= 1
  }

  return start
}

/** The rows still waiting when another client's turn (*submissionId*) starts. */
export function sendsWaitingBehind(state: ClientSessionState | undefined, submissionId: string): string[] {
  if (!state || !submissionId) {
    return []
  }

  const awaitingStart = state.awaitingResponse && !state.turnLive

  const start = trailingRunStart(
    state.messages,
    ({ id, role, submissionId: sent }) =>
      role === 'user' &&
      Boolean(sent) &&
      sent !== submissionId &&
      sentSubmissionWaits(sent!) &&
      (awaitingStart || Boolean(state.waitingSendIds?.includes(id)))
  )

  return state.messages.slice(start).map(message => message.id)
}

/** Run a stream event's update on the transcript above the waiting messages, then put them back last. */
export function updateAboveWaitingSends(
  state: ClientSessionState,
  updater: (state: ClientSessionState) => ClientSessionState
): ClientSessionState {
  const waiting = state.waitingSendIds
  const start = waiting?.length ? trailingRunStart(state.messages, message => waiting.includes(message.id)) : -1

  if (start < 0 || start === state.messages.length) {
    return updater(state)
  }

  const above = { ...state, messages: state.messages.slice(0, start) }
  const next = updater(above)

  if (next === above) {
    return state
  }

  return {
    ...next,
    messages: next.messages === above.messages ? state.messages : [...next.messages, ...state.messages.slice(start)]
  }
}
