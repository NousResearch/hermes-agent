/**
 * A message sent from this window is drawn at once, but another client's turn can start before it: both
 * sent at the same moment, or this window missed that turn and its events are read back after the send.
 * The owner stores the turns in the order they start, so that turn belongs above the waiting message.
 */

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage, GatewayEventPayload } from '@/lib/chat-messages'
import { executionAdmission, type ExecutionStampedEvent } from '@/lib/execution-authority'
import { soloAdmissionInput } from '@/store/admitted-submissions'
import { sentSubmissionWaits, submissionIsStaging } from '@/store/sent-submissions'

/** Where the run of rows at the end of the transcript that *waits* accepts begins. */
function trailingRunStart(messages: readonly ChatMessage[], waits: (message: ChatMessage) => boolean): number {
  let start = messages.length

  while (start > 0 && waits(messages[start - 1])) {
    start -= 1
  }

  return start
}

/** The rows still waiting when another client's turn (*submissionId*) starts. */
export function sendsWaitingBehind(
  state: ClientSessionState | undefined,
  submissionId: string,
  event: ExecutionStampedEvent,
  payload?: GatewayEventPayload
): string[] {
  const starting = submissionId || soloAdmissionInput(executionAdmission(event))

  // A batch start names only its first send, so a waiting send may be one of the others.
  if (!state || !starting || payload?.user_prompt_batch === true) {
    return []
  }

  const awaitingStart = state.awaitingResponse && !state.turnLive

  const waits = ({ id, role, submissionId: sent }: ChatMessage) =>
    role === 'user' &&
    Boolean(sent) &&
    sent !== starting &&
    sentSubmissionWaits(sent!) &&
    (awaitingStart || submissionIsStaging(sent!) || Boolean(state.waitingSendIds?.includes(id)))

  const start = trailingRunStart(state.messages, message => message.role === 'system' || waits(message))

  return state.messages
    .slice(start)
    .filter(waits)
    .map(message => message.id)
}

export function awaitsLocalStart(state: ClientSessionState): boolean {
  return state.awaitingResponse && !state.turnLive && !state.waitingSendIds?.length
}

/** Run a stream event's update on the transcript above the waiting messages, then put them back last. */
export function updateAboveWaitingSends<State extends Pick<ClientSessionState, 'messages' | 'waitingSendIds'>>(
  state: State,
  updater: (state: State) => State
): State {
  const waiting = state.waitingSendIds

  if (!waiting?.length) {
    return updater(state)
  }

  const waits = (message: ChatMessage) => waiting.includes(message.id)
  const start = trailingRunStart(state.messages, message => message.role === 'system' || waits(message))
  const tail = state.messages.slice(start)
  const below = tail.filter(waits)

  if (!below.length) {
    return updater(state)
  }

  const above = {
    ...state,
    messages: [...state.messages.slice(0, start), ...tail.filter(message => !waits(message))]
  }

  const next = updater(above)

  if (next === above) {
    return state
  }

  return {
    ...next,
    messages:
      next.messages === above.messages && below.length === tail.length ? state.messages : [...next.messages, ...below]
  }
}
