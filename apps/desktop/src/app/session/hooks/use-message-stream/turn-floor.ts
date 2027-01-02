import type { ClientSessionState, TurnFloor } from '@/app/types'
import { type ChatMessage, heldSubmissionIds, isLocalSystemNotice } from '@/lib/chat-messages'

import { transcriptRowIds } from '../use-session-actions/pending-turn-identity'

const storedRows = (message: ChatMessage) => {
  const final = message.persistedTurn?.final_assistant_row_id

  return typeof final === 'number' ? [...transcriptRowIds(message), final] : transcriptRowIds(message)
}

function identities(message: ChatMessage): string[] {
  const uids = [message.messageUid, ...message.parts.map(part => part.sourceMessageUid)]

  return [
    ...storedRows(message).map(row => `row:${row}`),
    ...uids.flatMap(uid => (uid ? [`uid:${uid}`] : [])),
    ...heldSubmissionIds(message).map(id => `send:${id}`)
  ]
}

const unstored = (message: ChatMessage) => !isLocalSystemNotice(message) && !storedRows(message).length

function locate(messages: readonly ChatMessage[], { id, known }: TurnFloor): number {
  const exact = id === undefined ? -1 : messages.findIndex(message => message.id === id)

  if (exact >= 0 || !known.length) {
    return exact
  }

  return messages.findLastIndex(message => identities(message).some(key => known.includes(key)))
}

/** Where the turn begins. Once a re-read leaves the last row before it unrecognisable, only the unstored
 *  rows at the end surely belong to this turn. */
function startAfter(messages: readonly ChatMessage[], floor: TurnFloor): number {
  const at = locate(messages, floor)

  if (at >= 0) {
    return at + 1
  }

  const earlier = new Set(floor.earlier)
  let start = messages.length

  while (start > 0 && !storedRows(messages[start - 1]).length && !earlier.has(messages[start - 1].id)) {
    start -= 1
  }

  return start
}

export function turnFloorOf(
  state: ClientSessionState,
  started: readonly ChatMessage[],
  submissionId: string,
  matched: boolean
): null | TurnFloor {
  const promptless = started.length === state.messages.length && !(submissionId && matched)

  if (!state.waitingSendIds?.length || !promptless) {
    return null
  }

  // Identities only: a cold chat releases its transcript but keeps the rest of its state.
  const last = started.findLast(message => !isLocalSystemNotice(message))

  return {
    earlier: started.filter(unstored).map(message => message.id),
    id: last?.id,
    known: last ? identities(last) : []
  }
}

/** The last row before a turn that started above waiting sends with no prompt of its own, else -1. */
export function turnFloor({ messages, turnFloorMark }: ClientSessionState): number {
  return turnFloorMark ? startAfter(messages, turnFloorMark) - 1 : -1
}

export function withinTurn(state: ClientSessionState, update: (messages: ChatMessage[]) => ChatMessage[]) {
  if (!state.turnFloorMark) {
    return update(state.messages)
  }

  const from = startAfter(state.messages, state.turnFloorMark)

  return [...state.messages.slice(0, from), ...update(state.messages.slice(from))]
}

export function refusedTurn(state: ClientSessionState, refuse: (messages: ChatMessage[]) => ChatMessage[]) {
  return state.turnFloorMark
    ? withinTurn(state, turn => refuse(turn).filter(row => row.role !== 'assistant'))
    : refuse(state.messages)
}
