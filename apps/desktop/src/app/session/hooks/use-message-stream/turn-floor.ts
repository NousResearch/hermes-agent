import type { ClientSessionState } from '@/app/types'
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

function locate(messages: readonly ChatMessage[], row: ChatMessage): number {
  const exact = messages.findIndex(message => message.id === row.id)

  if (exact >= 0) {
    return exact
  }

  const known = new Set(identities(row))

  return known.size ? messages.findLastIndex(message => identities(message).some(key => known.has(key))) : -1
}

/** Where the turn begins. Once a re-read leaves the last row before it unrecognisable, only the unstored
 *  rows at the end surely belong to this turn. */
function startAfter(messages: readonly ChatMessage[], before: readonly ChatMessage[]): number {
  const last = before.findLast(message => !isLocalSystemNotice(message))
  const at = last ? locate(messages, last) : -1

  if (at >= 0) {
    return at + 1
  }

  const earlier = new Set(before.filter(message => !isLocalSystemNotice(message)).map(message => message.id))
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
): null | readonly ChatMessage[] {
  const promptless = started.length === state.messages.length && !(submissionId && matched)

  return state.waitingSendIds?.length && promptless ? started : null
}

/** The last row before a turn that started above waiting sends with no prompt of its own, else -1. */
export function turnFloor({ messages, rowsBeforeTurn }: ClientSessionState): number {
  return rowsBeforeTurn ? startAfter(messages, rowsBeforeTurn) - 1 : -1
}

export function withinTurn(state: ClientSessionState, update: (messages: ChatMessage[]) => ChatMessage[]) {
  if (!state.rowsBeforeTurn) {
    return update(state.messages)
  }

  const from = startAfter(state.messages, state.rowsBeforeTurn)

  return [...state.messages.slice(0, from), ...update(state.messages.slice(from))]
}

export function refusedTurn(state: ClientSessionState, refuse: (messages: ChatMessage[]) => ChatMessage[]) {
  return state.rowsBeforeTurn
    ? withinTurn(state, turn => refuse(turn).filter(row => row.role !== 'assistant'))
    : refuse(state.messages)
}
