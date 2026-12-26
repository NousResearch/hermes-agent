import type { ClientSessionState } from '@/app/types'

/**
 * Give this send's optimistic bubble the row the gateway stored it as, and that row's logical uid:
 * the row id moves when compaction rewrites the turn, the uid does not.
 */
export function bindSubmittedRow(
  state: ClientSessionState,
  optimisticId: string,
  rowId: number,
  uid: null | string | undefined
): ClientSessionState {
  const bubble = state.messages.find(message => message.id === optimisticId && message.role === 'user')
  const messageUid = uid || bubble?.messageUid

  if (!bubble || (bubble.rowId === rowId && bubble.messageUid === messageUid)) {
    return state
  }

  const bound = { ...bubble, rowId, ...(messageUid ? { messageUid } : {}) }

  return { ...state, messages: state.messages.map(message => (message === bubble ? bound : message)) }
}
