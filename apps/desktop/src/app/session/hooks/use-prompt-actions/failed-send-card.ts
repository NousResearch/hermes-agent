import type { ChatMessage } from '@/lib/chat-messages'

import type { ClientSessionState } from '../../../types'

import { inlineErrorMessage, ownershipErrorSurface } from './utils'

/** A refused send answered in the thread: the error card after the user's bubble, the turn idle. */
export function withFailedSendCard(state: ClientSessionState, err: unknown, fallback: string): ClientSessionState {
  const occurredAt = Date.now() / 1000

  const card: ChatMessage = {
    id: `assistant-error-${Date.now()}`,
    role: 'assistant',
    localOnly: true,
    parts: [],
    error: inlineErrorMessage(err, fallback) || fallback,
    ...ownershipErrorSurface(err),
    branchGroupId: state.pendingBranchGroup ?? undefined,
    completedAt: occurredAt,
    timestamp: occurredAt
  }

  return {
    ...state,
    messages: [...state.messages, card],
    busy: false,
    awaitingResponse: false,
    pendingBranchGroup: null,
    sawAssistantPayload: true,
    // The failed submit's clock seed dies with the turn it never got.
    turnStartedAt: null
  }
}
