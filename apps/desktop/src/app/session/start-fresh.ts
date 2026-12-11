import type { ClientSessionState } from '@/app/types'
import { textPart } from '@/lib/chat-messages'
import { clearComposerAttachments, clearSessionDraft, setComposerDraft } from '@/store/composer'

export const START_FRESH_NOTICE = 'Started a fresh conversation here.'

export interface StartFreshReceipt {
  session_id: string
  operation: string
  preserve_place: boolean
  revision: number
  target_session_id: string
}

type UpdateState = (
  id: string,
  update: (state: ClientSessionState) => ClientSessionState,
  storedSessionId?: string
) => ClientSessionState

/** One projection for the event and RPC receipt. Replayed receipts cannot erase a newer turn. */
export function applyStartFreshReceipt(
  sessionId: string,
  receipt: StartFreshReceipt,
  update: UpdateState,
  foreground: boolean
): boolean {
  if (
    receipt.session_id !== sessionId ||
    receipt.operation !== 'reset' ||
    receipt.preserve_place !== true ||
    !Number.isSafeInteger(receipt.revision) ||
    typeof receipt.target_session_id !== 'string' ||
    !receipt.target_session_id.trim()
  ) {
    return false
  }
  let applied = false
  let storedId: string | null = null
  update(sessionId, state => {
    if (
      (state.startFreshRevision ?? -1) >= receipt.revision ||
      (state.revision ?? -1) > receipt.revision ||
      state.busy ||
      state.awaitingResponse
    ) {
      return state
    }
    applied = true
    storedId = state.storedSessionId
    return {
      ...state,
      revision: receipt.revision,
      startFreshRevision: receipt.revision,
      transcriptAuthorityEpoch: (state.transcriptAuthorityEpoch ?? 0) + 1,
      transcriptProvenance: undefined,
      messages: [
        {
          id: `fresh-${receipt.revision}`,
          role: 'system',
          parts: [textPart(START_FRESH_NOTICE)],
          createdAt: Date.now()
        }
      ],
      usage: null,
      streamId: null,
      sawAssistantPayload: false,
      adoptedRunningTurn: false,
      pendingBranchGroup: null,
      interrupted: false,
      interimBoundaryPending: false,
      needsInput: false,
      heartbeatSettledStreamId: null,
      turnEndReportsOwed: [],
      streamTurnId: null,
      turnAdmissionId: null,
      turnAnchorId: null,
      turnStartedAt: null,
      turnLive: false
    }
  })
  if (applied) {
    clearSessionDraft(storedId ?? sessionId)
    if (foreground) {
      setComposerDraft('')
      clearComposerAttachments()
    }
  }
  return applied
}
