import { fetchStoredTranscriptAcrossBackends, getOlderSessionMessages, type ProfileScope } from '@/hermes'
import { type ChatMessage, heldSubmissionIds, toChatMessages } from '@/lib/chat-messages'
import {
  type InFlightRecoveryResult,
  type JournalFallbackAnchors,
  journalFallbackAnchors,
  recoverInFlightTurnJournal
} from '@/lib/inflight-turn-journal'
import { setMessages } from '@/store/session'
import { tailStateFromPage, type TranscriptTailState } from '@/store/transcript-tail'
import type { SessionMessagesResponse } from '@/types/hermes'

import { chatMessageArraysEquivalent } from './message-equivalence'
import { missingSourceHistory, reconcileAuthoritativeMessages } from './resume-reconcile'

const FALLBACK_OLDER_PAGE_LIMIT = 4

/** A history read without rows cannot replace a conversation already on screen. */
export function shouldPaintSnapshot(current: ChatMessage[], snapshot: ChatMessage[], source: SessionMessagesResponse) {
  return snapshot.length > 0 && !missingSourceHistory(current, source.messages) && !chatMessageArraysEquivalent(current, snapshot)
}

function olderPageMatchesJournalAnchors(older: ChatMessage[], anchors: JournalFallbackAnchors): boolean {
  if (anchors.submissionIds.size > 0) {
    return older.some(
      message =>
        message.role === 'user' && heldSubmissionIds(message).some(id => anchors.submissionIds.has(id))
    )
  }

  return older.some(
    message =>
      message.role === 'assistant' &&
      message.parts.some(part => {
        if (part.type !== 'tool-call' || !part.toolCallId || !anchors.toolCalls.has(part.toolCallId)) {
          return false
        }

        const expectedName = anchors.toolCalls.get(part.toolCallId) ?? ''

        return !expectedName || !part.toolName || part.toolName === expectedName
      })
  )
}

/** Resume-failed REST fallback: no owner pending list or turn_started_at is
 *  available, so verify an unmatched, rowId-less journal submission against a
 *  bounded older-page walk before letting crash recovery append its prompt.
 *  When the bounded search cannot confirm presence or absence (e.g., >600
 *  prompt-free rows or a read error), keep the journal intact without
 *  appending the ambiguous prompt. */
export async function recoverFallbackInFlightTurn(
  storedSessionId: string,
  scope: ProfileScope,
  fallbackPage: Pick<SessionMessagesResponse, 'messages' | 'pagination'>,
  reconciledMessages: ChatMessage[],
  isCurrent: () => boolean,
  currentMessages: () => ChatMessage[]
): Promise<InFlightRecoveryResult> {
  const anchors = journalFallbackAnchors(storedSessionId, reconciledMessages)
  let promptPredatesPage = false

  if ((anchors.submissionIds.size > 0 || anchors.toolCalls.size > 0) && fallbackPage.pagination?.has_more) {
    let state: TranscriptTailState | undefined = tailStateFromPage(fallbackPage)

    for (let page = 0; page < FALLBACK_OLDER_PAGE_LIMIT && state?.possiblyTruncated; page += 1) {
      const usedCursor = Boolean(state.nextCursor)
      let raw: SessionMessagesResponse

      try {
        raw = state.nextCursor
          ? await getOlderSessionMessages(storedSessionId, scope, state.nextOffset, undefined, state.nextCursor)
          : await getOlderSessionMessages(storedSessionId, scope, state.nextOffset)
      } catch {
        return {
          applied: false,
          caughtUp: false,
          messages: isCurrent() ? reconciledMessages : currentMessages(),
          streamId: null,
          turnStartedAt: null
        }
      }

      if (!isCurrent()) {
        return { applied: false, caughtUp: false, messages: currentMessages(), streamId: null, turnStartedAt: null }
      }

      state = tailStateFromPage(raw, undefined, usedCursor ? state.nextOffset : undefined)

      if (olderPageMatchesJournalAnchors(toChatMessages(raw.messages), anchors)) {
        promptPredatesPage = true

        break
      }
    }

    // Confirm absence only when pagination is genuinely exhausted (not merely
    // on an unmatched user row that may be a mid-turn steer, nor on a page that
    // hydrated to zero display rows while `has_more` stays true).
    if (!promptPredatesPage && state?.possiblyTruncated) {
      return {
        applied: false,
        caughtUp: false,
        messages: isCurrent() ? reconciledMessages : currentMessages(),
        streamId: null,
        turnStartedAt: null
      }
    }
  }

  if (!isCurrent()) {
    return { applied: false, caughtUp: false, messages: currentMessages(), streamId: null, turnStartedAt: null }
  }

  return recoverInFlightTurnJournal(storedSessionId, reconciledMessages, { promptPredatesPage })
}

/** Guarded paint for `useSessionActions.resumeSession`'s REST fallback. */
export function paintFallbackRecovery(
  isCurrent: () => boolean,
  source: SessionMessagesResponse,
  recovered: InFlightRecoveryResult,
  currentMessages: () => ChatMessage[],
  setMessages: (messages: ChatMessage[]) => void
): boolean {
  if (!isCurrent()) {
    return false
  }

  if (shouldPaintSnapshot(currentMessages(), recovered.messages, source)) {
    setMessages(recovered.messages)
  }

  return true
}

/** No backend is known to own the chat: paint its history read-only from whichever registered backend has it. */
export async function paintStoredTranscriptFromAnyBackend(
  storedSessionId: string,
  isCurrent: () => boolean,
  shownMessages: () => ChatMessage[]
): Promise<boolean> {
  const stored = await fetchStoredTranscriptAcrossBackends(storedSessionId).catch(() => null)

  if (!isCurrent() || !stored?.messages.length) {
    return false
  }

  setMessages(reconcileAuthoritativeMessages(stored.messages, shownMessages()))

  return true
}
