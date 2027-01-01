/**
 * How a resume snapshot is reconciled with the transcript already on screen.
 *
 * A reconnect re-resumes the open chat. The backend cuts that snapshot when it
 * answers, but the new socket is already attached, so the turn's
 * `message.complete` can reach the renderer first. Everything the resume
 * computes from (its in-flight projection, a REST page read before the reply
 * was stored) then predates the settled reply, and reconciling it over the
 * live transcript rewound the reply to the partial text the snapshot caught,
 * often just its first chunk. The live transcript is the newer truth for that
 * session, so the resume keeps it; durable row identity arrives with the next
 * transcript refresh.
 */

import {
  type ChatMessage,
  keepNoticesOfUnchangedTurns,
  rearmRunningToolTail,
  toChatMessages
} from '@/lib/chat-messages'
import type { SessionMessage, SessionMessagesResponse, SessionResumeResult } from '@/types/hermes'

import { reconcilePersistedLiveTurn } from './persisted-live-turn'
import { isEmptyAuthoritativeSnapshot } from './resume-barrier-reread'
import { turnSettledSince } from './settled-turns'
import {
  appendLiveSessionProjection,
  chatMessageArraysEquivalent,
  dedupeInflightUserAgainstTranscript,
  overlayConcurrentMessageChanges,
  preserveLocalPendingTurnMessages,
  reconcileDurableHistory,
  removeRepresentedLocalLiveProjection
} from './utils'

/**
 * Whether a re-resume of the chat on screen must keep the live transcript: a
 * turn of the resumed runtime settled on screen after the resume started
 * (`startedAtS`, seconds). A cold open has no live transcript of its own to
 * keep, and a settle the unbound view never painted leaves it nothing newer.
 */
export function liveTurnSettledDuringResume(
  resumed: Pick<SessionResumeResult, 'session_id'>,
  startedAtS: number,
  sameSession: boolean
): boolean {
  return sameSession && turnSettledSince(resumed.session_id, startedAtS * 1000)
}

/** Only rows supplied by the owner count. Reconciliation can retain a live
 * tail with receipt row IDs even when both history reads were empty. */
export function missingSourceHistory(
  painted: ChatMessage[] | null,
  page: SessionMessage[] | undefined,
  snapshot?: SessionMessage[]
): boolean {
  return Boolean(painted?.length && !page?.length && !snapshot?.length)
}

/** A live projection, journal tail or pending local row can be nonempty even
 * when history was lost. Retry instead of replacing a painted conversation. */
export function needsHistoryRetry({
  painted,
  resumed,
  page,
  listed,
  preferred
}: {
  painted: ChatMessage[] | null
  resumed: SessionResumeResult
  page?: SessionMessage[]
  listed: boolean
  preferred: ChatMessage[]
}): boolean {
  if (missingSourceHistory(painted, page, resumed.messages)) {
    return true
  }

  return !preferred.length && (listed || resumed.message_count > 0 || Boolean(page?.length))
}

/** `drawn` is the transcript as the window showed it, when `previousMessages` lacks rows of it: command and review
 *  lines are placed by it. */
export function reconcileAuthoritativeChatMessages(
  authoritativeMessages: ChatMessage[],
  previousMessages: ChatMessage[],
  liveProjection?: Pick<SessionResumeResult, 'inflight' | 'queued' | 'session_id' | 'turn_started_at'>,
  sourceRows?: SessionMessage[],
  drawn = previousMessages
): ChatMessage[] {
  if (liveProjection && sourceRows) {
    const reconciled = reconcilePersistedLiveTurn(authoritativeMessages, previousMessages, sourceRows, liveProjection)

    if (reconciled) {
      return keepNoticesOfUnchangedTurns(reconciled, drawn)
    }
  }

  const durable = reconcileDurableHistory(
    liveProjection ? appendLiveSessionProjection(authoritativeMessages, liveProjection) : authoritativeMessages,
    previousMessages
  )

  return keepNoticesOfUnchangedTurns(durable, drawn)
}

export function reconcileAuthoritativeMessages(
  authoritativeMessages: SessionResumeResult['messages'],
  previousMessages: ChatMessage[],
  liveProjection?: Pick<SessionResumeResult, 'inflight' | 'queued' | 'session_id'>
): ChatMessage[] {
  return reconcileAuthoritativeChatMessages(
    toChatMessages(authoritativeMessages),
    previousMessages,
    liveProjection,
    authoritativeMessages
  )
}

interface ResumeTranscriptChoice {
  authoritativeSnapshot?: boolean
  currentMessages: ChatMessage[]
  localSnapshot: ChatMessage[]
  prefetchApplied: boolean
  prefetchMatchesResumedSession: boolean
  prefetchedResult: SessionMessagesResponse | null
  prefetchedTranscriptMessages: ChatMessage[] | null
  resumeStartMessages: ChatMessage[]
  resumeStartedAt: number
  resumed: SessionResumeResult
  resumedSameSelectedSession: boolean
  snapshotBaseline: ChatMessage[]
}

/** Select the authoritative history for a cold resume before publishing runtime changes. */
export function selectResumeTranscript({
  authoritativeSnapshot,
  currentMessages,
  localSnapshot,
  prefetchApplied,
  prefetchMatchesResumedSession,
  prefetchedResult,
  prefetchedTranscriptMessages,
  resumeStartMessages,
  resumeStartedAt,
  resumed,
  resumedSameSelectedSession,
  snapshotBaseline
}: ResumeTranscriptChoice): ChatMessage[] {
  const hasLiveProjection = Boolean(resumed.inflight || resumed.queued)

  // A reply the live stream settled during the RPC is newer than this snapshot.
  if (
    isEmptyAuthoritativeSnapshot(authoritativeSnapshot, prefetchApplied, resumed.messages.length) ||
    liveTurnSettledDuringResume(resumed, resumeStartedAt, resumedSameSelectedSession)
  ) {
    return currentMessages
  }

  if (prefetchApplied && prefetchMatchesResumedSession) {
    if (hasLiveProjection && prefetchedTranscriptMessages) {
      const runtimeMessages = toChatMessages(resumed.messages)
      const previousMessages = removeRepresentedLocalLiveProjection(currentMessages, resumed)

      // Omitted-messages resumes stay safe here: `resumed.messages`
      // is empty, so `runtimeMessages` has no anchor and the dedupe
      // helper returns the projection unchanged, while the REST
      // prefetch below remains the authoritative transcript — the
      // same "graft, don't rebuild" outcome the pre-restructure
      // messages_omitted branch produced.
      const liveProjection = dedupeInflightUserAgainstTranscript(prefetchedTranscriptMessages, runtimeMessages, resumed)

      const resumedMessages = reconcileAuthoritativeChatMessages(
        prefetchedTranscriptMessages,
        previousMessages,
        liveProjection,
        prefetchedResult?.messages,
        currentMessages
      )

      const withConcurrentChanges = overlayConcurrentMessageChanges(resumedMessages, snapshotBaseline, currentMessages)

      return chatMessageArraysEquivalent(currentMessages, withConcurrentChanges)
        ? currentMessages
        : withConcurrentChanges
    }

    if (!hasLiveProjection) {
      return overlayConcurrentMessageChanges(localSnapshot, snapshotBaseline, currentMessages)
    }
  }

  const previousMessages = resumedSameSelectedSession
    ? preserveLocalPendingTurnMessages(currentMessages, resumeStartMessages)
    : currentMessages

  const resumedMessages = reconcileAuthoritativeMessages(resumed.messages, previousMessages, resumed)

  return chatMessageArraysEquivalent(currentMessages, resumedMessages) ? currentMessages : resumedMessages
}

/** Session-state patch for a restored blocking prompt row; the first non-null projection is used. */
export function livePromptStreamId(
  ...projections: ({ streamId: string } | null)[]
): { awaitingResponse: false; sawAssistantPayload: true; streamId: string } | Record<string, never> {
  const live = projections.find(Boolean)

  return live ? { awaitingResponse: false, sawAssistantPayload: true, streamId: live.streamId } : {}
}

/**
 * What a resumed chat shows: the first pending-prompt projection that applies,
 * else the stored transcript, and on a running session its last unanswered
 * tool call re-armed. A projection only, like the clarify row: the durable
 * tail cache keeps stored truth.
 */
export function resumedViewMessages(
  stored: ChatMessage[],
  running: boolean,
  projections: ({ messages: ChatMessage[] } | null)[]
): ChatMessage[] {
  const settled = projections.find(Boolean)?.messages ?? stored

  return running ? rearmRunningToolTail(settled) : settled
}

/**
 * The row a resumed running turn's next deltas extend: the first target
 * the resumed transcript holds, else the backend projection's live row
 * (`assistant-stream-<runtime id>`). A cold resume (window reload, app restart)
 * has no stream target of its own, and keeping that empty one made the next
 * delta open a second bubble beside the row the resume had just restored, so
 * the reply split in two and its final text drew twice until the next refresh.
 */
export function resumedStreamTarget(
  messages: ChatMessage[],
  runtimeId: string,
  targets: (null | { streamId: null | string })[]
): null | string {
  const candidates = targets.map(target => target?.streamId)
  const ids = new Set(messages.map(message => message.id))
  // A sealed or finished projection row belongs to an earlier part of the chat.
  const projected = messages.findLast(message => message.id === `assistant-stream-${runtimeId}` && message.pending)

  return candidates.find(id => id && ids.has(id)) ?? projected?.id ?? candidates.find(Boolean) ?? null
}
