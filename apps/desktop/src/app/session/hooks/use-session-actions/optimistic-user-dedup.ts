import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import { type ChatMessage, chatMessageText, heldSubmissionIds, sameAttachmentTurn } from '@/lib/chat-messages'
import { withoutPageTruncatedCoveredPrefix } from '@/lib/chat-messages/coverage'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

import { conflictingTranscriptIdentity } from './pending-turn-identity'

/**
 * A live-turn row — the gateway's text-only `inflight` projection, a
 * still-streaming local bubble, or an interim row sealed inside the running
 * turn — as opposed to a committed transcript row.
 */
export function isLiveTailRow(message: ChatMessage): boolean {
  return message.pending === true || isLiveTailReplyId(message.id) || message.interim === true
}

/** A backfill graft may carry local rows verbatim. They are not acknowledgments:
 * let pending-turn reconciliation decide whether to preserve or replace them. */
export function withoutCarriedLocalTurnRows(next: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  const carried = new Set(
    previous.filter(
      (message, index) =>
        (message.role === 'user' && message.id.startsWith('user-')) ||
        (message.role === 'assistant' &&
          (message.pending === true ||
            message.id.startsWith('assistant-stream-') ||
            (index === previous.length - 1 &&
              message.rowId === undefined &&
              // Stored rows rendered without a row id keep their generated
              // timestamp-index-role id; they are server rows, not local.
              !/^\d+-\d+-assistant$/.test(message.id) &&
              !message.hidden &&
              !message.interim &&
              chatMessageText(message).trim() !== '')))
    )
  )

  // A page that brings no row the cached window lacks only re-laid the same
  // rows (an unchanged refresh); the carried rows are still its whole tail,
  // so stripping them would erase the only copy the reconciliation can match.
  const previousIds = new Set(previous.map(message => message.id))

  if (!next.some(message => !previousIds.has(message.id))) {
    return next
  }

  const authoritative = next.filter(message => !carried.has(message))

  return authoritative.length === next.length ? next : authoritative
}

export function isGatewaySystemMarker(message: ChatMessage): boolean {
  return message.role === 'user' && chatMessageText(message).trimStart().startsWith('[System:')
}

export function isPromptMessage(message: ChatMessage): boolean {
  return message.role === 'user' && !isGatewaySystemMarker(message)
}

/** A prompt row that is not one of the gateway's `inflight`/`queued` projections. */
export const isCommittedPrompt = (message: ChatMessage): boolean =>
  isPromptMessage(message) && !message.id.startsWith('user-inflight-') && !message.id.startsWith('user-queued-')

/** The live prompt's rows under `id`, without a system notice (a delivered result's prompt)
 *  whose stored twin this turn already wrote: the prompt-run checks see user rows only. */
export function unstoredLiveRows(messages: ChatMessage[], live: ChatMessage[], turnStartedAt: unknown, id: string) {
  const { latestPromptIndex } = latestPromptRunOf(messages, turnStartedAt)

  const stored = messages
    .slice(latestPromptIndex + 1)
    .filter(
      message =>
        message.role === 'system' &&
        (typeof turnStartedAt !== 'number' || (message.timestamp ?? -Infinity) >= turnStartedAt)
    )

  return live
    .filter(
      row =>
        row.role !== 'system' ||
        !stored.some(
          message => message.asyncResult === row.asyncResult && chatMessageText(message) === chatMessageText(row)
        )
    )
    .map(row => ({ ...row, id }))
}

/** Collect the latest turn's contiguous prompt run, excluding `[System:`
 *  gateway notices and skipping live-tail assistant rows. When a committed
 *  assistant reply between `latestPromptIndex` and a later `[System:` marker
 *  predates `turnStartedAt`, that prompt belongs to an earlier completed turn
 *  and the run stays empty. */
export function latestPromptRunOf(
  messages: ChatMessage[],
  turnStartedAt?: unknown
): {
  latestPromptIndex: number
  latestPromptRun: ChatMessage[]
} {
  const latestPromptIndex = messages.findLastIndex(isPromptMessage)
  const latestMarkerIndex = messages.findLastIndex(isGatewaySystemMarker)
  const latestPromptRun: ChatMessage[] = []

  if (
    latestPromptIndex >= 0 &&
    latestMarkerIndex > latestPromptIndex &&
    typeof turnStartedAt === 'number' &&
    messages.some(
      (candidate, index) =>
        index > latestPromptIndex &&
        index < latestMarkerIndex &&
        candidate.role === 'assistant' &&
        !isLiveTailRow(candidate) &&
        typeof candidate.timestamp === 'number' &&
        candidate.timestamp < turnStartedAt
    )
  ) {
    return { latestPromptIndex, latestPromptRun }
  }

  for (let index = latestPromptIndex; index >= 0; index -= 1) {
    const candidate = messages[index]

    if (isPromptMessage(candidate)) {
      latestPromptRun.unshift(candidate)

      continue
    }

    if (isGatewaySystemMarker(candidate) || (candidate.role === 'assistant' && isLiveTailRow(candidate))) {
      continue
    }

    break
  }

  return { latestPromptIndex, latestPromptRun }
}

/**
 * The contiguous RUN of optimistic `user-*` rows that belong to the live turn.
 *
 * A mid-turn redirect inserts its correction as a second optimistic user row
 * directly before the live reply, so one turn can own a contiguous run of them.
 * Preserving only the newest keeps the correction and drops the prompt that
 * started the turn. Widen to the run — but only the contiguous one: any `user-*`
 * row separated by a committed assistant reply is stale post-compression
 * history, which is what the newest-only rule exists to discard. A live-tail
 * assistant row between the prompt and its correction (#73793) is still the same
 * turn's run; only a committed reply ends it.
 */
export function liveOptimisticUserRun(
  previousMessages: ChatMessage[],
  acknowledgedLocalIndex: number
): Set<ChatMessage> {
  const newestOptimisticUser = [...previousMessages]
    .reverse()
    .find(message => message.role === 'user' && message.id.startsWith('user-'))

  const liveOptimisticUsers = new Set<ChatMessage>()

  if (!newestOptimisticUser) {
    return liveOptimisticUsers
  }

  for (let index = previousMessages.indexOf(newestOptimisticUser); index > acknowledgedLocalIndex; index -= 1) {
    const candidate = previousMessages[index]

    if (candidate.role === 'user' && candidate.id.startsWith('user-')) {
      liveOptimisticUsers.add(candidate)

      continue
    }

    if (candidate.role === 'assistant' && isLiveTailRow(candidate)) {
      continue
    }

    break
  }

  return liveOptimisticUsers
}

/**
 * The retained safety-refused prompts in a committed transcript. A refused
 * prompt hydrates as a greyed `system` content_refused row (NOTICE_DISPLAY_KINDS)
 * carrying the user's own text, never a `user` row.
 */
export function refusedPromptCounterparts(messages: ChatMessage[]): ChatMessage[] {
  return messages.filter(message => message.role === 'system' && message.contentRefused)
}

/**
 * Whether an optimistic `user-*` prompt is already represented in the committed
 * window and should be dropped rather than re-appended as unsent input:
 *
 *  • it is not part of the live contiguous optimistic run (stale
 *    post-compression history), or
 *  • its stored counterpart is the greyed content_refused row (same prompt
 *    text). The acknowledged-user match can't see that row — it scans `user`
 *    rows, and a canonical submit can leave the optimistic prompt without a
 *    rowId — so without this the twin is re-appended beside the greyed block on
 *    warm resume.
 */
export function optimisticUserAlreadyRepresented(
  message: ChatMessage,
  liveOptimisticUsers: Set<ChatMessage>,
  refusedCounterparts: ChatMessage[]
): boolean {
  if (!liveOptimisticUsers.has(message)) {
    return true
  }

  return refusedCounterparts.some(
    refused =>
      textWithoutReferenceLines(chatMessageText(refused)) === textWithoutReferenceLines(chatMessageText(message))
  )
}

/**
 * Whether a committed user row already represents an optimistic `user-*` prompt.
 * #122079: the tolerant text/attachment arms stay inside the identity gate so a
 * rowId-bearing optimistic row is never swallowed by a committed row it provably
 * is not; matching `submissionId` pairs the same send even when stored text differs.
 */
export function optimisticUserMatchesCommitted(message: ChatMessage, candidate: ChatMessage): boolean {
  const stored = heldSubmissionIds(candidate)

  // Both name their send: equal words typed twice are two messages.
  if (message.submissionId && stored.length) {
    return stored.includes(message.submissionId)
  }

  return (
    !conflictingTranscriptIdentity(message, candidate) &&
    (stored.some(id => message.id === `user-${id}`) ||
      textWithoutReferenceLines(chatMessageText(candidate)) === textWithoutReferenceLines(chatMessageText(message)) ||
      sameAttachmentTurn(candidate, message))
  )
}

function isOptimisticUserMessage(message: ChatMessage): boolean {
  return message.role === 'user' && message.id.startsWith('user-')
}

/** The send an unstored bubble shows, as `user-<submissionId>`. A mid-turn correction's bubble is painted
 *  before the gateway names it, so it keeps its screen id and learns its `submissionId` on acceptance. */
export const optimisticSend = (message: ChatMessage): string =>
  isOptimisticUserMessage(message) && message.rowId === undefined && message.submissionId
    ? `user-${message.submissionId}`
    : message.id

/** Name an accepted mid-turn correction's bubble, so the next refresh knows its stored row. */
export function bindAcceptedCorrection<State extends { messages: ChatMessage[] }>(
  state: State,
  messageId: string | undefined,
  submissionId: string | undefined
): State {
  if (!messageId || !submissionId) {
    return state
  }

  return {
    ...state,
    messages: state.messages.map(message => (message.id === messageId ? { ...message, submissionId } : message))
  }
}

/**
 * `messages` without the optimistic prompts whose stored row is also there.
 * `prompt.submit` is acknowledged before that row exists, so until the turn's receipt binds a rowId only the
 * submission id ties the two. It names one send: a repeat of the same text has its own id and stays.
 */
export function withoutStoredOptimisticPrompts(messages: ChatMessage[]): ChatMessage[] {
  const stored = new Set(
    messages.filter(isCommittedPrompt).flatMap(message =>
      heldSubmissionIds(message)
        .map(id => `user-${id}`)
        .filter(id => id !== optimisticSend(message))
    )
  )

  const isTwin = (message: ChatMessage) =>
    message.role === 'user' && message.rowId === undefined && stored.has(optimisticSend(message))

  return messages.some(isTwin) ? messages.filter(message => !isTwin(message)) : messages
}

function optimisticUserMatchedOnPage(
  message: ChatMessage,
  lastStoredRowId: number,
  acknowledgedUserCandidates: ChatMessage[]
): boolean {
  return (
    (message.rowId !== undefined && message.rowId <= lastStoredRowId) ||
    acknowledgedUserCandidates.some(candidate => optimisticUserMatchesCommitted(message, candidate))
  )
}

function optimisticUserCoveredByTruncatedPage(
  previousMessages: ChatMessage[],
  index: number,
  nextMessages: ChatMessage[],
  hasCommittedNextUser: boolean
): boolean {
  if (hasCommittedNextUser) {
    return false
  }

  const nextUserAfter = previousMessages.findIndex((candidate, at) => at > index && candidate.role === 'user')
  const turnAssistants = previousMessages
    .slice(index + 1, nextUserAfter < 0 ? undefined : nextUserAfter)
    .filter(candidate => candidate.role === 'assistant')

  if (!turnAssistants.length) {
    return false
  }

  const committedAssistants = nextMessages.filter(candidate => candidate.role === 'assistant' && !isLiveTailRow(candidate))

  return withoutPageTruncatedCoveredPrefix(committedAssistants, turnAssistants) !== null
}

export function optimisticUserPersistedOnPage(params: {
  acknowledgedUserCandidates: ChatMessage[]
  hasCommittedNextUser: boolean
  index: number
  lastStoredRowId: number
  liveOptimisticUsers: Set<ChatMessage>
  message: ChatMessage
  nextMessages: ChatMessage[]
  previousMessages: ChatMessage[]
  refusedCounterparts: ChatMessage[]
}): boolean {
  const {
    acknowledgedUserCandidates,
    hasCommittedNextUser,
    index,
    lastStoredRowId,
    liveOptimisticUsers,
    message,
    nextMessages,
    previousMessages,
    refusedCounterparts
  } = params

  if (optimisticUserAlreadyRepresented(message, liveOptimisticUsers, refusedCounterparts)) {
    return true
  }

  if (optimisticUserMatchedOnPage(message, lastStoredRowId, acknowledgedUserCandidates)) {
    return true
  }

  // `prompt.submit` persists each user row before acknowledging, so a later
  // optimistic prompt landing on the page proves earlier optimistic rows are saved.
  const laterPromptPersisted = previousMessages.some(
    (candidate, at) =>
      at > index &&
      isOptimisticUserMessage(candidate) &&
      optimisticUserMatchedOnPage(candidate, lastStoredRowId, acknowledgedUserCandidates)
  )

  if (laterPromptPersisted) {
    return true
  }

  return optimisticUserCoveredByTruncatedPage(previousMessages, index, nextMessages, hasCommittedNextUser)
}

export function isInflightUserAlreadyPersisted(params: {
  inflightUser: string
  latestUserIndex: number
  latestUserRun: ChatMessage[]
  messages: ChatMessage[]
  safelyPersisted?: true
  turnStartedAt: unknown
}): boolean {
  const { inflightUser, latestUserIndex, latestUserRun, messages, safelyPersisted, turnStartedAt } = params

  if (safelyPersisted === true) {
    return true
  }

  if (!inflightUser) {
    return false
  }

  if (
    latestUserRun.some(
      message => textWithoutReferenceLines(chatMessageText(message)) === textWithoutReferenceLines(inflightUser)
    )
  ) {
    return true
  }

  if (typeof turnStartedAt !== 'number') {
    return false
  }

  if (latestUserIndex < 0) {
    const lastCommittedAssistant = messages.findLast(
      message => message.role === 'assistant' && !isLiveTailRow(message)
    )

    return typeof lastCommittedAssistant?.timestamp === 'number' && lastCommittedAssistant.timestamp >= turnStartedAt
  }

  // A committed mid-turn correction persisted at or after turnStartedAt proves
  // the active turn's original prompt predates it (whether aged off this page
  // or still visible earlier on the page); never append a duplicate inflight row.
  return latestUserRun.some(
    message =>
      !isLiveTailRow(message) && typeof message.timestamp === 'number' && message.timestamp >= turnStartedAt
  )
}
