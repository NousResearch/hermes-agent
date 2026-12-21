import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import { type ChatMessage, chatMessageText, heldSubmissionIds, sameAttachmentTurn } from '@/lib/chat-messages'
import { withoutPageTruncatedCoveredPrefix } from '@/lib/chat-messages/coverage'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

import { conflictingTranscriptIdentity, transcriptRowIds } from './pending-turn-identity'

/**
 * A live-turn row — the gateway's text-only `inflight` projection, a
 * still-streaming local bubble, or an interim row sealed inside the running
 * turn — as opposed to a committed transcript row.
 */
export function isLiveTailRow(message: ChatMessage): boolean {
  return message.pending === true || isLiveTailReplyId(message.id) || message.interim === true
}

export function isGatewaySystemMarker(message: ChatMessage): boolean {
  return message.role === 'user' && chatMessageText(message).trimStart().startsWith('[System:')
}

export function isPromptMessage(message: ChatMessage): boolean {
  return message.role === 'user' && !isGatewaySystemMarker(message)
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
 * #122079: the tolerant text/attachment arms stay inside the identity gate so an
 * optimistic row is never swallowed by a committed row with a conflicting rowId
 * or submissionId; matching `submissionId` pairs the same send even when stored
 * text differs.
 */
export function optimisticUserMatchesCommitted(message: ChatMessage, candidate: ChatMessage): boolean {
  return (
    !conflictingPromptIdentity(message, candidate) &&
    (heldSubmissionIds(candidate).some(id => message.id === `user-${id}`) ||
      textWithoutReferenceLines(chatMessageText(candidate)) === textWithoutReferenceLines(chatMessageText(message)) ||
      sameAttachmentTurn(candidate, message))
  )
}

const USER_ID_PREFIX = 'user-'

function isOptimisticUserMessage(message: ChatMessage): boolean {
  return message.role === 'user' && message.id.startsWith(USER_ID_PREFIX)
}

const isSubmittedOptimisticUser = (message: ChatMessage): boolean =>
  isOptimisticUserMessage(message) && !message.id.startsWith('user-inflight-') && !message.id.startsWith('user-queued-')

const optimisticSubmissionId = (message: ChatMessage): null | string => {
  if (!isSubmittedOptimisticUser(message)) {
    return null
  }

  const suffix = message.id.slice(USER_ID_PREFIX.length)

  return suffix.trim().length > 0 ? suffix : null
}

/**
 * True when both prompts carry non-empty submission ids with no id in common.
 * An optimistic `user-<id>` row supplies its suffix only against a counterpart
 * carrying explicit submission metadata, keeping legacy text fallback intact
 * when neither side carries a stored `submissionId`.
 */
export function conflictingPromptSubmission(a: ChatMessage, b: ChatMessage): boolean {
  const aHeld = heldSubmissionIds(a).filter(id => id.trim().length > 0)
  const bHeld = heldSubmissionIds(b).filter(id => id.trim().length > 0)

  if (aHeld.length > 0 && bHeld.length > 0) {
    return !aHeld.some(id => bHeld.includes(id))
  }

  const aOpt = aHeld.length === 0 ? optimisticSubmissionId(a) : null
  const bOpt = bHeld.length === 0 ? optimisticSubmissionId(b) : null

  if (aOpt && bHeld.length > 0) {
    return !bHeld.includes(aOpt)
  }

  if (bOpt && aHeld.length > 0) {
    return !aHeld.includes(bOpt)
  }

  return false
}

export const conflictingPromptIdentity = (a: ChatMessage, b: ChatMessage): boolean =>
  conflictingTranscriptIdentity(a, b) || conflictingPromptSubmission(a, b)

export function precedingPrompt(messages: ChatMessage[], index: number): ChatMessage | undefined {
  for (let at = index - 1; at >= 0; at -= 1) {
    if (isPromptMessage(messages[at])) {
      return messages[at]
    }
  }

  return undefined
}

export const hasPriorPrompt = (messages: ChatMessage[], index: number): boolean =>
  precedingPrompt(messages, index) !== undefined

/** True when two rows conflict by durable identity, submissionId, or (for assistant rows) their enclosing prompts' submissionIds. */
export function conflictingTurnRow(
  localMessages: ChatMessage[],
  localIndex: number,
  authoritativeMessages: ChatMessage[],
  authoritativeIndex: number
): boolean {
  const local = localMessages[localIndex]
  const authoritative = authoritativeMessages[authoritativeIndex]

  if (!local || !authoritative) {
    return false
  }

  if (conflictingPromptIdentity(local, authoritative)) {
    return true
  }

  if (local.role !== 'assistant' || authoritative.role !== 'assistant') {
    return false
  }

  const localPrompt = precedingPrompt(localMessages, localIndex)

  if (!localPrompt) {
    return false
  }

  const authoritativePrompt = precedingPrompt(authoritativeMessages, authoritativeIndex)

  return Boolean(
    (authoritativePrompt && conflictingPromptSubmission(localPrompt, authoritativePrompt)) ||
    (optimisticUserMatchedBySubmission(localPrompt, authoritativeMessages) &&
      (!authoritativePrompt ||
        (authoritativePrompt.id !== localPrompt.id &&
          !optimisticUserMatchesSubmission(localPrompt, authoritativePrompt))))
  )
}

const isCommittedUserPrompt = (message: ChatMessage): boolean =>
  isPromptMessage(message) && !message.id.startsWith('user-inflight-') && !message.id.startsWith('user-queued-')

/**
 * Whether `candidate` is a committed user row carrying `message`'s optimistic
 * `user-<submissionId>` id. A submission id is globally unique to one send, so
 * it pairs the same prompt even across the acknowledged transcript boundary and
 * while canonical `prompt.submit` leaves the optimistic row without a rowId.
 */
export function optimisticUserMatchesSubmission(message: ChatMessage, candidate: ChatMessage): boolean {
  return (
    isSubmittedOptimisticUser(message) &&
    candidate.id !== message.id &&
    isCommittedUserPrompt(candidate) &&
    !conflictingPromptIdentity(message, candidate) &&
    heldSubmissionIds(candidate).some(id => message.id === `user-${id}`)
  )
}

export function optimisticUserMatchedBySubmission(message: ChatMessage, messages: ChatMessage[]): boolean {
  return (
    isSubmittedOptimisticUser(message) &&
    messages.some(candidate => optimisticUserMatchesSubmission(message, candidate))
  )
}

/** Return a shallow copy of `messages` with any optimistic `user-<submissionId>`
 *  row dropped when a committed prompt in `messages` already holds that send id. */
export function withoutDuplicateOptimisticUsers(messages: ChatMessage[]): ChatMessage[] {
  return messages.filter(message => !optimisticUserMatchedBySubmission(message, messages))
}

/**
 * Whether a user row is already represented on `page` under a different id:
 * either by every durable rowId it carries (after a completion receipt bound
 * it while REST was in flight) or by its unique `user-<submissionId>` id.
 */
export function userRepresentedOnPage(current: ChatMessage, page: ChatMessage[]): boolean {
  const rows = transcriptRowIds(current)

  if (
    rows.length > 0 &&
    rows.every(id =>
      page.some(
        message => message.id !== current.id && message.role === 'user' && transcriptRowIds(message).includes(id)
      )
    )
  ) {
    return true
  }

  return optimisticUserMatchedBySubmission(current, page)
}

export interface PreservePendingOptions {
  committedMessages?: ChatMessage[]
  excludedMessage?: ChatMessage
}

export type ToolCallPart = Extract<ChatMessage['parts'][number], { type: 'tool-call' }>

const canonicalJsonValue = (value: unknown): unknown => {
  if (Array.isArray(value)) {
    return value.map(canonicalJsonValue)
  }

  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
        .map(([key, entry]) => [key, canonicalJsonValue(entry)])
    )
  }

  return value
}

export const normalizedToolArgsText = (part: ToolCallPart): string => {
  const raw = part.argsText?.trim() ?? ''

  if (raw === '{}') {
    return ''
  }

  try {
    const parsed = raw ? JSON.parse(raw) : part.args && typeof part.args === 'object' ? part.args : null
    const canonical = parsed === null ? '' : JSON.stringify(canonicalJsonValue(parsed))

    return canonical === '{}' || canonical === 'null' ? '' : canonical
  } catch {
    return raw
  }
}

export const compatibleToolArgs = (a: ToolCallPart, b: ToolCallPart): boolean => {
  const aArgs = normalizedToolArgsText(a)
  const bArgs = normalizedToolArgsText(b)

  return !aArgs || !bArgs || aArgs === bArgs
}

const assistantIdentifiedTools = (messages: ChatMessage[], skipErrors = false): ToolCallPart[] =>
  messages.flatMap(message =>
    message.role === 'assistant' && (!skipErrors || !message.error)
      ? message.parts.filter((part): part is ToolCallPart => part.type === 'tool-call' && Boolean(part.toolCallId))
      : []
  )

const hasCompatibleToolAnchor = (stored: ChatMessage[], local: ChatMessage[]): boolean => {
  const storedTools = assistantIdentifiedTools(stored)

  return assistantIdentifiedTools(local, true).some(part =>
    storedTools.some(
      candidate =>
        candidate.toolCallId === part.toolCallId &&
        (!candidate.toolName || !part.toolName || candidate.toolName === part.toolName) &&
        compatibleToolArgs(candidate, part)
    )
  )
}

export const isIgnoredPendingCandidate = (message: ChatMessage, excludedMessage?: ChatMessage): boolean =>
  message === excludedMessage || isGatewaySystemMarker(message)

export const withoutExcludedMessage = (messages: ChatMessage[], excludedMessage?: ChatMessage): ChatMessage[] =>
  excludedMessage ? messages.filter(message => message !== excludedMessage) : messages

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

  // Check the pre-promotion committed page when supplied: `reconcileResumeMessages`
  // can promote a cached `assistant-stream-*` row over a committed fold (including
  // a `rowId`-less truncated fold opening on an unpaired tool result), which would
  // otherwise make `isLiveTailRow` hide that committed fold from coverage here.
  const committedAssistants = nextMessages.filter(candidate => candidate.role === 'assistant' && !isLiveTailRow(candidate))

  return (
    hasCompatibleToolAnchor(committedAssistants, turnAssistants) &&
    withoutPageTruncatedCoveredPrefix(committedAssistants, turnAssistants) !== null
  )
}

export function optimisticUserPersistedOnPage(params: {
  acknowledgedUserCandidates: ChatMessage[]
  committedMessages?: ChatMessage[]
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
    committedMessages,
    hasCommittedNextUser,
    index,
    lastStoredRowId,
    liveOptimisticUsers,
    message,
    nextMessages,
    previousMessages,
    refusedCounterparts
  } = params

  if (
    optimisticUserAlreadyRepresented(message, liveOptimisticUsers, refusedCounterparts) ||
    optimisticUserMatchedBySubmission(message, nextMessages) ||
    optimisticUserMatchedOnPage(message, lastStoredRowId, acknowledgedUserCandidates)
  ) {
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

  return optimisticUserCoveredByTruncatedPage(
    previousMessages,
    index,
    committedMessages ?? nextMessages,
    hasCommittedNextUser
  )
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
