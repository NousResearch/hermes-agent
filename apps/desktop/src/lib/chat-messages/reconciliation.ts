import { attachmentTolerantUserText, sameAttachmentTurn } from './attachment-turn'
import { chatMessageText } from './parts'
import type { ChatMessage, ChatMessagePart } from './types'

const validTimelineBoundary = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0

const earliestBoundary = (...values: (number | undefined)[]) => {
  const valid = values.filter(validTimelineBoundary)

  return valid.length ? Math.min(...valid) : undefined
}

const latestBoundary = (...values: (number | undefined)[]) => {
  const valid = values.filter(validTimelineBoundary)

  return valid.length ? Math.max(...valid) : undefined
}

const normalizedTimelineText = (message: ChatMessage) => chatMessageText(message).replace(/\s+/g, ' ').trim()

const assistantTimelineMatch = (stored: ChatMessage, local: ChatMessage) => {
  if (stored.id === local.id) {
    return true
  }

  const localToolIds = new Set(
    local.parts
      .filter(part => part.type === 'tool-call')
      .map(part => (part.type === 'tool-call' ? part.toolCallId : ''))
  )

  const toolMatch = stored.parts.some(part => part.type === 'tool-call' && localToolIds.has(part.toolCallId))

  if (toolMatch) {
    return true
  }

  const storedText = normalizedTimelineText(stored)

  return Boolean(storedText) && storedText === normalizedTimelineText(local)
}

const userTurnMatch = (stored: ChatMessage, local: ChatMessage) =>
  stored.role === 'user' &&
  local.role === 'user' &&
  ((normalizedTimelineText(stored) === normalizedTimelineText(local) &&
    (stored.attachmentRefs ?? []).join('\n') === (local.attachmentRefs ?? []).join('\n')) ||
    // A pasted attachment turn is rewritten on the durable side while the
    // optimistic local row keeps the bare caption + a data: ref (#120978);
    // the marker-gated tolerant compare bridges the two without ever
    // matching a plain repeated prompt.
    sameAttachmentTurn(stored, local))

const visibleUserBefore = (messages: ChatMessage[], index: number) => {
  for (let i = index - 1; i >= 0; i -= 1) {
    if (messages[i].role === 'user' && !messages[i].hidden) {
      return messages[i]
    }
  }

  return undefined
}

/**
 * Whether a paired stored and local assistant are the same stored occurrence.
 * The timeline pairing also matches on a reused provider tool-call id, so a
 * newer stored turn can pair with an older local one; content may only cross
 * when both rows answer the same visible user turn.
 */
const sameAssistantOccurrence = (
  storedMessages: ChatMessage[],
  storedIndex: number,
  localMessages: ChatMessage[],
  local: ChatMessage
) => {
  const stored = storedMessages[storedIndex]

  if (stored.rowId !== undefined && local.rowId !== undefined) {
    return stored.rowId === local.rowId
  }

  const storedUser = visibleUserBefore(storedMessages, storedIndex)
  const localUser = visibleUserBefore(localMessages, localMessages.indexOf(local))

  if (!storedUser || !localUser) {
    return !storedUser && !localUser
  }

  if (storedUser.rowId !== undefined && localUser.rowId !== undefined) {
    return storedUser.rowId === localUser.rowId
  }

  // An optimistic prompt is matched by text, which a repeated prompt shares, so
  // the stored prompt must be the only one that matches and that no hydrated
  // local row already holds.
  const heldRowIds = new Set(localMessages.flatMap(m => (m.role === 'user' && m.rowId !== undefined ? [m.rowId] : [])))

  const candidates = storedMessages.filter(
    m =>
      m.role === 'user' &&
      !m.hidden &&
      !(m.rowId !== undefined && heldRowIds.has(m.rowId)) &&
      userTurnMatch(m, localUser)
  )

  return candidates.length === 1 && candidates[0] === storedUser
}

/**
 * Find the hydrated assistant representing a local failed tail turn.
 *
 * Text and provider tool-call ids are not globally unique, so the match is
 * deliberately anchored to the last visible user turn on both timelines.
 */
const tailTurnAssistantMatchIndex = (
  storedMessages: ChatMessage[],
  localMessages: ChatMessage[],
  localAssistantIndex: number
) => {
  if (
    localMessages
      .slice(localAssistantIndex + 1)
      .some(message => (message.role === 'user' || message.role === 'assistant') && !message.hidden)
  ) {
    return -1
  }

  const visibleUser = (message: ChatMessage) => message.role === 'user' && !message.hidden
  const visibleAssistant = (message: ChatMessage) => message.role === 'assistant' && !message.hidden
  const localUserIndex = localMessages.findLastIndex(visibleUser)
  const storedUserIndex = storedMessages.findLastIndex(visibleUser)

  if (
    localUserIndex < 0 ||
    storedUserIndex < 0 ||
    localMessages.filter(visibleUser).length !== storedMessages.filter(visibleUser).length ||
    !userTurnMatch(storedMessages[storedUserIndex], localMessages[localUserIndex])
  ) {
    return -1
  }

  const localAssistants = localMessages.slice(localUserIndex + 1).filter(visibleAssistant)
  const storedAssistants = storedMessages.slice(storedUserIndex + 1).filter(visibleAssistant)

  // A hidden directive can produce another assistant under the same visible
  // user. Match the whole segment sequence, never an earlier equivalent reply.
  if (
    localAssistants.length !== storedAssistants.length ||
    !storedAssistants.every((stored, index) => {
      const local = localAssistants[index]
      const sameRow = stored.rowId === undefined || local.rowId === undefined || stored.rowId === local.rowId

      return sameRow && assistantTimelineMatch(stored, local)
    })
  ) {
    return -1
  }

  return storedMessages.findLastIndex(visibleAssistant)
}

/**
 * #120978: find the hydrated assistant representing a rowId-less errored
 * attachment turn whose user row cannot be matched exactly. The local user
 * row directly before the errored assistant is compared tolerantly
 * (attachment-rewrite gated) against every hydrated user row; the first
 * settled assistant reply after the match is the durable twin of the failed
 * turn. Returns -1 when no rewrite-marker pair exists — plain turns keep the
 * conservative preserve path.
 *
 * #122079: two pastes of the SAME captioned screenshot strip to identical
 * tolerant captions — the marker paths that tell them apart are removed by the
 * compare — so a first-match fold pairs the second paste's error with the
 * FIRST paste's settled reply. The pastes are ordered, so pair them by
 * position: the n-th local captioned paste names the n-th stored one.
 */
const attachmentTurnAssistantMatchIndex = (
  storedMessages: ChatMessage[],
  localMessages: ChatMessage[],
  localAssistantIndex: number
) => {
  const localUser = localMessages
    .slice(0, localAssistantIndex)
    .reverse()
    .find(message => message.role === 'user' && !message.hidden)

  if (!localUser) {
    return -1
  }

  // How many same-tolerant-caption user rows precede the local one, prompt
  // included: the ordinal of this paste among its caption twins.
  const localCaption = attachmentTolerantUserText(chatMessageText(localUser))

  const localCaptionOrdinal = localMessages
    .slice(0, localMessages.indexOf(localUser))
    .filter(
      message => message.role === 'user' && attachmentTolerantUserText(chatMessageText(message)) === localCaption
    ).length

  const matchingStoredUserIndices: number[] = []

  storedMessages.forEach((stored, index) => {
    if (stored.role === 'user' && sameAttachmentTurn(stored, localUser)) {
      matchingStoredUserIndices.push(index)
    }
  })

  if (matchingStoredUserIndices.length <= localCaptionOrdinal) {
    return -1
  }

  const storedUserIndex = matchingStoredUserIndices[localCaptionOrdinal]

  const reply = storedMessages
    .slice(storedUserIndex + 1)
    .find(message => message.role === 'assistant' && !message.hidden && !message.pending && !message.interim)

  if (!reply) {
    return -1
  }

  return storedMessages.indexOf(reply)
}

const partTextCache = new WeakMap<ChatMessagePart, string>()

/** Whitespace-normalized part text, cached by part identity. */
const normalizedPartText = (part: ChatMessagePart): string => {
  const cached = partTextCache.get(part)

  if (cached !== undefined) {
    return cached
  }

  const text = 'text' in part && typeof part.text === 'string' ? part.text.replace(/\s+/g, ' ').trim() : ''
  partTextCache.set(part, text)

  return text
}

const isAsciiSpace = (code: number) => code === 32 || (code >= 9 && code <= 13)

const firstNonSpaceCode = (text: string): number => {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i)
    if (!isAsciiSpace(code)) {
      return code
    }
  }
  return -1
}

const lastNonSpaceCode = (text: string): number => {
  for (let i = text.length - 1; i >= 0; i -= 1) {
    const code = text.charCodeAt(i)
    if (!isAsciiSpace(code)) {
      return code
    }
  }
  return -1
}

// Reject most mismatched text/reasoning pairs in O(1) before running the full
// `\s+` regex collapse and allocating normalized strings.
const sameTrimmedEdges = (a: string, b: string): boolean => {
  const la = lastNonSpaceCode(a)
  const lb = lastNonSpaceCode(b)
  if (la !== lb && la < 128 && lb < 128) {
    return false
  }
  const fa = firstNonSpaceCode(a)
  const fb = firstNonSpaceCode(b)
  return !(fa !== fb && fa < 128 && fb < 128)
}

const partTimingCanImprove = (
  storedParts: readonly ChatMessagePart[],
  localParts: readonly ChatMessagePart[],
  kind: 'reasoning' | 'text'
): boolean => {
  let hasLocal = false
  let minLocalStart: number | undefined
  let maxLocalEnd: number | undefined

  for (const local of localParts) {
    if (local.type !== kind) {
      continue
    }

    hasLocal = true
    const start = local.timestamp
    const end = local.completedAt

    if (validTimelineBoundary(start) && (minLocalStart === undefined || start < minLocalStart)) {
      minLocalStart = start
    }

    if (validTimelineBoundary(end) && (maxLocalEnd === undefined || end > maxLocalEnd)) {
      maxLocalEnd = end
    }
  }

  if (!hasLocal) {
    return false
  }

  for (const stored of storedParts) {
    if (stored.type !== kind) {
      continue
    }

    const start = stored.timestamp
    const end = stored.completedAt

    if (start === undefined ? minLocalStart !== undefined : !validTimelineBoundary(start) || (minLocalStart !== undefined && minLocalStart < start)) {
      return true
    }

    if (end === undefined ? maxLocalEnd !== undefined : !validTimelineBoundary(end) || (maxLocalEnd !== undefined && maxLocalEnd > end)) {
      return true
    }
  }

  return false
}

const timelinePartMatch = (stored: ChatMessagePart, local: ChatMessagePart) => {
  if (stored.type !== local.type) {
    return false
  }

  if (stored.type === 'tool-call' && local.type === 'tool-call') {
    return stored.toolCallId === local.toolCallId
  }

  if ((stored.type === 'text' || stored.type === 'reasoning') && local.type === stored.type) {
    // The live path compares the same immutable part every flush. Identical
    // text is the common case; skip the two regex passes and the allocations.
    if (stored.text === local.text) {
      return true
    }

    if (!sameTrimmedEdges(stored.text, local.text)) {
      return false
    }

    return normalizedPartText(stored) === normalizedPartText(local)
  }

  return false
}

// Last merge per (stored row, view row). The live path reconciles every flush;
// a row whose stored object and view counterpart are unchanged (or whose view
// row is our own previous merge — the merge is idempotent) must come back as
// the SAME object, or the runtime repository re-normalizes it every ~40 ms.
// Both levels are weak: a streamed tail's view row is the previous snapshot,
// so a strong reference to it would chain every snapshot of the reply.
const timelineMergeByStored = new WeakMap<ChatMessage, WeakMap<ChatMessage, ChatMessage>>()

function createTimingImproveChecker(
  storedParts: readonly ChatMessagePart[],
  localParts: readonly ChatMessagePart[]
): (part: ChatMessagePart) => boolean {
  let textCanImprove: boolean | undefined
  let reasoningCanImprove: boolean | undefined

  return part => {
    if (part.type === 'text') {
      return (textCanImprove ??= partTimingCanImprove(storedParts, localParts, 'text'))
    }

    if (part.type === 'reasoning') {
      return (reasoningCanImprove ??= partTimingCanImprove(storedParts, localParts, 'reasoning'))
    }

    return true
  }
}

/** Keep richer live timing when durable hydration has only one timestamp per
 *  row, returning the incoming object for every row the merge leaves alone. */
export function reconcileLocalAssistantTimeline(
  nextMessages: ChatMessage[],
  currentMessages: ChatMessage[]
): ChatMessage[] {
  const localAssistants = currentMessages.filter(message => message.role === 'assistant' && !message.hidden)
  const matches = new Map<number, ChatMessage>()
  let localCursor = localAssistants.length - 1

  for (let nextIndex = nextMessages.length - 1; nextIndex >= 0; nextIndex -= 1) {
    const message = nextMessages[nextIndex]

    if (message.role !== 'assistant' || message.hidden) {
      continue
    }

    for (let localIndex = localCursor; localIndex >= 0; localIndex -= 1) {
      const local = localAssistants[localIndex]

      if (assistantTimelineMatch(message, local)) {
        matches.set(nextIndex, local)
        localCursor = localIndex - 1

        break
      }
    }
  }

  return nextMessages.map((message, messageIndex) => {
    const local = matches.get(messageIndex)

    // A self-match (the view already holds this exact row) still folds: a
    // hydrated tool bubble carries completedAt on its parts only, and the
    // message-level stamp is derived here. The memo below makes repeats free.
    if (!local) {
      return message
    }

    const memo = timelineMergeByStored.get(message)?.get(local)

    if (memo) {
      return memo
    }

    const unusedLocalParts = new Set(local.parts.map((_, index) => index))
    let parts: ChatMessagePart[] | null = null
    let sameOccurrence: boolean | undefined
    const canImproveTiming = createTimingImproveChecker(message.parts, local.parts)

    for (let partIndex = 0; partIndex < message.parts.length; partIndex += 1) {
      const part = message.parts[partIndex]

      // Text/reasoning parts only receive timing stamps from `local`. When no
      // local part of the same kind can improve any stored part's timing (the
      // steady state on every live streaming delta), skip the regex-backed text
      // comparison against the growing tail.
      if (!canImproveTiming(part)) {
        continue
      }

      const localIndex = local.parts.findIndex(
        (candidate, index) => unusedLocalParts.has(index) && timelinePartMatch(part, candidate)
      )

      if (localIndex === -1) {
        continue
      }

      unusedLocalParts.delete(localIndex)
      const localPart = local.parts[localIndex]
      const completedAt = latestBoundary(part.completedAt, localPart.completedAt)
      const timestamp = earliestBoundary(part.timestamp, localPart.timestamp)
      // A background REST refresh sends 2 KB previews for long tool outputs;
      // never downgrade a tool call whose full output is already held locally
      // (e.g. from the live turn that just finished).
      const keepLocalFullResult =
        part.type === 'tool-call' &&
        localPart.type === 'tool-call' &&
        part.resultTruncated === true &&
        !localPart.resultTruncated &&
        localPart.result !== undefined &&
        (sameOccurrence ??= sameAssistantOccurrence(nextMessages, messageIndex, currentMessages, local))

      // Keep the incoming object when the merge changes nothing: every live
      // delta republishes the whole transcript through this reconciler, and the
      // runtime repository keys its normalized-message cache by object
      // identity. Reallocating settled parts here forces a full
      // `fromThreadMessageLike` re-normalization of every prior turn per flush.
      if (!keepLocalFullResult && completedAt === part.completedAt && timestamp === part.timestamp) {
        continue
      }

      parts ??= message.parts.slice()
      parts[partIndex] = keepLocalFullResult
        ? ({
            ...part,
            completedAt,
            result: localPart.result,
            resultBytes: undefined,
            resultChars: undefined,
            resultRowId: undefined,
            resultTruncated: undefined,
            timestamp
          } as ChatMessagePart)
        : ({ ...part, completedAt, timestamp } as ChatMessagePart)
    }

    const mergedParts = parts ?? message.parts

    const completedAt = latestBoundary(
      message.completedAt,
      local.completedAt,
      ...mergedParts.map(part => part.completedAt)
    )

    const timestamp = earliestBoundary(message.timestamp, local.timestamp, ...mergedParts.map(part => part.timestamp))

    const result =
      mergedParts === message.parts && completedAt === message.completedAt && timestamp === message.timestamp
        ? message
        : { ...message, completedAt, parts: mergedParts, timestamp }

    let merges = timelineMergeByStored.get(message)

    if (!merges) {
      merges = new WeakMap()
      timelineMergeByStored.set(message, merges)
    }

    merges.set(local, result)
    merges.set(result, result)

    return result
  })
}

/**
 * Stored rows carry no measured turn length, and the merge above can leave one reply holding times from this
 * computer's clock and from the gateway's. Subtracting those reads "Worked for 5m 6s" for a 6 second turn when the
 * clocks differ, so a length this window measured follows its turn onto the stored rows that replace it.
 */
function keepMeasuredTurnLengths(nextMessages: ChatMessage[], currentMessages: ChatMessage[]): ChatMessage[] {
  const measured = new Map<number, ChatMessage>()

  for (const message of currentMessages) {
    if (message.role === 'assistant' && message.durationS !== undefined) {
      for (const id of [message.rowId, ...(message.persistedTurn?.row_ids ?? [])]) {
        if (id !== undefined) {
          measured.set(id, message)
        }
      }
    }
  }

  if (!measured.size) {
    return nextMessages
  }

  // A turn a correction split has several stored replies; its length belongs to the last, as it does live.
  const placed = new Set<ChatMessage>()

  return nextMessages
    .toReversed()
    .map(message => {
      const source =
        message.role === 'assistant' && message.rowId !== undefined ? measured.get(message.rowId) : undefined

      if (!source || placed.has(source)) {
        return message
      }

      placed.add(source)

      return message.durationS === undefined ? { ...message, durationS: source.durationS } : message
    })
    .toReversed()
}

interface PreservedRun {
  after?: string
  before?: string
  rows: ChatMessage[]
}

function mergeStoredAssistantErrors(nextMessages: ChatMessage[], currentMessages: ChatMessage[]): ChatMessage[] {
  // Nothing to merge on a healthy live flush or an ordinary refresh: skip the
  // map allocation and the per-message walk entirely.
  if (!currentMessages.some(message => message.role === 'assistant' && !message.hidden && Boolean(message.error))) {
    return nextMessages
  }

  const localById = new Map(currentMessages.map(message => [message.id, message]))

  return nextMessages.map(message => {
    if (message.role !== 'assistant' || message.error || message.hidden) {
      return message
    }

    const local = localById.get(message.id)

    if (!local || local.role !== 'assistant' || !local.error || local.hidden) {
      return message
    }

    return {
      ...message,
      error: local.error,
      ...(local.errorSurface ? { errorSurface: local.errorSurface } : {}),
      pending: false
    }
  })
}

const normalizedMessageText = (message: ChatMessage): string => chatMessageText(message).replace(/\s+/g, ' ').trim()

/**
 * Older-rowId preserved runs (#120978): a kept run whose rows ALL carry
 * rowIds older than every hydrated rowId belongs EARLIER in the transcript —
 * the windowed page simply starts past them. Appending at the tail paints
 * them below the newest turn; splice them in front of the first hydrated row
 * newer than the whole run instead. Runs that do not qualify (rowId-less
 * optimistic rows, rowIds interleaved with the hydrated page) keep the
 * trailing behavior (#118002).
 */
export function spliceOlderPreservedRows(merged: ChatMessage[], preserved: ChatMessage[]): ChatMessage[] {
  if (!preserved.length) {
    return merged
  }

  const keptRowIds = preserved.map(row => row.rowId)

  if (keptRowIds.some(id => id === undefined)) {
    return [...merged, ...preserved]
  }

  const maxKept = Math.max(...(keptRowIds as number[]))
  const hydratedRowIds = merged.flatMap(row => (row.rowId !== undefined ? [row.rowId] : []))

  if (!hydratedRowIds.length || hydratedRowIds.some(id => id <= maxKept)) {
    return [...merged, ...preserved]
  }

  const out = [...merged]
  const at = out.findIndex(row => (row.rowId ?? -Infinity) > maxKept)

  out.splice(at === -1 ? out.length : at, 0, ...preserved)

  return out
}

// Renderer ids are positional, so a hydrated page can carry a local row under
// a new id; its durable rowId still names the same row (#119326).
function hydratedIdResolver(mergedNextMessages: ChatMessage[]): (message: ChatMessage) => string | undefined {
  const existingIds: Set<string> = new Set(mergedNextMessages.map(message => message.id))

  const hydratedIdByRowId: Map<number, string> = new Map(
    mergedNextMessages.flatMap(message => (message.rowId === undefined ? [] : [[message.rowId, message.id] as const]))
  )

  return (message: ChatMessage): string | undefined =>
    existingIds.has(message.id)
      ? message.id
      : message.rowId === undefined
        ? undefined
        : hydratedIdByRowId.get(message.rowId)
}

// A failed turn whose only user row is hidden (a scripted onboarding beat) has
// no visible turn to anchor on, but its bubble still holds the tool calls the
// store already has: the stored assistant sharing one is the bubble's copy.
function toolCallTwinIndex(
  mergedNextMessages: ChatMessage[],
  currentMessages: ChatMessage[],
  localIndex: number
): number {
  const visibleUser = (message: ChatMessage) => message.role === 'user' && !message.hidden

  const callIds = new Set(
    currentMessages[localIndex].parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
  )

  if (
    !callIds.size ||
    currentMessages.slice(localIndex + 1).some(visibleUser) ||
    currentMessages.slice(0, localIndex).filter(visibleUser).length !== mergedNextMessages.filter(visibleUser).length
  ) {
    return -1
  }

  const turnStart = mergedNextMessages.findLastIndex(visibleUser) + 1

  const twin = mergedNextMessages
    .slice(turnStart)
    .findLastIndex(
      message =>
        message.role === 'assistant' &&
        !message.hidden &&
        message.parts.some(part => part.type === 'tool-call' && callIds.has(part.toolCallId))
    )

  return twin === -1 ? -1 : turnStart + twin
}

// The refresh already carries this tail turn's error card, rebuilt from its
// failed-turn boundary row (see hydration `failedTurnError`).
function persistedTailErrorMatches(
  mergedNextMessages: ChatMessage[],
  currentMessages: ChatMessage[],
  localIndex: number
): boolean {
  const local = currentMessages[localIndex]
  const visibleUser = (message: ChatMessage) => message.role === 'user' && !message.hidden

  if (currentMessages.slice(localIndex + 1).some(visibleUser)) {
    return false
  }

  const storedUserIndex = mergedNextMessages.findLastIndex(visibleUser)

  return mergedNextMessages
    .slice(storedUserIndex + 1)
    .some(
      message =>
        message.role === 'assistant' &&
        !message.hidden &&
        Boolean(message.error) &&
        message.errorSurface?.code === local.errorSurface?.code
    )
}

/**
 * Where the refresh already holds a local failed assistant: the index of the
 * stored assistant to fold its error onto, `represented` when the refresh
 * carries the error card itself, or -1 when the turn is not stored.
 */
function storedFailedTurnIndex(
  mergedNextMessages: ChatMessage[],
  currentMessages: ChatMessage[],
  index: number,
  hydratedId: string | undefined
): number | 'represented' {
  const hydratedIndex =
    hydratedId === undefined
      ? tailTurnAssistantMatchIndex(mergedNextMessages, currentMessages, index)
      : mergedNextMessages.findIndex(candidate => candidate.id === hydratedId && candidate.role === 'assistant')

  if (hydratedIndex !== -1) {
    return hydratedIndex
  }

  // #120978: a rowId-less errored attachment turn cannot be matched by rowId
  // and the tail-anchor match bails when newer turns already committed. The
  // preceding local user row's caption, compared tolerantly against every
  // hydrated user row, still names the turn: fold the error onto the first
  // settled assistant reply after that row.
  const attachmentIndex = attachmentTurnAssistantMatchIndex(mergedNextMessages, currentMessages, index)

  if (attachmentIndex !== -1) {
    return attachmentIndex
  }

  // #124379: the refresh already carries this tail turn's error card, rebuilt
  // from its failed-turn boundary row — the local card is redundant, not missing.
  if (persistedTailErrorMatches(mergedNextMessages, currentMessages, index)) {
    return 'represented'
  }

  return toolCallTwinIndex(mergedNextMessages, currentMessages, index)
}

function localAssistantErrorIdsToPreserve(
  mergedNextMessages: ChatMessage[],
  currentMessages: ChatMessage[]
): Set<string> {
  // Most publishes carry no local failure at all. Bail before the id sets,
  // reversed scan and per-error turn matching below.
  if (!currentMessages.some(message => message.role === 'assistant' && !message.hidden && Boolean(message.error))) {
    return new Set()
  }

  const existingIds = new Set(mergedNextMessages.map(message => message.id))
  const hydratedIdFor: (message: ChatMessage) => string | undefined = hydratedIdResolver(mergedNextMessages)

  const preserveIds = new Set<string>()
  const tailUserInNext = [...mergedNextMessages].reverse().find(message => message.role === 'user' && !message.hidden)
  const tailUserText = tailUserInNext ? normalizedMessageText(tailUserInNext) : ''
  const tailUserRefs = tailUserInNext ? (tailUserInNext.attachmentRefs ?? []).join('\n') : ''

  // A pasted attachment is rewritten on the durable side (marker lines + injected
  // memory-context) while the optimistic local row keeps the bare caption and a
  // data: ref, with no rowId to bridge them (#120978). The tolerant arm is
  // gated on rewrite markers + local attachment evidence so plain repeats are
  // never swallowed.
  //
  // #122079: two pastes of the SAME caption strip to identical tolerant
  // captions, so an untethered tolerant claim drops the SECOND paste's prompt
  // as "already represented" by the FIRST paste's committed row — an orphaned
  // error bubble. Only the same paste-ordinal is the same turn.
  const tailUserTolerantText = tailUserInNext ? attachmentTolerantUserText(chatMessageText(tailUserInNext)) : ''

  const captionOrdinal = (messages: ChatMessage[], target: ChatMessage): number =>
    messages
      .slice(0, messages.indexOf(target))
      .filter(
        message =>
          message.role === 'user' && attachmentTolerantUserText(chatMessageText(message)) === tailUserTolerantText
      ).length

  const tailCaptionOrdinal = tailUserInNext ? captionOrdinal(mergedNextMessages, tailUserInNext) : 0

  const matchesTailUserInNext = (candidate: ChatMessage): boolean =>
    Boolean(tailUserInNext) &&
    ((normalizedMessageText(candidate) === tailUserText &&
      (candidate.attachmentRefs ?? []).join('\n') === tailUserRefs) ||
      (tailUserInNext
        ? sameAttachmentTurn(tailUserInNext, candidate) &&
          captionOrdinal(currentMessages, candidate) === tailCaptionOrdinal
        : false))

  for (let index = 0; index < currentMessages.length; index += 1) {
    const message = currentMessages[index]

    if (message.role !== 'assistant' || !message.error || message.hidden || existingIds.has(message.id)) {
      continue
    }

    const hydratedId = hydratedIdFor(message)

    const twinIndex = storedFailedTurnIndex(mergedNextMessages, currentMessages, index, hydratedId)

    if (twinIndex === 'represented') {
      continue
    }

    if (twinIndex !== -1) {
      mergedNextMessages[twinIndex] = {
        ...mergedNextMessages[twinIndex],
        error: message.error,
        ...(message.errorSurface ? { errorSurface: message.errorSurface } : {}),
        pending: false
      }

      continue
    }

    preserveIds.add(message.id)

    for (let probe = index - 1; probe >= 0; probe -= 1) {
      const candidate = currentMessages[probe]

      if (candidate.hidden) {
        continue
      }

      if (candidate.role === 'user' && hydratedIdFor(candidate) === undefined && !matchesTailUserInNext(candidate)) {
        preserveIds.add(candidate.id)
      }

      break
    }
  }

  return preserveIds
}

function insertPreservedErrorRuns(
  mergedNextMessages: ChatMessage[],
  currentMessages: ChatMessage[],
  preserveIds: Set<string>
): ChatMessage[] {
  if (preserveIds.size === 0) {
    return mergedNextMessages
  }

  const hydratedIdFor: (message: ChatMessage) => string | undefined = hydratedIdResolver(mergedNextMessages)

  // Put each run of kept rows back after the refreshed row that preceded it
  // locally instead of below newer turns. When the refresh already fills that
  // gap with the same role/text sequence, the turn was stored under new ids.
  // A run with no refreshed successor stays trailing. #118002
  const label = (message: ChatMessage): string => `${message.role}:${normalizedMessageText(message)}`
  const runs: PreservedRun[] = []
  let anchor: string | undefined

  for (const message of currentMessages) {
    const open = runs.at(-1)?.after === anchor ? runs.at(-1) : undefined
    const hydratedId = preserveIds.has(message.id) ? undefined : hydratedIdFor(message)

    if (hydratedId !== undefined) {
      if (open) {
        open.before = hydratedId
      }

      anchor = hydratedId
    } else if (preserveIds.has(message.id)) {
      const kept = { ...message, pending: false }

      if (open) {
        open.rows.push(kept)
      } else {
        runs.push({ after: anchor, rows: [kept] })
      }
    }
  }

  const indexOf = (id?: string) => mergedNextMessages.findIndex(message => message.id === id)
  const keptAfter = new Map<string | undefined, ChatMessage[]>()

  for (const { after, before, rows } of runs) {
    const gap = before === undefined ? [] : mergedNextMessages.slice(indexOf(after) + 1, indexOf(before))

    if (gap.length && gap.map(label).join('\n') === rows.map(label).join('\n')) {
      continue
    }

    keptAfter.set(after, [...(keptAfter.get(after) ?? []), ...rows])
  }

  return spliceOlderPreservedRows(
    mergedNextMessages.flatMap(message => [message, ...(keptAfter.get(message.id) ?? [])]),
    keptAfter.get(undefined) ?? []
  )
}

export function preserveLocalAssistantErrors(
  nextMessages: ChatMessage[],
  currentMessages: ChatMessage[]
): ChatMessage[] {
  const reconciled: ChatMessage[] = keepMeasuredTurnLengths(
    reconcileLocalAssistantTimeline(nextMessages, currentMessages),
    currentMessages
  )

  const merged: ChatMessage[] = mergeStoredAssistantErrors(reconciled, currentMessages)
  const preserveIds: Set<string> = localAssistantErrorIdsToPreserve(merged, currentMessages)

  return insertPreservedErrorRuns(merged, currentMessages, preserveIds)
}

/**
 * A transcript line only this window drew, never stored: every renderer-made
 * `system` row (slash output and the /btw and /bg echoes, the btw.complete and
 * background.complete answers, fallback-switch, deferred-compress,
 * approval-timeout and self-improvement review notices). A stored row owns a
 * `rowId`, so no page read can bring one of these back.
 */
export function isLocalSystemNotice(message: ChatMessage): boolean {
  return message.role === 'system' && message.rowId === undefined && !message.asyncResultKind
}

/** Index in `messages` of the row `held` is, by id or stored row. */
function heldRowIndex(messages: ChatMessage[], held: ChatMessage): number {
  return messages.findIndex(
    message => message.id === held.id || (held.rowId !== undefined && message.rowId === held.rowId)
  )
}

/**
 * Re-graft client-local `system` notices (see `isLocalSystemNotice`):
 * refreshes rebuild from stored rows, which never carry them, so the notice
 * vanished on the next refresh (#126422). A notice keeps its place in front of
 * the next row the refreshed transcript still holds, so a /btw answer that
 * landed mid-turn survives the steer that puts later rows below it. Trailing
 * notices go at the end; one whose later rows the refresh no longer holds at
 * all (compaction, rewind) goes with them. Idempotent by id and text.
 */
export function preserveLocalSystemNotices(nextMessages: ChatMessage[], currentMessages: ChatMessage[]): ChatMessage[] {
  const nextIds = new Set(nextMessages.map(message => message.id))
  const nextTexts = new Set(nextMessages.map(message => chatMessageText(message).trim()))

  const missing = (message: ChatMessage) =>
    isLocalSystemNotice(message) && !nextIds.has(message.id) && !nextTexts.has(chatMessageText(message).trim())

  if (!currentMessages.some(missing)) {
    return nextMessages
  }

  const merged = [...nextMessages]
  let pending: ChatMessage[] = []
  // Leading part of `pending` already followed by a row the refresh dropped.
  let orphaned = 0

  for (const message of currentMessages) {
    if (missing(message)) {
      pending.push(message)

      continue
    }

    const at = pending.length ? heldRowIndex(merged, message) : -1

    if (at >= 0) {
      merged.splice(at, 0, ...pending)
      pending = []
      orphaned = 0
    } else if (message.role !== 'system') {
      orphaned = pending.length
    }
  }

  const trailing = pending.slice(orphaned)
  const preserved = trailing.length ? [...merged, ...trailing] : merged

  return preserved.length === nextMessages.length ? nextMessages : preserved
}

/** The row of `messages` that is `rows[at]` in the same turn: same row and same text, answering the same prompt.
 *  -1 when it is gone or changed, or when two rows could be it. */
function sameTurnRowIndex(messages: ChatMessage[], rows: ChatMessage[], at: number): number {
  const same = (a: ChatMessage | undefined, b: ChatMessage | undefined) =>
    a === b ||
    (a !== undefined &&
      b !== undefined &&
      a.role === b.role &&
      chatMessageText(a).trim() === chatMessageText(b).trim() &&
      (a.rowId === undefined || b.rowId === undefined || a.rowId === b.rowId))

  const promptOf = (list: ChatMessage[], index: number) =>
    list.slice(0, index + 1).findLast(message => message.role === 'user')

  const prompt = promptOf(rows, at)

  const found = messages.flatMap((message, index) =>
    same(message, rows[at]) && same(promptOf(messages, index), prompt) ? [index] : []
  )

  return found.length === 1 ? found[0] : -1
}

/**
 * The strict form of `preserveLocalSystemNotices`, for a history that may have changed while this window was not
 * looking (a reopened chat, a reconnect): a notice stays directly after the row it followed. When that row is gone
 * or changed (undo, edit, compaction) the notice goes with it, and it never moves below newer messages.
 */
export function keepNoticesOfUnchangedTurns(next: ChatMessage[], current: ChatMessage[]): ChatMessage[] {
  const known = new Set(next.flatMap(message => [message.id, chatMessageText(message).trim()]))
  const after = new Map<number, ChatMessage[]>()

  current.forEach((message, index) => {
    if (!isLocalSystemNotice(message) || known.has(message.id) || known.has(chatMessageText(message).trim())) {
      return
    }

    const anchor = current.slice(0, index).findLastIndex(row => row.role !== 'system')
    const first = current.find(row => row.role !== 'system')
    // In front of every message: it stays there while the chat still starts with the same one.
    const top = anchor < 0 && (first ? sameTurnRowIndex(next, current, current.indexOf(first)) === 0 : !next.length)
    const at = anchor < 0 ? -1 : sameTurnRowIndex(next, current, anchor)

    if (at >= 0 || top) {
      after.set(at, [...(after.get(at) ?? []), message])
    }
  })

  return after.size
    ? [...(after.get(-1) ?? []), ...next.flatMap((message, index) => [message, ...(after.get(index) ?? [])])]
    : next
}

export function branchGroupForUser(userMessage: ChatMessage): string {
  return `branch:${userMessage.id}`
}
