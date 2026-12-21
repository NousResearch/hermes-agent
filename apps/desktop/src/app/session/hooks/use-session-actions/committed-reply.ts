import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

import {
  compatibleToolArgs,
  conflictingPromptIdentity,
  conflictingTurnRow,
  hasPriorPrompt,
  isLiveTailRow,
  isPromptMessage,
  normalizedToolArgsText,
  optimisticUserMatchesSubmission,
  precedingPrompt,
  type ToolCallPart
} from './optimistic-user-dedup'
import { transcriptRowIds } from './pending-turn-identity'

/**
 * True when `next` is a pure forward extension of the previous *answer* text.
 * Empty previous answer never accepts a dump as an extension — that is how the
 * mid-turn inflight flat dump used to sandwich structured rows (#76444).
 */
export function isStrictAnswerTextExtension(next: string, previous: string): boolean {
  const n = next.trim()
  const p = previous.trim()

  if (!p || !n) {
    return false
  }

  return n.startsWith(p)
}

/** A folded tool-turn bubble's answer: its text after the last tool call. */
export function replyAfterLastTool(message: ChatMessage): string {
  const lastTool = message.parts.findLastIndex(part => part.type === 'tool-call')

  return chatMessageText({ ...message, parts: message.parts.slice(lastTool + 1) })
}

/** Text of the response that follows a folded tool round, not the commentary before it. */
export function lastFoldedResponseText(message: ChatMessage): string {
  let afterTool = false
  let text = ''

  for (const part of message.parts) {
    if (part.type === 'tool-call') {
      afterTool = true
      text = ''

      continue
    }

    if (afterTool && part.type === 'text') {
      text = textWithoutReferenceLines(part.text).trim()
    }
  }

  return afterTool ? text : ''
}

const spokenText = (message: ChatMessage) =>
  message.parts
    .flatMap(part => (part.type === 'text' ? [part.text] : []))
    .join(' ')
    .replace(/\s+/g, ' ')

/**
 * The part of a committed bubble a live row is held to. A live row that opens
 * on a tool call began where a seal (interim narration) cut the turn, while
 * history folds narration, tools and answer into one bubble: read that bubble
 * from the same call on (call ids are unique to the turn). Null when the
 * bubble does not hold that call.
 */
function committedFrom(message: ChatMessage, live: ChatMessage): ChatMessage | null {
  const opening = live.parts[0]

  if (opening?.type !== 'tool-call') {
    return message
  }

  const at = message.parts.findIndex(part => part.type === 'tool-call' && part.toolCallId === opening.toolCallId)

  return opening.toolCallId && at >= 0 ? { ...message, parts: message.parts.slice(at) } : null
}

/**
 * Whether a committed bubble already holds the reply a stale live snapshot was
 * streaming. History folds a tool turn's narration, tools and answer into one
 * bubble while the snapshot carries the turn's whole text, so compare the
 * bubble's text with whitespace collapsed. The bubble must end in a reply: a
 * mid-turn commit ends on a tool call and the turn is still running.
 */
export function committedReplyCovers(message: ChatMessage, snapshot: string): boolean {
  return (
    Boolean(replyAfterLastTool(message).trim()) &&
    isStrictAnswerTextExtension(spokenText(message), snapshot.replace(/\s+/g, ' '))
  )
}

const identifiedToolCalls = (message: ChatMessage): ToolCallPart[] =>
  message.parts.filter((part): part is ToolCallPart => part.type === 'tool-call' && Boolean(part.toolCallId))

const sameIdentifiedTool = (a: ToolCallPart, b: ToolCallPart): boolean =>
  a.toolCallId === b.toolCallId && (!a.toolName || !b.toolName || a.toolName === b.toolName)

const toolCallsSubset = (
  subset: ToolCallPart[],
  superset: ToolCallPart[],
  requireResults = false,
  requireCompatibleArgs = false
): boolean => {
  const pool = [...superset]
  const ordered =
    requireResults || requireCompatibleArgs
      ? [...subset].sort(
          (a, b) =>
            Number(requireResults && b.result !== undefined) - Number(requireResults && a.result !== undefined) ||
            Number(requireCompatibleArgs && Boolean(normalizedToolArgsText(b))) -
              Number(requireCompatibleArgs && Boolean(normalizedToolArgsText(a)))
        )
      : subset

  return ordered.every(part => {
    const partArgs = requireCompatibleArgs ? normalizedToolArgsText(part) : ''
    const eligible = (candidate: ToolCallPart, exactArgs: boolean) =>
      sameIdentifiedTool(part, candidate) &&
      (!requireResults || part.result === undefined || candidate.result !== undefined) &&
      (!requireCompatibleArgs ||
        (exactArgs ? normalizedToolArgsText(candidate) === partArgs : compatibleToolArgs(part, candidate)))
    const exact = partArgs ? pool.findIndex(candidate => eligible(candidate, true)) : -1
    const idx = exact >= 0 ? exact : pool.findIndex(candidate => eligible(candidate, false))

    if (idx < 0) {
      return false
    }

    pool.splice(idx, 1)

    return true
  })
}

/** True when `local` carries every identified tool call of `authoritative` (same id and compatible name).
 *  With `requireResults`, a call already answered in `authoritative` must also be answered in `local`
 *  so an older waiting live copy never masks a committed tool result. */
export function coversCommittedTools(
  local: ChatMessage,
  authoritative: ChatMessage,
  requireResults = false,
  requireCompatibleArgs = false
): boolean {
  const authoritativeTools = identifiedToolCalls(authoritative)

  return (
    authoritativeTools.length > 0 &&
    toolCallsSubset(authoritativeTools, identifiedToolCalls(local), requireResults, requireCompatibleArgs)
  )
}

/**
 * #80151: the store's flat projection and the streamed parts join the same
 * segments with different separators (blank lines around folded tool rounds,
 * reference lines), so byte-prefix pairing misses the same turn. Compare the
 * answer text with reference lines stripped and separators folded away.
 */
const foldAnswerTextForCompare = (text: string): string => textWithoutReferenceLines(text).replace(/\s+/g, '')

/**
 * #80151: may a still-pending local stream claim a COMMITTED row whose answer
 * text the stream provably holds? With the turn proven by shared tool-call
 * ids (call ids are unique to the turn), the committed text is the mid-turn
 * segment the store flushed — it must be one of the stream's own folded text
 * segments, or a prefix of one (a mid-segment flush). Without that proof the
 * whole folded answer must strictly extend the committed text, mirroring the
 * live-shell prefix rule. An empty-text committed row without identified tool
 * calls is never claimable here: empty prose alone carries no identity
 * (#114543), whereas a prose-less tool-only fold whose tool calls all stream
 * locally belongs to this running turn; the settled-final shell case is
 * preserveLocalPendingTurnMessages' own rule (#123047).
 */
export const streamedAnswerHoldsCommittedText = (
  local: ChatMessage,
  authoritative: ChatMessage,
  requireCompatibleArgs = false
): boolean => {
  const foldedAuthoritative = foldAnswerTextForCompare(chatMessageText(authoritative))

  if (coversCommittedTools(local, authoritative, !foldedAuthoritative.length, requireCompatibleArgs)) {
    return (
      !foldedAuthoritative.length ||
      local.parts.some(
        part => part.type === 'text' && foldAnswerTextForCompare(part.text).startsWith(foldedAuthoritative)
      )
    )
  }

  if (!foldedAuthoritative.length) {
    return false
  }

  const foldedLocal = foldAnswerTextForCompare(chatMessageText(local))

  return foldedLocal.length > foldedAuthoritative.length && foldedLocal.startsWith(foldedAuthoritative)
}

function sameToolOnlyTurn(stored: ChatMessage, live: ChatMessage, requireCompatibleArgs = false): boolean {
  if (spokenText(stored).trim() || spokenText(live).trim()) {
    return false
  }

  return (
    coversCommittedTools(live, stored, false, requireCompatibleArgs) ||
    coversCommittedTools(stored, live, false, requireCompatibleArgs)
  )
}

export interface MergeToolOnlyOptions {
  /** True when `stored` comes from a prompt-less truncated tail page so fewer
   *  repeated occurrences align to the suffix of `live` instead of the prefix,
   *  and contradictory non-empty tool arguments cannot form an unanchored match. */
  storedTruncated?: boolean
}

const sameToolResult = (a: unknown, b: unknown): boolean => {
  if (Object.is(a, b)) {
    return true
  }

  try {
    return JSON.stringify(a) === JSON.stringify(b)
  } catch {
    return false
  }
}

const sameIdentifiedToolWithArgs = (a: ToolCallPart, b: ToolCallPart): boolean =>
  sameIdentifiedTool(a, b) && compatibleToolArgs(a, b)

const sameIdentifiedToolWithExactArgs = (a: ToolCallPart, b: ToolCallPart): boolean => {
  const aArgs = normalizedToolArgsText(a)

  return sameIdentifiedTool(a, b) && Boolean(aArgs) && aArgs === normalizedToolArgsText(b)
}

const sameIdentifiedToolWithOneWildcard = (a: ToolCallPart, b: ToolCallPart): boolean =>
  sameIdentifiedTool(a, b) && Boolean(normalizedToolArgsText(a)) !== Boolean(normalizedToolArgsText(b))

const sameIdentifiedToolWithArgsAndResult = (a: ToolCallPart, b: ToolCallPart): boolean =>
  sameIdentifiedToolWithArgs(a, b) &&
  (a.result === undefined || b.result === undefined || sameToolResult(a.result, b.result))

function findToolSlice(
  target: ToolCallPart[],
  source: ToolCallPart[],
  preferSuffix: boolean,
  matches: (a: ToolCallPart, b: ToolCallPart) => boolean
): null | number[] {
  const maxStart = target.length - source.length

  for (let step = 0; step <= maxStart; step += 1) {
    const start = preferSuffix ? maxStart - step : step

    if (source.every((part, offset) => matches(target[start + offset], part))) {
      return source.map((_, offset) => start + offset)
    }
  }

  return null
}

function findToolSubsequence(
  target: ToolCallPart[],
  source: ToolCallPart[],
  preferSuffix: boolean,
  matches: (a: ToolCallPart, b: ToolCallPart) => boolean
): null | number[] {
  const paired = new Array<number>(source.length)
  const step = preferSuffix ? -1 : 1
  let cursor = preferSuffix ? target.length - 1 : 0

  for (let count = 0; count < source.length; count += 1) {
    const i = preferSuffix ? source.length - 1 - count : count

    while (cursor >= 0 && cursor < target.length && !matches(target[cursor], source[i])) {
      cursor += step
    }

    if (cursor < 0 || cursor >= target.length) {
      return null
    }

    paired[i] = cursor
    cursor += step
  }

  return paired
}

function findToolGreedy(
  target: ToolCallPart[],
  source: ToolCallPart[],
  preferSuffix: boolean,
  matchers: ((a: ToolCallPart, b: ToolCallPart) => boolean)[]
): number[] {
  const used = new Set<number>()
  const paired = new Array<number>(source.length).fill(-1)
  const step = preferSuffix ? -1 : 1

  for (const matches of matchers) {
    for (let count = 0; count < source.length; count += 1) {
      const i = preferSuffix ? source.length - 1 - count : count

      if (paired[i] >= 0) {
        continue
      }

      for (let j = preferSuffix ? target.length - 1 : 0; j >= 0 && j < target.length; j += step) {
        if (!used.has(j) && matches(target[j], source[i])) {
          used.add(j)
          paired[i] = j
          break
        }
      }
    }
  }

  return paired
}

function alignToolCalls(
  target: ToolCallPart[],
  source: ToolCallPart[],
  preferSuffix: boolean,
  requireCompatibleArgs = false
): number[] {
  const matchers = [
    ...(preferSuffix ? [sameIdentifiedToolWithArgsAndResult] : []),
    sameIdentifiedToolWithArgs,
    ...(requireCompatibleArgs ? [] : [sameIdentifiedTool])
  ]

  for (const matches of matchers) {
    const aligned =
      findToolSlice(target, source, preferSuffix, matches) ?? findToolSubsequence(target, source, preferSuffix, matches)

    if (aligned) {
      return aligned
    }
  }

  return findToolGreedy(
    target,
    source,
    preferSuffix,
    requireCompatibleArgs
      ? [sameIdentifiedToolWithExactArgs, sameIdentifiedToolWithOneWildcard, sameIdentifiedToolWithArgs]
      : [sameIdentifiedTool]
  )
}

function withCompletedToolResults(
  target: ChatMessage,
  source: ChatMessage,
  preferSuffix = false,
  requireCompatibleArgs = false
): ChatMessage {
  const sourceTools = identifiedToolCalls(source)

  if (!sourceTools.some(part => part.result !== undefined)) {
    return target
  }

  const targetEntries = target.parts.flatMap((part, partIndex) =>
    part.type === 'tool-call' && part.toolCallId ? [{ part, partIndex }] : []
  )

  if (!targetEntries.some(entry => entry.part.result === undefined)) {
    return target
  }

  const paired = alignToolCalls(
    targetEntries.map(entry => entry.part),
    sourceTools,
    preferSuffix,
    requireCompatibleArgs
  )
  const replacements = new Map<number, ToolCallPart>()

  paired.forEach((targetIndex, sourceIndex) => {
    const sourcePart = sourceTools[sourceIndex]

    if (targetIndex < 0 || sourcePart.result === undefined) {
      return
    }

    const entry = targetEntries[targetIndex]

    if (entry.part.result === undefined) {
      const keepArgs = !normalizedToolArgsText(sourcePart) && Boolean(normalizedToolArgsText(entry.part))
      const keepSourceRowId = entry.part.sourceRowId !== undefined && sourcePart.sourceRowId === undefined

      replacements.set(
        entry.partIndex,
        keepArgs || keepSourceRowId
          ? {
              ...sourcePart,
              ...(keepArgs ? { args: entry.part.args, argsText: entry.part.argsText } : {}),
              ...(keepSourceRowId ? { sourceRowId: entry.part.sourceRowId } : {})
            }
          : sourcePart
      )
    }
  })

  if (!replacements.size) {
    return target
  }

  return {
    ...target,
    parts: target.parts.map((part, index) => replacements.get(index) ?? part)
  }
}

const canMergeToolOnly = (live: ChatMessage, stored: ChatMessage, requireCompatibleArgs = false): boolean =>
  live.role === 'assistant' &&
  stored.role === 'assistant' &&
  !live.error &&
  !stored.error &&
  sameToolOnlyTurn(stored, live, requireCompatibleArgs)

/** Merge two prose-less tool-only rows of the same turn under `live.id`, keeping
 *  the superset of tool calls and filling any unanswered call from a completed
 *  match on the other side so neither REST nor WS reverts a finished tool. */
export function mergeToolOnlyTurn(
  live: ChatMessage,
  stored: ChatMessage,
  options: MergeToolOnlyOptions = {}
): ChatMessage | null {
  const requireCompatibleArgs = Boolean(options.storedTruncated)

  if (!canMergeToolOnly(live, stored, requireCompatibleArgs)) {
    return null
  }

  return coversCommittedTools(live, stored, false, requireCompatibleArgs)
    ? withCompletedToolResults(live, stored, requireCompatibleArgs, requireCompatibleArgs)
    : withCompletedToolResults({ ...live, parts: stored.parts }, live, false, requireCompatibleArgs)
}

export const mergeExistingToolOnlyRow = (
  current: ChatMessage,
  existing: ChatMessage,
  options?: MergeToolOnlyOptions
): ChatMessage => mergeToolOnlyTurn(current, existing, options) ?? current

const sameDurableFold = (local: ChatMessage, authoritative: ChatMessage): boolean => {
  if (isLiveTailRow(authoritative)) {
    return false
  }

  const localIds = transcriptRowIds(local)
  const authoritativeIds = transcriptRowIds(authoritative)

  if (localIds.length || authoritativeIds.length) {
    return (
      localIds.length > 0 &&
      ((local.rowId !== undefined && authoritative.rowId !== undefined && local.rowId === authoritative.rowId) ||
        localIds.every(id => authoritativeIds.includes(id)))
    )
  }

  return !isLiveTailRow(local) && Boolean(local.id) && local.id === authoritative.id
}

/** Backfill completed tool results between matching prose-less tool-only rows
 *  during durable reconciliation while preserving `authoritative`'s id, row
 *  identity, and liveness. Non-pending rows match only on proven durable
 *  identity so repeat refreshes of the same fold keep backfilled results
 *  without bleeding across distinct turns. Returns null when unmatched or unchanged. */
export function mergeAuthoritativeToolOnlyRow(
  local: ChatMessage,
  authoritative: ChatMessage,
  options: MergeToolOnlyOptions = {}
): ChatMessage | null {
  const requireCompatibleArgs = Boolean(options.storedTruncated)

  if (
    (local.pending !== true && !sameDurableFold(local, authoritative)) ||
    !canMergeToolOnly(local, authoritative, requireCompatibleArgs)
  ) {
    return null
  }

  const merged = coversCommittedTools(authoritative, local, false, requireCompatibleArgs)
    ? withCompletedToolResults(authoritative, local, false, requireCompatibleArgs)
    : withCompletedToolResults(
        { ...authoritative, parts: local.parts },
        authoritative,
        requireCompatibleArgs,
        requireCompatibleArgs
      )

  return merged.parts === authoritative.parts ? null : merged
}

const indexDurableAssistants = (previousMessages: ChatMessage[], excludedMessage?: ChatMessage) => {
  const byRowId = new Map<number, number[]>()
  const byId = new Map<string, number>()

  previousMessages.forEach((message, index) => {
    if (message === excludedMessage || message.role !== 'assistant' || message.error) {
      return
    }

    const rowIds = transcriptRowIds(message)

    if (rowIds.length) {
      for (const rowId of new Set(rowIds)) {
        const indices = byRowId.get(rowId) ?? []
        indices.push(index)
        byRowId.set(rowId, indices)
      }
    } else if (!isLiveTailRow(message) && message.id) {
      byId.set(message.id, index)
    }
  })

  return { byId, byRowId }
}

/** Build a durable-identity lookup over `previousMessages` so reconcilers retain
 *  backfilled tool results across repeat refreshes even when ordinals shift. */
export function createDurableToolOnlyRetainer(
  previousMessages: ChatMessage[],
  nextMessages: ChatMessage[],
  excludedMessage?: ChatMessage
): <T extends ChatMessage | null>(authoritative: ChatMessage, nextIndex: number, fallback: T) => ChatMessage | T {
  const { byId, byRowId } = indexDurableAssistants(previousMessages, excludedMessage)

  return (authoritative, nextIndex, fallback) => {
    if (
      (!byRowId.size && !byId.size) ||
      isLiveTailRow(authoritative) ||
      authoritative.role !== 'assistant' ||
      authoritative.error
    ) {
      return fallback
    }

    const rowIds = transcriptRowIds(authoritative)
    const matchIndex = rowIds.length
      ? [...new Set(rowIds)]
          .flatMap(rowId => byRowId.get(rowId) ?? [])
          .find(
            index =>
              sameDurableFold(previousMessages[index], authoritative) &&
              !conflictingTurnRow(previousMessages, index, nextMessages, nextIndex)
          )
      : authoritative.id
        ? byId.get(authoritative.id)
        : undefined

    if (matchIndex === undefined || conflictingTurnRow(previousMessages, matchIndex, nextMessages, nextIndex)) {
      return fallback
    }

    return (
      mergeAuthoritativeToolOnlyRow(previousMessages[matchIndex], authoritative, {
        storedTruncated: !hasPriorPrompt(nextMessages, nextIndex)
      }) ?? fallback
    )
  }
}

/** Apply durable tool-result retention directly over `nextMessages` before the
 *  acknowledged-boundary skip so background refreshes never revert backfilled folds. */
export function retainDurableToolOnlyRows(
  nextMessages: ChatMessage[],
  previousMessages: ChatMessage[],
  excludedMessage?: ChatMessage
): ChatMessage[] {
  const retain = createDurableToolOnlyRetainer(previousMessages, nextMessages, excludedMessage)
  let updated: ChatMessage[] | null = null

  nextMessages.forEach((message, index) => {
    const retained = retain(message, index, message)

    if (retained !== message) {
      updated ??= [...nextMessages]
      updated[index] = retained
    }
  })

  return updated ?? nextMessages
}

function matchSubmissionTurnToolOnly(
  message: ChatMessage,
  previousMessages: ChatMessage[],
  index: number,
  nextMessages: ChatMessage[],
  candidates: ChatMessage[],
  replacements: Map<string, ChatMessage>
): { id: string; row: ChatMessage | null } | null {
  if (message.pending !== true || message.error) {
    return null
  }

  const localPrompt = precedingPrompt(previousMessages, index)

  if (!localPrompt) {
    return null
  }

  const anchors = nextMessages.flatMap((row, at) => (optimisticUserMatchesSubmission(localPrompt, row) ? [at] : []))

  if (anchors.length !== 1) {
    return null
  }

  const anchor = anchors[0]
  const nextPrompt = nextMessages.findIndex((row, at) => at > anchor && isPromptMessage(row))
  const candidateSet = new Set(candidates)
  const matches = nextMessages
    .slice(anchor + 1, nextPrompt < 0 ? undefined : nextPrompt)
    .filter(
      row =>
        row.role === 'assistant' &&
        !isLiveTailRow(row) &&
        !row.error &&
        candidateSet.has(row) &&
        sameToolOnlyTurn(row, message)
    )

  if (matches.length !== 1) {
    return null
  }

  const fold = matches[0]

  return { id: fold.id, row: mergeAuthoritativeToolOnlyRow(message, replacements.get(fold.id) ?? fold) }
}

/** Handle a pending assistant whose ordinal pairing missed: first merge a unique
 *  matching tool-only fold inside its exact submission turn before empty-text
 *  equality can drop it, then fall back to settled-text coverage/extension. */
export function absorbUnpairedPendingAssistant(params: {
  candidates: ChatMessage[]
  index: number
  message: ChatMessage
  nextMessages: ChatMessage[]
  previousMessages: ChatMessage[]
  replacements: Map<string, ChatMessage>
  wrapPrefix: (local: ChatMessage, committed: ChatMessage) => ChatMessage
}): boolean {
  const { candidates, index, message, nextMessages, previousMessages, replacements, wrapPrefix } = params
  const mergedTool = matchSubmissionTurnToolOnly(
    message,
    previousMessages,
    index,
    nextMessages,
    candidates,
    replacements
  )

  if (mergedTool) {
    if (mergedTool.row) {
      replacements.set(mergedTool.id, mergedTool.row)
    }

    return true
  }

  const nextText = textWithoutReferenceLines(chatMessageText(message))

  if (
    candidates.some(
      candidate =>
        candidate.role === 'assistant' &&
        !isLiveTailRow(candidate) &&
        (textWithoutReferenceLines(chatMessageText(candidate)) === nextText ||
          isStrictAnswerTextExtension(textWithoutReferenceLines(chatMessageText(candidate)), nextText))
    )
  ) {
    return true
  }

  const committedPrefix = candidates.find(
    candidate =>
      candidate.role === 'assistant' &&
      !isLiveTailRow(candidate) &&
      isStrictAnswerTextExtension(nextText, textWithoutReferenceLines(chatMessageText(candidate)))
  )

  if (committedPrefix) {
    // Keep the COMMITTED id so the merged row stays addressable as that durable row.
    replacements.set(committedPrefix.id, { ...wrapPrefix(message, committedPrefix), id: committedPrefix.id })

    return true
  }

  return false
}

export function conflictingToolOnlyTurn(a: ChatMessage, b: ChatMessage, options: MergeToolOnlyOptions = {}): boolean {
  return (
    !spokenText(a).trim() &&
    !spokenText(b).trim() &&
    identifiedToolCalls(a).length > 0 &&
    identifiedToolCalls(b).length > 0 &&
    !sameToolOnlyTurn(b, a, Boolean(options.storedTruncated))
  )
}

const promptText = (message: ChatMessage | undefined) =>
  message ? textWithoutReferenceLines(chatMessageText(message)).trim() : ''

/**
 * Where a transcript page already commits a still-streaming live reply, or -1.
 *
 * A re-attach reads the persisted page over REST while the turn's events ride
 * the socket, so the page can carry the turn's final row before its
 * `message.complete` reaches the live row. Placing the live row beside that
 * bubble paints the reply twice until the completion lands. The live row keeps
 * the turn: its late deltas and the completion still find it by id, while a
 * dropped live row would be re-seeded by the next delta. So it takes the
 * committed bubble's place. `committedNew` admits only page bubbles that are
 * new since the baseline and not themselves live; the bubble must follow the
 * live row's own prompt, end in a reply, and say at least what the live row
 * says. A live row still short of the stored text (its tail lost to a
 * reconnect, or still in flight) is the same reply: see livePlaceOnCommittedPage.
 */
export function pageReplyCommittingLiveRow(
  page: ChatMessage[],
  committedNew: (message: ChatMessage) => boolean,
  live: ChatMessage,
  liveMessages: ChatMessage[]
): number {
  if (live.role !== 'assistant' || live.pending !== true || live.error || !isLiveTailReplyId(live.id)) {
    return -1
  }

  const ownPrompt = liveMessages.slice(0, liveMessages.indexOf(live)).findLast(message => message.role === 'user')
  const pagePrompt = page.findLastIndex(message => message.role === 'user')

  const samePrompt =
    ownPrompt !== undefined &&
    pagePrompt >= 0 &&
    (optimisticUserMatchesSubmission(ownPrompt, page[pagePrompt]) ||
      (!conflictingPromptIdentity(ownPrompt, page[pagePrompt]) &&
        Boolean(promptText(ownPrompt)) &&
        promptText(ownPrompt) === promptText(page[pagePrompt])))

  if (!samePrompt) {
    return -1
  }

  const said = spokenText(live).trim()

  return page.findIndex((message, index) => {
    if (!(index > pagePrompt && message.role === 'assistant' && committedNew(message))) {
      return false
    }

    if (sameToolOnlyTurn(message, live)) {
      return true
    }

    const stored = committedFrom(message, live)

    return stored !== null && committedReplyCovers(stored, said) && extendsBetweenWords(spokenText(stored).trim(), said)
  })
}

const WORD_CHAR = /[\p{L}\p{N}_]/u

/**
 * Whether `stored` continues `said` between two words. Model tokens mostly
 * start at a word, so a live row cut mid-stream nearly always ends where one
 * ends; a cut inside a word ('A8' against 'A8x ...') is where an unrelated
 * reply sharing a short prefix looks like this one. Such a row keeps its own
 * bubble until its completion, as before the stored body could be adopted.
 */
function extendsBetweenWords(stored: string, said: string): boolean {
  const next = stored.charAt(said.length)

  return !next || !WORD_CHAR.test(next) || !WORD_CHAR.test(said.charAt(said.length - 1))
}

// Raw text, as the stream sent it: a rendered MEDIA card keeps its tag in `mediaSource`.
const rawText = (parts: ChatMessage['parts']) =>
  parts.flatMap(part => (part.type === 'text' ? [part.mediaSource ?? part.text] : [])).join('')

const rawTextAfterLastTool = (parts: ChatMessage['parts']) =>
  rawText(parts.slice(parts.findLastIndex(part => part.type === 'tool-call') + 1))

/** What the stored reply already shows past the text the live row streamed, '' when unknown. */
function storedTailPast(stored: string, streamed: string): string {
  const shown = stored.trimStart()
  const said = streamed.trim()

  if (!shown.startsWith(said)) {
    return ''
  }

  const rest = shown.slice(said.length)
  const trailing = streamed.slice(streamed.trimEnd().length)

  return rest.startsWith(trailing) ? rest.slice(trailing.length) : rest
}

/**
 * The live row with the stored body. The stream has not finished sending what
 * that body holds past the live text: those deltas (queued, or still on the
 * wire past the segment cursor) would append it a second time, and the
 * completion that repairs the bubble may be lost to the same reconnect. The
 * tail part records that text in the stream's raw form and the segment offset
 * it reaches, and appendAssistantTextPart drops deltas that repeat it.
 */
function adoptStoredReply(live: ChatMessage, stored: ChatMessage): ChatMessage {
  const parts = [...stored.parts]
  const tail = parts.at(-1)
  const covered = tail?.type === 'text' ? storedTailPast(rawText([tail]), rawTextAfterLastTool(live.parts)) : ''

  // The live row's raw text is what the stream sent of this segment, so the
  // covered tail ends at that offset plus its own length.
  if (tail && covered) {
    parts[parts.length - 1] = {
      ...tail,
      storedTail: { end: rawText(live.parts).length + covered.length, text: covered }
    }
  }

  return { ...live, parts }
}

/**
 * The committed bubble a live row replaces, and the row that stands there: the
 * live row, so the turn's late deltas and its completion still find it by id.
 * A live row short of the stored reply takes the stored body, because its tail
 * may never arrive (a completion lost to a reconnect). Keeping both bubbles
 * instead painted the reply twice until the completion landed.
 */
export function livePlaceOnCommittedPage(
  page: ChatMessage[],
  committedNew: (message: ChatMessage) => boolean,
  live: ChatMessage,
  liveMessages: ChatMessage[]
): { index: number; row: ChatMessage } | null {
  const index = pageReplyCommittingLiveRow(page, committedNew, live, liveMessages)

  if (index < 0) {
    return null
  }

  const stored = page[index]
  const toolMerged = mergeToolOnlyTurn(live, stored)

  if (toolMerged) {
    return { index, row: toolMerged }
  }

  return { index, row: spokenText(stored).trim() === spokenText(live).trim() ? live : adoptStoredReply(live, stored) }
}
