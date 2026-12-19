import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

import { optimisticUserMatchesSubmission } from './optimistic-user-dedup'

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

type ToolCallPart = Extract<ChatMessage['parts'][number], { type: 'tool-call' }>

const identifiedToolCalls = (message: ChatMessage): ToolCallPart[] =>
  message.parts.filter((part): part is ToolCallPart => part.type === 'tool-call' && Boolean(part.toolCallId))

const sameIdentifiedTool = (a: ToolCallPart, b: ToolCallPart): boolean =>
  a.toolCallId === b.toolCallId && (!a.toolName || !b.toolName || a.toolName === b.toolName)

const toolCallsSubset = (subset: ToolCallPart[], superset: ToolCallPart[], requireResults = false): boolean => {
  const pool = [...superset]
  const ordered = requireResults
    ? [...subset.filter(part => part.result !== undefined), ...subset.filter(part => part.result === undefined)]
    : subset

  return ordered.every(part => {
    const idx = pool.findIndex(
      candidate =>
        sameIdentifiedTool(part, candidate) &&
        (!requireResults || part.result === undefined || candidate.result !== undefined)
    )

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
export function coversCommittedTools(local: ChatMessage, authoritative: ChatMessage, requireResults = false): boolean {
  const authoritativeTools = identifiedToolCalls(authoritative)

  return (
    authoritativeTools.length > 0 && toolCallsSubset(authoritativeTools, identifiedToolCalls(local), requireResults)
  )
}

function sameToolOnlyTurn(stored: ChatMessage, live: ChatMessage): boolean {
  if (spokenText(stored).trim() || spokenText(live).trim()) {
    return false
  }

  return coversCommittedTools(live, stored) || coversCommittedTools(stored, live)
}

function withCompletedToolResults(target: ChatMessage, source: ChatMessage): ChatMessage {
  const remaining = identifiedToolCalls(source).filter(part => part.result !== undefined)

  if (!remaining.length) {
    return target
  }

  for (const part of identifiedToolCalls(target)) {
    if (part.result !== undefined) {
      const idx = remaining.findIndex(candidate => sameIdentifiedTool(part, candidate))

      if (idx >= 0) {
        remaining.splice(idx, 1)
      }
    }
  }

  if (!remaining.length) {
    return target
  }

  let updated = false

  const parts = target.parts.map(part => {
    if (part.type !== 'tool-call' || part.result !== undefined) {
      return part
    }

    const idx = remaining.findIndex(candidate => sameIdentifiedTool(part, candidate))

    if (idx < 0) {
      return part
    }

    updated = true

    return remaining.splice(idx, 1)[0]
  })

  return updated ? { ...target, parts } : target
}

/** Merge two prose-less tool-only rows of the same turn under `live.id`, keeping
 *  the superset of tool calls and filling any unanswered call from a completed
 *  match on the other side so neither REST nor WS reverts a finished tool. */
export function mergeToolOnlyTurn(live: ChatMessage, stored: ChatMessage): ChatMessage | null {
  if (
    live.role !== 'assistant' ||
    stored.role !== 'assistant' ||
    live.error ||
    stored.error ||
    !sameToolOnlyTurn(stored, live)
  ) {
    return null
  }

  return coversCommittedTools(live, stored)
    ? withCompletedToolResults(live, stored)
    : withCompletedToolResults({ ...live, parts: stored.parts }, live)
}

export const mergeExistingToolOnlyRow = (current: ChatMessage, existing: ChatMessage): ChatMessage =>
  mergeToolOnlyTurn(current, existing) ?? current

export function conflictingToolOnlyTurn(a: ChatMessage, b: ChatMessage): boolean {
  return (
    !spokenText(a).trim() &&
    !spokenText(b).trim() &&
    identifiedToolCalls(a).length > 0 &&
    identifiedToolCalls(b).length > 0 &&
    !sameToolOnlyTurn(b, a)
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
      (Boolean(promptText(ownPrompt)) && promptText(ownPrompt) === promptText(page[pagePrompt])))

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
