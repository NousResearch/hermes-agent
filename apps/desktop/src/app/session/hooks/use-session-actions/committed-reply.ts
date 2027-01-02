import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { withoutCoveredAssistantPrefix } from '@/lib/chat-messages/coverage'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

import { isLiveTailRow } from './optimistic-user-dedup'
import { finalReplyRowId, transcriptRowIds } from './pending-turn-identity'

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

/**
 * A history read can end at the tool round while message.complete already
 * holds the answer. The receipt ties that fold to this turn, not a repeated
 * prompt. Keep the part past the shared tool, never another copy of the tool.
 */
export function settledReplyPastTool(page: ChatMessage[], live: ChatMessage): ChatMessage | null {
  const receipt = live.persistedTurn

  if (!receipt?.final_assistant_row_id || live.pending || live.interim || live.error || !isLiveTailReplyId(live.id)) {
    return null
  }

  const fold = page.findLast(row => row.role === 'user' || (row.role === 'assistant' && !isLiveTailRow(row)))

  if (
    fold?.role !== 'assistant' ||
    !fold.parts.some(
      part =>
        part.type === 'tool-call' &&
        // A turn that opens on its tool call hydrates into a bubble with no row of its own.
        (fold.rowId === undefined
          ? live.parts.some(own => own.type === 'tool-call' && own.toolCallId === part.toolCallId)
          : receipt.row_ids.includes(fold.rowId))
    ) ||
    transcriptRowIds(fold).includes(receipt.final_assistant_row_id) ||
    replyAfterLastTool(fold).trim() ||
    !replyAfterLastTool(live).trim()
  ) {
    return null
  }

  const stored = committedFrom(fold, live)
  const tail = stored && withoutCoveredAssistantPrefix([stored], [live])[0]

  if (!tail || tail === live) {
    return live
  }

  // The original bubble can address the opening row. Once split, that row
  // stays with the fold, its reaction too, and the answer owns its own receipt id.
  const rowId = receipt.final_assistant_row_id
  const reactedAbove = tail.reactionRowId !== undefined && tail.reactionRowId !== rowId

  return { ...tail, rowId, ...(reactedAbove ? { reactions: undefined, reactionRowId: undefined } : {}) }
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

const foldedAnswer = (message: ChatMessage) =>
  textWithoutReferenceLines(replyAfterLastTool(message)).replace(/\s+/g, ' ').trim()

/**
 * Whether the page makes a durably completed live reply redundant: it holds the
 * reply's final row, starts after it (older history brings it back), or carries
 * the answer under the newer row id a compaction gave it (#117867). A page that
 * merely reaches past the reply's row number proves none of that, and the live
 * row can then be the only copy on screen (#168519). The row is the receipt's
 * final one: a refresh mid-turn addresses the live bubble by its first row.
 */
export function pageAccountsForReply(page: ChatMessage[], storedRowIds: Set<number>, live: ChatMessage): boolean {
  const finalRowId = finalReplyRowId(live)

  if (live.durableComplete !== true || finalRowId === undefined || ![...storedRowIds].some(id => id >= finalRowId)) {
    return false
  }

  if (storedRowIds.has(finalRowId) || ![...storedRowIds].some(id => id < finalRowId)) {
    return true
  }

  const answer = foldedAnswer(live)

  return page.some(row => {
    if (row.role !== 'assistant' || isLiveTailRow(row) || !transcriptRowIds(row).some(id => id > finalRowId)) {
      return false
    }

    const stored = foldedAnswer(row)

    return (
      stored === answer || isStrictAnswerTextExtension(stored, answer) || isStrictAnswerTextExtension(answer, stored)
    )
  })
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

/**
 * A settled live-tail reply the backend has not committed yet is the only
 * copy of that reply and must survive a stale refreshed page (#121613).
 * Stream-id rows already count as pending; this covers the settled rows that
 * do not (an interim id the completion settled onto, or an appended
 * `assistant-<ts>` bubble). Only the single newest row is guarded: anything
 * with a newer local row after it (stale compression history, a superseded
 * segment, the next turn's stream) belongs to the reconcile paths. Interim,
 * hidden, and persisted rows stay out for the same reason: superseded
 * interims, invisible rows, and fetchable rows are not the live tail.
 */
export function isSettledUnpersistedTail(messages: ChatMessage[], index: number): boolean {
  const message = messages[index]

  return (
    index === messages.length - 1 &&
    message.role === 'assistant' &&
    message.pending !== true &&
    message.interim !== true &&
    message.hidden !== true &&
    message.rowId === undefined &&
    chatMessageText(message).trim() !== ''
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

  if (pagePrompt < 0 || !promptText(ownPrompt) || promptText(ownPrompt) !== promptText(page[pagePrompt])) {
    return -1
  }

  const said = spokenText(live).trim()

  return page.findIndex((message, index) => {
    const stored =
      index > pagePrompt && message.role === 'assistant' && committedNew(message) ? committedFrom(message, live) : null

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
  if (stored.startsWith(streamed)) {
    return stored.slice(streamed.length)
  }

  const shown = stored.trimStart()
  const said = streamed.trim()

  if (!shown.startsWith(said)) {
    return ''
  }

  const rest = shown.slice(said.length)
  const trailing = streamed.slice(streamed.trimEnd().length)

  if (rest.startsWith(trailing)) {
    return rest.slice(trailing.length)
  }

  if (trailing.length > 0) {
    const restLeadingWs = rest.length - rest.trimStart().length

    if (restLeadingWs > 0) {
      return rest.slice(Math.min(trailing.length, restLeadingWs))
    }
  }

  return rest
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

  return { index, row: spokenText(stored).trim() === spokenText(live).trim() ? live : adoptStoredReply(live, stored) }
}
