import { sameAttachmentTurn } from './attachment-turn'
import { userTurnAttachmentRefs } from './hydration'
import { chatMessageText, partsText } from './parts'
import type { ChatMessage } from './types'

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

/** `messages` without the rows of a turn, first its prompt. The notices after that prompt go too: without their
 *  reply they would move up to the turn before. */
export function withoutTurnRows(messages: ChatMessage[], rows: number[]): ChatMessage[] {
  return messages.filter(
    (message, index) => !rows.includes(index) && !(index > rows[0] && isLocalSystemNotice(message))
  )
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

/** The stored row a bubble ends with and the text after its last tool call. History folds the tool rounds of a turn
 *  into the final reply and gives the bubble its first row, while a streamed reply is known by its last one. */
function closingAnswer(message: ChatMessage): { row?: number; text: string } {
  const parts = message.parts.slice(message.parts.findLastIndex(part => part.type === 'tool-call') + 1)
  const stored = parts.findLast(part => part.type === 'text')

  return { row: stored?.sourceRowId ?? message.rowId, text: partsText(parts).trim() }
}

/** The same prompt: the stored text can carry attachment markers, or have its leading file references lifted out. */
function samePromptText(stored: ChatMessage, local: ChatMessage): boolean {
  const [left, right] = [stored, local].map(message => {
    const { refs = [], text } = userTurnAttachmentRefs(chatMessageText(message))

    // Another file under the same words is another prompt.
    return { refs: [...new Set([...refs, ...(message.attachmentRefs ?? [])])].sort().join('\n'), text: text.trim() }
  })

  return (left.text !== '' && left.text === right.text && left.refs === right.refs) || sameAttachmentTurn(stored, local)
}

/** The same row: by the stored row it ends with, else, when a side does not know its own, by the whole text. A reply
 *  that was still running here may have grown since, or be behind on the other side while it still runs there. */
function sameRow(stored: ChatMessage | undefined, local: ChatMessage | undefined): boolean {
  if (!stored || !local || stored.role !== local.role) {
    return stored === local
  }

  const [left, right] = [closingAnswer(stored), closingAnswer(local)]
  const [text, localText] = [stored, local].map(message => chatMessageText(message).trim())

  if (left.row !== undefined && right.row !== undefined) {
    if (left.row !== right.row) {
      return false
    }

    if (left.text === right.text) {
      return true
    }
  }

  if (text === localText || local.role === 'user') {
    return text === localText || samePromptText(stored, local)
  }

  return Boolean(
    local.pending && text && localText && (text.startsWith(localText) || (stored.pending && localText.startsWith(text)))
  )
}

/** The row of `messages` that is `rows[at]` in the same turn: the same row, unchanged, answering the same prompt.
 *  -1 when it is gone or changed, or when two rows could be it. */
function sameTurnRowIndex(messages: ChatMessage[], rows: ChatMessage[], at: number): number {
  const promptOf = (list: ChatMessage[], index: number) =>
    list.slice(0, index + 1).findLast(message => message.role === 'user')

  const prompt = promptOf(rows, at)

  const found = messages.flatMap((message, index) =>
    sameRow(message, rows[at]) && sameRow(promptOf(messages, index), prompt) ? [index] : []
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
