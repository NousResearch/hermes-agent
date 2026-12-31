import type { PersistedTurn } from '@hermes/shared'

import { type ChatMessage, isTurnPrompt } from '@/lib/chat-messages'

const words = (text: string) => text.replace(/\s+/g, '')

const rowIds = (message: ChatMessage) => [message.rowId, ...message.parts.map(part => part.sourceRowId)]

/**
 * The page's own copy of the receipt's turn: from its prompt, or the row the page opens on inside it, to the
 * next prompt that is not its own. Empty when the page shows no row the receipt names.
 */
function turnOnPage(page: ChatMessage[], receipt: PersistedTurn): ChatMessage[] {
  const own = new Set(receipt.row_ids)
  const isOwn = (message: ChatMessage) => rowIds(message).some(id => id !== undefined && own.has(id))
  const start = page.findIndex(isOwn)

  if (start < 0) {
    return []
  }

  const length = page.slice(start).findIndex(message => isTurnPrompt(message) && !isOwn(message))

  return length < 0 ? page.slice(start) : page.slice(start, start + length)
}

/** Whether `text` is made of whole `pieces`, in their order and each used once, ending on the last one. */
function madeOf(text: string, pieces: string[]): boolean {
  const last = pieces.at(-1)

  if (!text || !last || !text.endsWith(last)) {
    return false
  }

  // Every length of `text` still to be found, walking the pieces from the end.
  const open = new Set([text.length - last.length])

  for (const piece of pieces.slice(0, -1).reverse()) {
    for (const length of [...open]) {
      if (piece && text.slice(0, length).endsWith(piece)) {
        open.add(length - piece.length)
      }
    }
  }

  return open.has(0)
}

/**
 * Whether the page shows everything `replies`, the live bubbles of one turn, say and did under other row ids.
 * A compaction saves the end of a turn again as new rows, and a reply the provider cut off is saved in
 * pieces, so neither has the final row its receipt names. The match stays inside the turn: the live text
 * must be whole saved lines ending on the turn's last one, and every tool call must be there. Anything less
 * keeps the live copy: a double is better than a loss.
 */
export function pageReplacesReply(replies: ChatMessage[], receipt: PersistedTurn, page: ChatMessage[]): boolean {
  const turn = turnOnPage(page, receipt).filter(message => message.role === 'assistant' && !message.pending)
  const saved = turn.flatMap(message => message.parts.flatMap(part => (part.type === 'text' ? [part] : [])))
  const calls = new Set(
    turn.flatMap(message => message.parts.map(part => part.type === 'tool-call' && part.toolCallId))
  )
  const parts = replies.flatMap(message => message.parts)
  const text = parts.map(part => (part.type === 'text' ? words(part.text) : '')).join('')
  const last = saved.at(-1)?.sourceRowId

  // With a final row named, its replacement is a newer row: the turn's own narration is not the answer.
  return (
    last !== undefined &&
    last > (receipt.final_assistant_row_id ?? 0) &&
    madeOf(
      text,
      saved.map(part => words(part.text))
    ) &&
    parts.every(part => part.type !== 'tool-call' || calls.has(part.toolCallId))
  )
}
