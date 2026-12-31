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

/**
 * Whether the page shows everything `replies`, the live bubbles of one turn, say and did under other row ids.
 * A compaction saves the end of a turn again as new rows, and a reply the provider cut off is saved in
 * pieces, so neither has the final row its receipt names. The match stays inside the turn: the last bubble
 * must be the turn's last saved text, alone or as whole pieces joined, every earlier line must be a saved
 * line, and every tool call must be there. Anything less keeps the live copy: a double is better than a loss.
 */
export function pageReplacesReply(replies: ChatMessage[], receipt: PersistedTurn, page: ChatMessage[]): boolean {
  const turn = turnOnPage(page, receipt).filter(message => message.role === 'assistant' && !message.pending)
  const saved = turn.flatMap(message => message.parts.flatMap(part => (part.type === 'text' ? [part] : [])))
  const calls = new Set(
    turn.flatMap(message => message.parts.map(part => part.type === 'tool-call' && part.toolCallId))
  )
  const parts = replies.flatMap(message => message.parts)
  const lines = parts.flatMap(part => (part.type === 'text' && words(part.text) ? [words(part.text)] : []))
  const answer = lines.pop()
  const last = saved.at(-1)?.sourceRowId

  // With a final row named, its replacement is a newer row: the turn's own narration is not the answer.
  if (!answer || last === undefined || last <= (receipt.final_assistant_row_id ?? 0)) {
    return false
  }

  let joined = ''
  let from = saved.length

  while (from > 0 && joined.length < answer.length) {
    from -= 1
    joined = words(saved[from].text) + joined
  }

  const earlier = saved.slice(0, from).map(part => words(part.text))

  return (
    joined === answer &&
    lines.every(line => earlier.includes(line)) &&
    parts.every(part => part.type !== 'tool-call' || calls.has(part.toolCallId))
  )
}
