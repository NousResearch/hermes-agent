import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'

/**
 * Which live window rows a refreshed transcript page already holds. A row
 * streamed live has no stored id yet, so the page's hydrated copy carries a
 * different id: the tool calls, and failing those the text, are the shared
 * identity. The graft drops a live row the page holds instead of drawing the
 * turn twice, and keeps every row it cannot prove the page stores.
 */

/** A live stream bubble the callers' pending-turn reconcilers re-attach when a
 *  page lacks it: a streaming row, or an interim segment of the stream. A
 *  standalone interim row is not one of those: they never restore it. */
export function isLiveStreamBubble(message: ChatMessage): boolean {
  return (
    message.role === 'assistant' &&
    message.rowId === undefined &&
    (message.pending === true || (message.interim === true && message.id.startsWith('assistant-stream-')))
  )
}

/** Tool-call ids a row carries. A live row and its hydrated copy name the same
 *  calls, even though hydration gives the copy a new id. */
function toolCallIdsOf(message: ChatMessage): string[] {
  const ids: string[] = []

  for (const part of message.parts) {
    if (part.type === 'tool-call' && typeof part.toolCallId === 'string' && part.toolCallId !== '') {
      ids.push(part.toolCallId)
    }
  }

  return ids
}

/** A stored row holds a live tool bubble when it carries every one of its
 *  calls and all of its text. A call with no id, or text the row lacks (a
 *  final answer not stored yet), keeps the live bubble. */
function rowHoldsLiveToolBubble(row: ChatMessage, live: ChatMessage, liveToolCalls: string[]): boolean {
  if (row.role !== 'assistant' || live.parts.some(part => part.type === 'tool-call' && !part.toolCallId)) {
    return false
  }

  const rowToolCalls = new Set(toolCallIdsOf(row))
  const rowText = chatMessageText(row)

  return (
    liveToolCalls.every(id => rowToolCalls.has(id)) &&
    live.parts.every(part => part.type !== 'text' || rowText.includes(part.text.trim()))
  )
}

/**
 * The check for the page rows that land on screen. A live tool bubble matches
 * one row that holds it whole. A live bubble with no calls matches by text
 * the newest reply of the page's latest turn only: a new reply that repeats
 * an older one is not its copy, and an empty bubble never matches.
 */
export function pageHoldsLiveRow(freshRows: ChatMessage[]): (live: ChatMessage) => boolean {
  const latestTurn = freshRows.slice(freshRows.findLastIndex(message => message.role === 'user') + 1)
  const lastFreshAssistant = latestTurn.findLast(message => message.role === 'assistant')

  return live => {
    if (live.role !== 'assistant') {
      return false
    }

    const liveToolCalls = toolCallIdsOf(live)

    if (liveToolCalls.length > 0) {
      return freshRows.some(row => rowHoldsLiveToolBubble(row, live, liveToolCalls))
    }

    if (!isLiveStreamBubble(live) || !lastFreshAssistant) {
      return false
    }

    const liveText = chatMessageText(live).trim()

    return liveText !== '' && chatMessageText(lastFreshAssistant).trim() === liveText
  }
}
