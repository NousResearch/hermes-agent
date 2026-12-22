import { type ChatMessage, chatMessageText, heldSubmissionIds } from '@/lib/chat-messages'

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

/** Index the last reply of each page turn by its prompt, not by the reply's words.
 *  The next send may settle a background stream without giving it a receipt. */
function repliesByPrompt(page: ChatMessage[]): Map<number | string, ChatMessage> {
  const replies = new Map<number | string, ChatMessage>()
  let prompt: ChatMessage | undefined

  for (const row of page) {
    if (row.role === 'user') {
      prompt = row
    } else if (prompt && row.role === 'assistant') {
      replies.set(prompt.rowId ?? prompt.id, row)
      for (const id of heldSubmissionIds(prompt)) {
        replies.set(`user-${id}`, row)
      }
    }
  }

  return replies
}

export function pageHoldsLiveRow(freshRows: ChatMessage[], previous: ChatMessage[]): (live: ChatMessage) => boolean {
  const replies = repliesByPrompt(freshRows)
  const anchored = new Map<ChatMessage, ChatMessage>()
  let reply: ChatMessage | undefined

  // Use the original window: the receipt pass may already have retired later prompts.
  for (const row of previous) {
    if (row.role === 'user') {
      reply = replies.get(row.rowId ?? row.id)
    } else if (reply && row.role === 'assistant' && row.rowId === undefined) {
      anchored.set(row, reply)
    }
  }

  // Providers can reuse call ids across turns. The page's one copy is the newest turn's.
  const laterTurnHasCalls = (live: ChatMessage, calls: string[]): boolean => {
    const nextPrompt = previous.findIndex((row, index) => row.role === 'user' && index > previous.indexOf(live))

    return (
      nextPrompt >= 0 &&
      previous.slice(nextPrompt).some(row => {
        const held = new Set(toolCallIdsOf(row))

        return calls.every(id => held.has(id))
      })
    )
  }

  return live => {
    if (live.role !== 'assistant') {
      return false
    }

    const liveToolCalls = toolCallIdsOf(live)

    if (liveToolCalls.length > 0) {
      if (laterTurnHasCalls(live, liveToolCalls)) {
        return false
      }

      return freshRows.some(row => rowHoldsLiveToolBubble(row, live, liveToolCalls))
    }

    const lastFreshAssistant = anchored.get(live)
    const missedCompletion = !live.persistedTurn && !live.error && live.id.startsWith('assistant-stream-')

    if (!lastFreshAssistant || (!isLiveStreamBubble(live) && !missedCompletion)) {
      return false
    }

    const liveText = chatMessageText(live).trim()

    return liveText !== '' && chatMessageText(lastFreshAssistant).trim() === liveText
  }
}
