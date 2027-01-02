import { optimisticSend } from '@/app/session/hooks/use-session-actions/optimistic-user-dedup'
import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { type ChatMessage, chatMessageText, heldSubmissionIds, isLocalSystemNotice } from '@/lib/chat-messages'
import { normalizeWs } from '@/lib/chat-messages/parts'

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

/** Narration `message.interim` sealed into its own bubble: no stored row, and no tool call to find it by. */
const isSealedNarration = (message: ChatMessage): boolean =>
  message.interim === true && !message.pending && message.rowId === undefined && !toolCallIdsOf(message).length

/** What each stored row says in a run of folded parts: every text part, and the row's parts together
 *  (one seal can carry several commentary parts of a row). Its reasoning is read the same way. */
function storedTexts(parts: ChatMessage['parts'], type: 'reasoning' | 'text' = 'text'): Set<string> {
  const texts = new Set<string>()
  const rows = new Map<number, string>()

  for (const part of parts) {
    if (part.type === type) {
      texts.add(normalizeWs(part.text))

      if (part.sourceRowId !== undefined) {
        rows.set(part.sourceRowId, `${rows.get(part.sourceRowId) ?? ''} ${part.text}`)
      }
    }
  }

  return new Set([...texts, ...[...rows.values()].map(normalizeWs)])
}

/** The parts the page folds in front of `bubble`, found by the bubble's own calls and stored rows.
 *  Undefined when the bubble carries neither. */
function storedPartsAhead(freshRows: ChatMessage[], bubble: ChatMessage): ChatMessage['parts'] | undefined {
  const calls = new Set(toolCallIdsOf(bubble))
  const rowIds = new Set([...transcriptRowIds(bubble), bubble.persistedTurn?.final_assistant_row_id])

  const isOwnPart = (part: ChatMessage['parts'][number]) =>
    part.type === 'tool-call'
      ? part.toolCallId !== undefined && calls.has(part.toolCallId)
      : part.sourceRowId !== undefined && rowIds.has(part.sourceRowId)

  // Newest first: a call id can repeat across turns.
  for (const { parts, role } of freshRows.toReversed()) {
    const at = role === 'assistant' ? parts.findIndex(isOwnPart) : -1

    if (at >= 0) {
      return parts.slice(0, at)
    }
  }

  return calls.size || transcriptRowIds(bubble).length ? [] : undefined
}

/**
 * The stored parts each sealed narration can be a copy of. The narration has no identity of its own, but
 * the next bubble of its turn does, and the store folds the narration in front of that bubble's parts.
 * Undefined when nothing after it in the turn names a stored row or a call; empty when the next bubble
 * is not on the page, or a turn no user prompt opened starts there.
 */
function partsAheadOfNextBubble(freshRows: ChatMessage[], previous: ChatMessage[]) {
  const ahead = new Map<ChatMessage, ChatMessage['parts'] | undefined>()
  let parts: ChatMessage['parts'] | undefined

  for (const row of previous.toReversed()) {
    if (isSealedNarration(row)) {
      ahead.set(row, parts)
    } else if (row.role === 'assistant') {
      parts = storedPartsAhead(freshRows, row)
    } else if (row.role === 'user') {
      parts = undefined
    } else if (!isLocalSystemNotice(row)) {
      parts = []
    }

    // A hidden prompt opened this bubble's turn: what is above belongs to an earlier one.
    if (row.afterHiddenPrompt) {
      parts = []
    }
  }

  return ahead
}

/** Each unstored bubble's reply on the page, by the prompt above it in the window. */
function repliesOfLiveRows(freshRows: ChatMessage[], previous: ChatMessage[]): Map<ChatMessage, ChatMessage> {
  const replies = repliesByPrompt(freshRows)
  const anchored = new Map<ChatMessage, ChatMessage>()
  let reply: ChatMessage | undefined

  // Use the original window: the receipt pass may already have retired later prompts.
  for (const row of previous) {
    if (row.role === 'user') {
      reply = replies.get(row.rowId ?? optimisticSend(row))
    } else if (reply && row.role === 'assistant') {
      if (row.rowId === undefined) {
        anchored.set(row, reply)
      } else if (transcriptRowIds(reply).includes(row.rowId)) {
        // The window already draws that reply. A bubble below it is another one, even in the same words:
        // a turn sent from elsewhere can run here without its prompt.
        reply = undefined
      }
    }
  }

  return anchored
}

/** A sealed bubble without the text and reasoning `stored` holds. A reference answer, or reasoning the
 *  store never got, was streamed into the same bubble and exists nowhere else. */
function withoutStoredNarration(live: ChatMessage, stored: ChatMessage['parts']): ChatMessage | undefined {
  const text = normalizeWs(chatMessageText(live))

  if (!text || !storedTexts(stored).has(text)) {
    return live
  }

  const thoughts = storedTexts(stored, 'reasoning').add('')

  const parts = live.parts.filter(part =>
    part.type === 'reasoning' ? !thoughts.has(normalizeWs(part.text)) : part.type !== 'text'
  )

  return parts.length || live.error ? { ...live, parts } : undefined
}

/** What the page lacks of a live row: the row itself, a sealed bubble's unstored parts, or nothing. */
export function unstoredPartOfLiveRow(
  freshRows: ChatMessage[],
  previous: ChatMessage[]
): (live: ChatMessage) => ChatMessage | undefined {
  const anchored = repliesOfLiveRows(freshRows, previous)
  const ahead = partsAheadOfNextBubble(freshRows, previous)

  const pageHolds = (live: ChatMessage): boolean => {
    if (live.role !== 'assistant') {
      return false
    }

    const liveToolCalls = toolCallIdsOf(live)

    if (liveToolCalls.length > 0) {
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

  return live => {
    if (isSealedNarration(live)) {
      const reply = anchored.get(live)?.parts ?? []
      const lastCall = reply.findLastIndex(part => part.type === 'tool-call')
      const rest = withoutStoredNarration(live, ahead.get(live) ?? reply.slice(0, Math.max(0, lastCall)))

      if (rest !== live) {
        return rest
      }
    }

    return pageHolds(live) ? undefined : live
  }
}
