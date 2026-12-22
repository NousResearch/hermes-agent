/**
 * Finished turns the window drew live, matched to the refreshed page by the turn itself.
 *
 * The stored-id merge (transcript-backfill `mergeOverlappingTail`) pairs rows by
 * `messages.id`. An in-place compaction re-inserts the carried tail under fresh
 * ids, so a reply this window watched stream keeps an address the page no longer
 * has, or none at all when its receipt names no final row. The merge read such a
 * reply as a row the page does not know yet and appended it: the old answer drew
 * again below the newest prompt (#162028).
 *
 * Two identities survive a compaction: the send id on the turn's prompt and the
 * provider's tool-call ids. They find the turn on the page. A window reply bound to a
 * stored row, or whose words and tool cards the page's copy of that turn all holds, is
 * that copy, and goes. One the page holds only in part (its answer is not stored yet,
 * or never was) stays, directly after its own turn. A turn the page is too old
 * to hold whole, a running or failed reply and a local notice are never matched here.
 */

import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { type ChatMessage, chatMessageText, heldSubmissionIds, isLocalSystemNotice } from '@/lib/chat-messages'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

/** One user row and what follows it, up to the next user row. */
interface Segment {
  prompt?: ChatMessage
  replies: ChatMessage[]
}

export interface SettledTurns {
  /** The window without the turns the page holds. */
  window: ChatMessage[]
  /** Kept replies of a turn the page holds, by the page row they follow. */
  strays: Map<ChatMessage, ChatMessage[]>
}

const flat = (text: string) => text.replace(/\s+/g, '')

/** Provider ids only: hydration renames a repeated card to `<id>-<message id>-<index>`. */
const toolCallIds = (messages: ChatMessage[]): string[] =>
  messages.flatMap(message =>
    message.parts.flatMap(part =>
      part.type === 'tool-call' && part.toolCallId ? [part.toolCallId.split(`-${message.id}-`)[0]] : []
    )
  )

function segmentsOf(messages: ChatMessage[]): Segment[] {
  const segments: Segment[] = [{ replies: [] }]

  for (const message of messages) {
    if (message.role === 'user' && !message.hidden) {
      segments.push({ prompt: message, replies: [] })
    } else {
      segments[segments.length - 1].replies.push(message)
    }
  }

  return segments
}

/** A live prompt's id is `user-<send id>`; its stored row holds the same send id. */
const promptKeys = (prompt: ChatMessage): string[] => [prompt.id, ...heldSubmissionIds(prompt).map(id => `user-${id}`)]

const isSettledReply = (message: ChatMessage) =>
  message.role === 'assistant' && !message.pending && !message.interim && !message.error && !message.hidden

const isNarratedStep = (message: ChatMessage) => !!message.interim && isSettledReply({ ...message, interim: false })

/** Stored rows this reply is known to stand for, by address or by its receipt. */
const knownRows = (reply: ChatMessage) => [...transcriptRowIds(reply), ...(reply.persistedTurn?.row_ids ?? [])]

/** Whether the page's copy of the turn draws every word and tool card of `reply`. */
function holds(turn: Segment, reply: ChatMessage): boolean {
  // Bound to a stored row: the page's copy of the turn is the same rows.
  if (transcriptRowIds(reply).length > 0) {
    return true
  }

  const cards = new Set(toolCallIds(turn.replies))
  const words = flat(turn.replies.map(chatMessageText).join(''))

  return (
    toolCallIds([reply]).every(id => cards.has(id)) &&
    reply.parts.every(part => part.type !== 'text' || words.includes(flat(part.text)))
  )
}

export function matchSettledTurns(window: ChatMessage[], page: ChatMessage[]): SettledTurns {
  const pageRows = new Set(page.flatMap(transcriptRowIds))
  const pageNewest = Math.max(0, ...pageRows)
  const byPrompt = new Map<string, Segment>()
  const byCard = new Map<string, Segment>()

  for (const segment of segmentsOf(page)) {
    if (segment.prompt) {
      promptKeys(segment.prompt).forEach(key => byPrompt.set(key, segment))
      // A turn is matched whole only from its prompt on; the page's first rows can be
      // the end of a turn it cuts, which transcript-receipt-turns pairs.
      toolCallIds(segment.replies).forEach(id => byCard.set(id, segment))
    }
  }

  const dropped = new Set<ChatMessage>()
  const strays: SettledTurns['strays'] = new Map()
  const onPage = (message: ChatMessage) => transcriptRowIds(message).some(id => pageRows.has(id))

  for (const { prompt, replies } of segmentsOf(window)) {
    // A notice drawn inside the turn is placed by the turn's receipt; a turn still
    // running belongs to the pending-turn reconcilers.
    if (replies.some(reply => reply.pending || isLocalSystemNotice(reply))) {
      continue
    }

    const cards = toolCallIds(replies)
    const byCards = cards.length ? byCard.get(cards[0]) : undefined

    const turn =
      (prompt &&
        promptKeys(prompt)
          .map(key => byPrompt.get(key))
          .find(Boolean)) ??
      (byCards && cards.every(id => byCard.get(id) === byCards) ? byCards : undefined)

    // Rows the page still knows by id merge by id; rows newer than the page are not on it yet.
    const rows = prompt ? [prompt, ...replies] : replies

    if (
      !turn?.replies.length ||
      rows.every(onPage) ||
      replies.some(reply => knownRows(reply).some(id => id > pageNewest))
    ) {
      continue
    }

    // A narrated step keeps its interim flag after the turn's answer closed it.
    const finished = replies.some(isSettledReply)

    const kept = replies.filter(
      reply => !(isSettledReply(reply) || (finished && isNarratedStep(reply))) || !holds(turn, reply)
    )

    rows.forEach(message => dropped.add(message))

    if (kept.length) {
      strays.set(turn.replies[turn.replies.length - 1], kept)
    }
  }

  return { window: dropped.size ? window.filter(message => !dropped.has(message)) : window, strays }
}

/** The window rows a stored transcript already draws as part of their own finished turn. */
export function settledCopies(window: ChatMessage[], stored: ChatMessage[]): Set<ChatMessage> {
  const { strays, window: left } = matchSettledTurns(window, stored)
  const kept = new Set([...left, ...[...strays.values()].flat()])

  return new Set(window.filter(message => !kept.has(message)))
}

/**
 * Where a page that starts inside a turn joins a window that drew that whole turn
 * live. The page's rows before its first prompt are the end of that turn: every word
 * and tool card of them is on the window's copy, whose rows carry no stored id the
 * page knows. The window keeps its rows through that turn and the page goes on after
 * it. Without this both copies drew.
 */
export function cutTurnSeam(
  window: ChatMessage[],
  page: ChatMessage[]
): null | { windowEnd: number; pageStart: number } {
  const firstPrompt = page.findIndex(message => message.role === 'user' && !message.hidden)
  const pageStart = firstPrompt < 0 ? page.length : firstPrompt
  const tail = page.slice(0, pageStart)
  const cards = toolCallIds(tail)

  if (!cards.length || !tail.every(isSettledReply)) {
    return null
  }

  const pageRows = new Set(page.flatMap(transcriptRowIds))
  let windowEnd = 0

  for (const { prompt, replies } of segmentsOf(window)) {
    windowEnd += replies.length + (prompt ? 1 : 0)

    const held = new Set(toolCallIds(replies))

    if (!prompt || !cards.every(id => held.has(id))) {
      continue
    }

    const words = flat(replies.map(chatMessageText).join(''))
    const live = replies.every(reply => isSettledReply(reply) && isLiveTailReplyId(reply.id))
    const known = replies.some(reply => transcriptRowIds(reply).some(id => pageRows.has(id)))

    return live &&
      !known &&
      tail.every(row => row.parts.every(part => part.type !== 'text' || words.includes(flat(part.text))))
      ? { pageStart, windowEnd }
      : null
  }

  return null
}

/**
 * Put each kept reply back after its own turn. A merge step can rebuild the page row it
 * follows, so the row is found by id too; a reply whose row is gone stays at the end,
 * never dropped: the window holds its only copy.
 */
export function withStrays(messages: ChatMessage[], strays: SettledTurns['strays']): ChatMessage[] {
  if (!strays.size) {
    return messages
  }

  const placed = new Map<number, ChatMessage[]>()

  for (const [anchor, replies] of strays) {
    const same = messages.indexOf(anchor)

    const at =
      same >= 0
        ? same
        : messages.findLastIndex(
            message =>
              message.id === anchor.id || transcriptRowIds(anchor).some(id => transcriptRowIds(message).includes(id))
          )

    const index = at < 0 ? messages.length - 1 : at
    placed.set(index, [...(placed.get(index) ?? []), ...replies])
  }

  return messages.flatMap((message, index) => [message, ...(placed.get(index) ?? [])])
}

/**
 * Sort keys that keep the page's own order. The server orders rows by display
 * slot, and a compacted row can hold an old slot under a new id, so a plain id
 * sort moves it below newer rows. Each page row sorts no later than the row after it.
 */
export function pageOrder(page: ChatMessage[]): Map<number, number> {
  const order = new Map<number, number>()
  let next = Infinity

  for (const message of [...page].reverse()) {
    if (message.rowId !== undefined) {
      next = Math.min(next, message.rowId)
      order.set(message.rowId, next)
    }
  }

  return order
}

/**
 * The same for window rows the page is too new to hold. A row re-saved under a later id
 * than the row drawn after it sorts with that row, so a prompt never drops below its own
 * reply. Only when the pair is newer than everything above it: an old row glued on below
 * newer ones does not pull them up.
 */
export function windowOrder(window: ChatMessage[]): Map<number, number> {
  const order = new Map<number, number>()
  const rows = window.flatMap(message => (message.rowId === undefined ? [] : [message.rowId]))
  let newestAbove = 0

  rows.forEach((row, index) => {
    const next = rows[index + 1]

    if (next !== undefined && next < row && next > newestAbove) {
      order.set(row, next)
    }

    newestAbove = Math.max(newestAbove, order.get(row) ?? row)
  })

  return order
}
