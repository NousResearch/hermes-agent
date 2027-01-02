/**
 * The transcript a manual `/compress` leaves on screen.
 *
 * `session.compress` answers with the post-compression history, and the
 * pre-compression transcript stays reachable in the active session (#105256).
 * The two lists are one timeline, not an older page and a newer one: they share
 * the turns compaction kept (the first prompt, the recent tail) and differ where
 * the summary replaced the middle. Ids alone cannot line them up, because a row
 * without a durable id is addressed by its position, and compaction moves every
 * position after the summary. Merging them as a backfill page anchored the
 * pre-compression rows on whichever id collided and spliced them into the
 * middle of the new history, where the previous turn's reply landed beside an
 * old tool-call row and folded into one "Worked for <session age>" line.
 */

import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'

function toolCallIds(message: ChatMessage): string[] {
  return message.parts.flatMap(part => (part.type === 'tool-call' && part.toolCallId ? [part.toolCallId] : []))
}

// A reply streamed live carries the client's clock; its stored copy, the server's.
const SAME_ROW_CLOCK_SKEW_S = 5

/** When a row started and when its parts finished: a live reply is stamped when it starts streaming, its
 *  stored copy when it was written, after the stream ended, so a long reply is only close at its end. */
function rowTimes(message: ChatMessage): number[] {
  const ends = message.parts.flatMap(part =>
    'completedAt' in part && typeof part.completedAt === 'number' ? [part.completedAt] : []
  )

  return message.timestamp === undefined ? ends : [message.timestamp, ...ends]
}

function closeInTime(a: ChatMessage, b: ChatMessage): boolean {
  const bTimes = rowTimes(b)

  return rowTimes(a).some(at => bTimes.some(bt => Math.abs(at - bt) <= SAME_ROW_CLOCK_SKEW_S))
}

/** Whether *a* and *b* were written at the same moment. A durable row keeps its timestamp when a rotation
 *  copies it into the new session (under a new row id), and a repeated prompt ("yes") is sent at another
 *  time; a live bubble carries the client's clock, so it is only near its stored copy. */
function sameMoment(a: ChatMessage, b: ChatMessage, durable: boolean): boolean {
  return durable ? a.timestamp !== undefined && a.timestamp === b.timestamp : closeInTime(a, b)
}

/** Same row on both sides: one durable row (or its rotated copy), a display id, one stored text row, or a
 *  shared tool call. */
function sameRow(a: ChatMessage, b: ChatMessage): boolean {
  const durable = a.rowId !== undefined && b.rowId !== undefined

  if (durable ? a.rowId === b.rowId : a.id === b.id) {
    return true
  }

  if (a.role !== b.role) {
    return false
  }

  const text = chatMessageText(a).trim()

  if (text && sameMoment(a, b, durable) && text === chatMessageText(b).trim()) {
    return true
  }

  const calls = new Set(toolCallIds(a))

  return calls.size > 0 && toolCallIds(b).some(id => calls.has(id))
}

/** A live bubble (no row id) the stored copy just kept already holds whole: its text and every tool call.
 *  Stored history joins a tool call's interim bubble and its final reply into one bubble; live they are two. */
function heldBy(kept: ChatMessage | undefined, message: ChatMessage): boolean {
  if (!kept || message.rowId !== undefined || kept.role !== message.role) {
    return false
  }

  const keptCalls = new Set(toolCallIds(kept))
  const calls = toolCallIds(message)
  const text = chatMessageText(message).trim()

  return (
    (text.length > 0 || calls.length > 0) &&
    calls.every(id => keptCalls.has(id)) &&
    chatMessageText(kept).includes(text)
  )
}

/** The copy to render for an aligned row. The compressed side is authoritative, except where
 *  compaction cut a kept turn short: its copy then lacks the reply the earlier copy still holds. */
function keptCopy(previous: ChatMessage, compressed: ChatMessage): ChatMessage {
  const before = chatMessageText(previous).trim()

  return before && !chatMessageText(compressed).trim().includes(before) ? previous : compressed
}

/**
 * Align the pre-compression transcript (`previous`) with the post-compression
 * history (`compressed`), keeping both in timeline order. Rows both lists hold
 * are aligning points and render once, from `compressed` (see keptCopy). Between two aligning
 * points, the rows only `previous` holds (what the summary replaced) come
 * before the rows only `compressed` holds (the summary itself).
 */
export function mergeCompressedTranscript(compressed: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  if (!previous.length) {
    return compressed
  }

  const merged: ChatMessage[] = []
  let cursor = 0
  let replaced: ChatMessage[] = []

  for (const message of previous) {
    let twin = -1

    for (let index = cursor; index < compressed.length; index++) {
      if (sameRow(message, compressed[index])) {
        twin = index

        break
      }
    }

    if (twin < 0) {
      // A live bubble the stored copy of the previous aligned row already holds: stored history joins
      // a tool call's interim bubble and its final reply into one bubble, live they are two.
      if (!replaced.length && heldBy(merged.at(-1), message)) {
        continue
      }

      replaced.push(message)

      continue
    }

    merged.push(...replaced, ...compressed.slice(cursor, twin), keptCopy(message, compressed[twin]))
    replaced = []
    cursor = twin + 1
  }

  merged.push(...replaced, ...compressed.slice(cursor))

  return merged
}
