import { type ChatMessage, chatMessageText, spliceOlderPreservedRows } from '@/lib/chat-messages'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

/** A hydrated bubble can contain several source rows, including the final reply. */
export function transcriptRowIds(message: ChatMessage): number[] {
  const ids = message.parts.flatMap(part => (part.sourceRowId !== undefined ? [part.sourceRowId] : []))

  return message.rowId === undefined ? ids : [message.rowId, ...ids]
}

/** The stored row of a completed reply's answer, which need not be the row its bubble is addressed by. */
export function finalReplyRowId(message: ChatMessage): number | undefined {
  return message.persistedTurn?.final_assistant_row_id ?? message.rowId
}

/** Stored rows the page shows as reply text: an answer or narration, never a tool row. */
export function storedReplyRows(page: ChatMessage[]): Set<number> {
  return new Set(
    page.flatMap(message =>
      message.role === 'assistant'
        ? message.parts.flatMap(part =>
            part.type === 'text' && part.sourceRowId !== undefined ? [part.sourceRowId] : []
          )
        : []
    )
  )
}

/** Unknown identity is not a match, but remains eligible for legacy live projection. */
export function conflictingTranscriptIdentity(local: ChatMessage, authoritative: ChatMessage): boolean {
  const localIds = transcriptRowIds(local)
  const authoritativeIds = transcriptRowIds(authoritative)

  return Boolean(localIds.length && authoritativeIds.length && !localIds.some(id => authoritativeIds.includes(id)))
}

export function persistedTurnsEquivalent(a: ChatMessage['persistedTurn'], b: ChatMessage['persistedTurn']): boolean {
  return (
    a === b ||
    Boolean(
      a &&
      b &&
      a.complete === b.complete &&
      a.user_row_id === b.user_row_id &&
      a.final_assistant_row_id === b.final_assistant_row_id &&
      a.row_ids.length === b.row_ids.length &&
      a.row_ids.every((id, index) => id === b.row_ids[index])
    )
  )
}

/** Locate an acknowledged boundary on BOTH windows. Prose and clocks are not identity. */
export function acknowledgedTranscriptBoundary(next: ChatMessage[], previous: ChatMessage[]) {
  const byId = new Map(next.map((message, index) => [message.id, index]))
  const byRow = new Map<number, number>()

  next.forEach((message, index) => {
    for (const id of transcriptRowIds(message)) {
      byRow.set(id, index)
    }
  })

  for (let localIndex = previous.length - 1; localIndex >= 0; localIndex -= 1) {
    const local = previous[localIndex]

    if (local.role === 'assistant' && (local.pending || local.interim || local.persistedTurn?.complete === false)) {
      continue
    }

    // A live bubble can still hold unpersisted segments alongside a committed
    // source. Only the terminal receipt proves the whole bubble is covered.
    if (isLiveTailReplyId(local.id) && local.durableComplete !== true) {
      continue
    }

    const finalRowId = finalReplyRowId(local)
    const storedIndex = finalRowId !== undefined ? byRow.get(finalRowId) : byId.get(local.id)

    if (storedIndex === undefined) {
      continue
    }

    const authoritative = next[storedIndex]

    if (
      authoritative.role === local.role &&
      !authoritative.pending &&
      !authoritative.interim &&
      !conflictingTranscriptIdentity(local, authoritative)
    ) {
      return { localIndex, storedIndex }
    }
  }

  return { localIndex: -1, storedIndex: -1 }
}

/** Whether a reply on the page has all the words this one ends on: a live reply can hold text nothing stored. */
function showsAnswerOf(message: ChatMessage, page: ChatMessage[]): boolean {
  const last = message.parts.findLast(part => part.type === 'text')
  const words = last?.type === 'text' ? last.text.trim() : ''

  return (
    words !== '' &&
    page.some(
      row => row.role === 'assistant' && row.parts.some(part => part.type === 'text' && part.text.includes(words))
    )
  )
}

/** A settled live reply whose receipt shows that the store owns it, or has rewritten it. A turn stopped before
 *  it began has no receipt: its reply is the notice its stored greyed prompt (`greyedPrompts`) carries. */
export function receiptRetiresReply(
  message: ChatMessage,
  storedRowIds: Set<number>,
  lastStoredRowId: number,
  greyedPrompts: ChatMessage[],
  page: ChatMessage[]
): boolean {
  if (
    message.role === 'assistant' &&
    greyedPrompts.some(row => row.contentRefused?.notice === chatMessageText(message))
  ) {
    return true
  }

  const receipt = message.persistedTurn

  if (message.pending === true || !receipt) {
    return false
  }

  // The page holds the final row the receipt names: it owns the reply.
  if (storedRowIds.has(receipt.final_assistant_row_id ?? -1)) {
    return true
  }

  // A reply the provider cut off and continued is stored in pieces, so its receipt names no single final
  // row. The page showing the turn's last stored row as reply text has all of it.
  if (
    typeof receipt.final_assistant_row_id !== 'number' &&
    !message.interrupted &&
    !message.error &&
    storedReplyRows(page).has(receipt.row_ids.at(-1) ?? -1)
  ) {
    return true
  }

  // A compaction can save only the end of a turn again: the page still holds earlier rows of the turn and
  // runs past its answer, but knows the answer by a new id. Kept, this copy trails below every newer turn.
  const answer = receipt.final_assistant_row_id

  if (
    typeof answer === 'number' &&
    answer < lastStoredRowId &&
    receipt.row_ids.some(rowId => rowId < answer && storedRowIds.has(rowId)) &&
    showsAnswerOf(message, page)
  ) {
    return true
  }

  // A turn that compressed mid-flight earns only a partial receipt, which
  // cannot vouch for the whole bubble. Once the store has moved past every
  // row it names and holds none of them, a later compaction rewrote the turn.
  return (
    message.role === 'assistant' &&
    message.id.startsWith('assistant-stream-') &&
    receipt.row_ids.length > 0 &&
    receipt.row_ids.every(rowId => rowId <= lastStoredRowId && !storedRowIds.has(rowId))
  )
}

/** The page can fold a final answer into a bubble addressed by its first tool row. */
function repliesByTextRow(page: ChatMessage[]) {
  const replies = new Map<number, ChatMessage>()

  for (const row of page) {
    if (row.role !== 'assistant' || row.pending || row.interim) {
      continue
    }

    for (const part of row.parts) {
      if (part.type === 'text' && part.sourceRowId !== undefined) {
        replies.set(part.sourceRowId, row)
      }
    }
  }

  return replies
}

/** Put each completed reply the page is missing after the last row stored before it, never below newer turns. */
function placeMissingReplies(stored: ChatMessage[], kept: ChatMessage[]) {
  const page = [...stored]
  const rest: ChatMessage[] = []

  for (const row of kept) {
    const finalRowId = row.durableComplete === true ? finalReplyRowId(row) : undefined
    const before = page.findLastIndex(
      ({ rowId }) => rowId !== undefined && finalRowId !== undefined && rowId < finalRowId
    )

    if (before >= 0 && page.slice(before + 1).some(({ rowId }) => rowId !== undefined)) {
      page.splice(before + 1, 0, row)
    } else {
      rest.push(row)
    }
  }

  return rest.length === kept.length ? { page: stored, rest } : { page, rest }
}

/**
 * A partial receipt locates an answer without accounting for all the earlier
 * commentary. A short page can omit those segments. Keep them ahead of their
 * own answer instead of treating them as the latest turn's live tail.
 */
export function placePreservedTurnRows(stored: ChatMessage[], previous: ChatMessage[], preserved: ChatMessage[]) {
  const { page, rest: kept } = placeMissingReplies(stored, preserved)

  if (!kept.some(row => row.interim && !row.pending && row.rowId === undefined)) {
    return spliceOlderPreservedRows(page, kept)
  }

  const replies = repliesByTextRow(page)
  const newestRow = Math.max(...page.flatMap(transcriptRowIds))
  const trailing = new Set(kept)
  const before = new Map<ChatMessage, ChatMessage[]>()
  let waiting: ChatMessage[] = []

  for (const row of previous) {
    if (row.afterHiddenPrompt) {
      waiting = []
    }

    if (row.role !== 'assistant' || row.pending) {
      waiting = []
      continue
    }

    if (row.interim) {
      if (row.rowId === undefined && trailing.has(row)) {
        waiting.push(row)
      }

      continue
    }

    if (waiting.length) {
      // The first read has the live receipt. Later reads have the hydrated text part.
      const finalId =
        row.persistedTurn?.final_assistant_row_id ?? row.parts.findLast(part => part.type === 'text')?.sourceRowId
      const reply = finalId === undefined ? undefined : replies.get(finalId)

      if (reply) {
        before.set(reply, [...(before.get(reply) ?? []), ...waiting])
      }

      // An answer older than the page and missing from it took its whole turn off
      // screen: its segments go too, or they trail below every newer turn.
      if (reply || (finalId !== undefined && finalId < newestRow)) {
        for (const segment of waiting) {
          trailing.delete(segment)
        }
      }

      waiting = []
    }
  }

  const anchored = before.size ? page.flatMap(row => [...(before.get(row) ?? []), row]) : page

  return spliceOlderPreservedRows(anchored, [...trailing])
}
