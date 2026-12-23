import { type ChatMessage, spliceOlderPreservedRows } from '@/lib/chat-messages'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

/** A hydrated bubble can contain several source rows, including the final reply. */
export function transcriptRowIds(message: ChatMessage): number[] {
  const ids = message.parts.flatMap(part => (part.sourceRowId !== undefined ? [part.sourceRowId] : []))

  return message.rowId === undefined ? ids : [message.rowId, ...ids]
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

    // A carried fallback/btw notice is renderer state, not proof that the
    // preceding prompt or reply was committed. Stored notices still have ids.
    if (local.role === 'system' && transcriptRowIds(local).length === 0) {
      continue
    }

    if (local.role === 'assistant' && (local.pending || local.interim || local.persistedTurn?.complete === false)) {
      continue
    }

    // A live bubble can still hold unpersisted segments alongside a committed
    // source. Only the terminal receipt proves the whole bubble is covered.
    if (isLiveTailReplyId(local.id) && local.durableComplete !== true) {
      continue
    }

    const finalRowId = local.persistedTurn?.final_assistant_row_id ?? local.rowId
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

/** A settled live reply whose receipt shows that the store owns it, or has rewritten it. */
export function receiptRetiresReply(message: ChatMessage, storedRowIds: Set<number>, lastStoredRowId: number): boolean {
  const receipt = message.persistedTurn

  if (message.pending === true || !receipt) {
    return false
  }

  // The page holds the final row the receipt names: it owns the reply.
  if (storedRowIds.has(receipt.final_assistant_row_id ?? -1)) {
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

/**
 * A partial receipt locates an answer without accounting for all the earlier
 * commentary. A short page can omit those segments. Keep them ahead of their
 * own answer instead of treating them as the latest turn's live tail.
 */
export function placePreservedTurnRows(page: ChatMessage[], previous: ChatMessage[], kept: ChatMessage[]) {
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
