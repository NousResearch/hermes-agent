import type { PersistedTurn } from '@hermes/shared'

import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { type ChatMessage, isTurnPrompt } from '@/lib/chat-messages'

/** A stored transcript row id (SQLite rowid: a positive safe integer). */
export const isRowId = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value > 0

/** The receipt's stored user rows in turn order (prompt first, then each steer/redirect row). */
export function receiptUserRowIds(receipt: PersistedTurn): number[] {
  const listed = receipt.user_row_ids

  if (Array.isArray(listed) && listed.length && listed.every(isRowId)) {
    return listed
  }

  // A host that lists no user rows still names the prompt; on its own that is the
  // whole set only when the receipt vouches for the entire turn.
  return isRowId(receipt.user_row_id) && receipt.complete === true ? [receipt.user_row_id] : []
}

export const isTurnUserBubble = (message: ChatMessage) =>
  isTurnPrompt(message) && !message.hidden && !message.id.startsWith('user-queued-')

/**
 * Give the turn's on-screen user bubbles the stored row ids its completion
 * receipt names. A host that queues the turn (the session authority) writes the
 * prompt row only when the turn runs, and a steer/redirect row is written
 * mid-turn, so no submit acknowledgement can carry them. Without a row id, a
 * later transcript read keyed on stored rows (switch-back graft, peer refresh)
 * keeps the optimistic bubble beside its stored copy and paints the prompt twice.
 *
 * Pairing is positional within the turn and never by text:
 * - the turn starts at the sender's own optimistic prompt (`user-<submission_id>`);
 * - a window that did not send it (another window, a queued follow-up) starts
 *   after the last row that belongs to an earlier turn, and binds only when it
 *   shows exactly the receipt's user rows;
 * - a bubble that already carries a different row id means the pairing is
 *   wrong, and nothing is bound.
 */
export function bindReceiptUserRows(messages: ChatMessage[], receipt: PersistedTurn | null | undefined): ChatMessage[] {
  const ids = receipt ? receiptUserRowIds(receipt) : []

  if (!receipt || !ids.length) {
    return messages
  }

  const anchor =
    typeof receipt.submission_id === 'string' && receipt.submission_id
      ? messages.findIndex(
          message =>
            isTurnUserBubble(message) &&
            (message.id === `user-${receipt.submission_id}` || message.submissionId === receipt.submission_id)
        )
      : -1
  const turnRows = new Set(receipt.row_ids)

  const start =
    anchor >= 0
      ? anchor
      : messages.findLastIndex(message => {
          const rows = transcriptRowIds(message)

          return rows.length > 0 && !rows.some(id => turnRows.has(id))
        }) + 1

  const receiptSub = typeof receipt.submission_id === 'string' ? receipt.submission_id : ''
  const belongsToOtherSubmission = (message: ChatMessage) =>
    anchor < 0 && Boolean(receiptSub && message.submissionId && message.submissionId !== receiptSub)
  const candidates = messages.flatMap((message, index) =>
    index >= start && isTurnUserBubble(message) && !belongsToOtherSubmission(message) ? [index] : []
  )

  // Unanchored, a missing bubble makes every later pairing ambiguous. Anchored,
  // the prompt is still certain even when a later bubble is absent.
  const paired =
    anchor >= 0 ? (candidates.length >= ids.length ? ids.length : 1) : candidates.length === ids.length ? ids.length : 0

  const binding = new Map<number, number>()

  for (let i = 0; i < paired; i += 1) {
    const current = messages[candidates[i]].rowId

    if (current !== undefined && current !== ids[i]) {
      return messages
    }

    if (current === undefined) {
      binding.set(candidates[i], ids[i])
    }
  }

  if (!binding.size) {
    return messages
  }

  return messages.map((message, index) => {
    const rowId = binding.get(index)

    return rowId === undefined ? message : { ...message, rowId }
  })
}

/**
 * Missed events are read back after the fact, so a turn can be replayed into a transcript that already shows
 * it from stored history. Its receipt names the stored reply: when a row at or above the turn's start
 * (*turnAnchorId*) carries it, what the replay drew below is a second copy. A failure card
 * stays: the stored row may not carry the error.
 */
export function withoutRedrawnReply(
  messages: ChatMessage[],
  turnAnchorId: null | string | undefined,
  receipt: PersistedTurn | null | undefined
): ChatMessage[] {
  const finalRow = receipt?.final_assistant_row_id
  const anchor = turnAnchorId && isRowId(finalRow) ? messages.findIndex(message => message.id === turnAnchorId) : -1

  const stored = messages
    .slice(0, anchor + 1)
    .some(message => message.role === 'assistant' && !message.hidden && transcriptRowIds(message).includes(finalRow!))

  return stored
    ? messages.filter(
        (message, index) =>
          index <= anchor ||
          message.role !== 'assistant' ||
          Boolean(message.error) ||
          (message.rowId !== undefined && message.rowId !== finalRow)
      )
    : messages
}

/** Whether a completion receipt names stored user rows (e.g. a peer mid-turn steer
 *  or a legacy gateway turn without `user_text` on `message.start`) that have no
 *  corresponding bound user bubble on screen. Zero allocations on the 1-row hit path. */
export function hasMissingReceiptUserRow(
  messages: readonly ChatMessage[],
  receipt: PersistedTurn | null | undefined
): boolean {
  const ids = receipt ? receiptUserRowIds(receipt) : []

  if (!ids.length) {
    return false
  }

  // `persisted_turn.user_row_ids` is populated by the backend only for visible user rows
  // (display_kind == "hidden" is excluded in agent/persisted_turn_receipt.py). Only the
  // legacy single `user_row_id` fallback (without `user_row_ids`) can name a hidden turn.
  const hasExplicitVisibleUserRows = Array.isArray(receipt?.user_row_ids) && receipt.user_row_ids.length > 0

  if (!hasExplicitVisibleUserRows) {
    const lastUserIndex = messages.findLastIndex(message => message.role === 'user' && !message.hidden)
    const turnOpenedHidden = messages.some(
      (message, index) =>
        index > lastUserIndex && message.role === 'assistant' && !message.hidden && message.afterHiddenPrompt === true
    )

    if (turnOpenedHidden) {
      return false
    }
  }
  if (ids.length === 1) {
    const target = ids[0]

    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const message = messages[i]

      if (message.role === 'user' && message.rowId === target) {
        return false
      }
    }

    return true
  }

  const remaining = new Set(ids)

  for (let i = messages.length - 1; i >= 0 && remaining.size > 0; i -= 1) {
    const message = messages[i]

    if (message.role === 'user' && isRowId(message.rowId)) {
      remaining.delete(message.rowId)
    }
  }

  return remaining.size > 0
}
