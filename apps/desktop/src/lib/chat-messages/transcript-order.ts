import type { ChatMessage } from './types'

/**
 * A stored message's place in the transcript, or undefined for a row that is
 * not stored yet.
 *
 * Row ids are not in transcript order. Compaction re-saves earlier messages as
 * new rows that keep the original's place: an in-place compaction's carried
 * copies and summary carrier, and a rotated session's copies. The REST page
 * reports each row's place as `display_position`; hydration keeps it as
 * `rowPosition`. A row without one (a gateway resume snapshot, an older
 * backend, a live row the receipt bound) falls back to its id, which is its
 * place for every row no compaction re-wrote.
 */
export function transcriptOrder(message: Pick<ChatMessage, 'rowId' | 'rowPosition'>): number | undefined {
  return message.rowId === undefined ? undefined : (message.rowPosition ?? message.rowId)
}

/**
 * `message` addressed to another stored row (`rowId`), or to none. Its place
 * and uid were the old row's, so they go with it: the new row's come from
 * the next page that holds it.
 */
export function rebindRow(message: ChatMessage, rowId: number | undefined): ChatMessage {
  const next: ChatMessage = { ...message, rowId }

  delete next.rowPosition
  delete next.rowUid

  return next
}
