import type { ChatMessage } from '@/lib/chat-messages'

/**
 * Carry the durable row id and reactions from a same-turn `previous` row onto
 * `next` when it lacks them — reactions are keyed by row id, so they travel
 * together. Returns `next` itself when there is nothing to carry, else a NEW
 * object (the runtime repository caches normalized messages by identity).
 */
export function carryRowIdentity(next: ChatMessage, previous: ChatMessage): ChatMessage {
  const rowId = next.rowId === undefined ? previous.rowId : undefined
  const reactions = next.reactions === undefined && previous.reactions?.length ? previous.reactions : undefined

  // The row a reaction goes to belongs to the row id: never taken from a message stored elsewhere.
  const sameRows = next.rowId === undefined || next.rowId === previous.rowId
  const reactionRowId = next.reactionRowId ?? (reactions || sameRows ? previous.reactionRowId : undefined)

  if (rowId === undefined && !reactions && reactionRowId === next.reactionRowId) {
    return next
  }

  return {
    ...next,
    ...(rowId !== undefined ? { rowId } : {}),
    ...(reactionRowId !== undefined ? { reactionRowId } : {}),
    ...(reactions ? { reactions: [...reactions] } : {})
  }
}
