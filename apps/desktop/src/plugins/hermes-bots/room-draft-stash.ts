/**
 * This window's unsent words per gateway room.
 *
 * A zone keeps only a few tabs mounted and parks the rest, so a room view unmounts when its tab is left
 * long enough, and its React state goes with it; a chat keeps its draft across that, and so does a room.
 * Window-local like the Desktop group drafts (`group-panes.ts`): never shared, never persisted. Only the
 * editable draft: an intent being sent lives in the send journal (`canonical-group-send.ts`).
 */

import { useEffect } from 'react'

export interface RoomDraft<Attachment, Reply> {
  text: string
  attachments: Attachment[]
  reply: null | Reply
  /** The thread a handed-back intent replied in, kept without a visible reply chip. */
  thread?: string
}

const roomDrafts = new Map<string, RoomDraft<unknown, unknown>>()

/** The draft a room's view left behind when it unmounted, or null. */
export function stashedRoomDraft<Attachment, Reply>(key: string): null | RoomDraft<Attachment, Reply> {
  return (roomDrafts.get(key) as RoomDraft<Attachment, Reply> | undefined) ?? null
}

/** Mirror the room's draft while it is editable. A Send in flight clears it: once the journal holds the
 *  intent, its words must not come back as a fresh draft, which could post them twice. */
export function useRoomDraftStash<Attachment, Reply>(key: string, draft: RoomDraft<Attachment, Reply>, sending: boolean): void {
  const { attachments, reply, text, thread } = draft

  useEffect(() => {
    if (sending || (!text && !attachments.length && !reply)) {roomDrafts.delete(key)}
    else {roomDrafts.set(key, { text, attachments, reply, thread })}
  }, [attachments, key, reply, sending, text, thread])
}

export function forgetRoomDraft(key: string): void {
  roomDrafts.delete(key)
}

export function __resetRoomDraftsForTests(): void {
  roomDrafts.clear()
}
