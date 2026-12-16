import { map } from 'nanostores'

import type { ImagePinDraftOwner, ImagePinRoute } from '@/lib/image-pins/adapter'
import { emptyImagePinSession, type ImagePinSession } from '@/lib/image-pins/pins'

/**
 * Pin drafts, kept outside the component for the same reason the open flag is
 * (`transcript-lightbox`): streaming turns remount transcript rows, and closing
 * and re-opening the lightbox must not lose half-written corrections, a pending
 * send, or its result.
 *
 * Drafts are keyed by WHO owns the edit and WHICH file it edits: the owner's
 * gateway connection + profile, the stored session, and the gateway-side source
 * path. Never by the display URL: two chats (or profiles, or machines) showing
 * byte-identical images through the same data URL get separate drafts, and no
 * display URL (data URLs can be megabytes) is held as a key. The digest of the
 * bytes the pins were placed on is bound inside the draft (`source.sha256`); a
 * different digest clears the pins rather than re-applying them to new pixels.
 */

export type ImagePinSendState =
  | { kind: 'confirm' }
  | { kind: 'failed'; message: string }
  | { kind: 'idle' }
  | { kind: 'sending' }
  | { image: string; kind: 'sent'; route?: ImagePinRoute }

export interface ImagePinDraft {
  send: ImagePinSendState
  session: ImagePinSession
}

/** Drafts kept at most; the least recently touched settled one goes first. Pending sends stay. */
export const MAX_IMAGE_PIN_DRAFTS = 32

export const $imagePinDrafts = map<Record<string, ImagePinDraft>>({})

export function imagePinDraftKey(owner: ImagePinDraftOwner): string {
  return JSON.stringify([owner.connectionId, owner.profile, owner.sessionId, owner.sourcePath])
}

export function emptyImagePinDraft(): ImagePinDraft {
  return { send: { kind: 'idle' }, session: emptyImagePinSession() }
}

export function imagePinDraft(key: string): ImagePinDraft {
  return $imagePinDrafts.get()[key] ?? emptyImagePinDraft()
}

function evictOldest(drafts: Record<string, ImagePinDraft>, keep: string): Record<string, ImagePinDraft> {
  const keys = Object.keys(drafts)
  let excess = keys.length - MAX_IMAGE_PIN_DRAFTS

  if (excess <= 0) {
    return drafts
  }

  const next = { ...drafts }

  for (const key of keys) {
    if (excess <= 0) {
      break
    }

    if (key !== keep && next[key].send.kind !== 'sending') {
      delete next[key]
      excess -= 1
    }
  }

  return next
}

export function updateImagePinDraft(key: string, update: (draft: ImagePinDraft) => ImagePinDraft): void {
  const drafts = $imagePinDrafts.get()
  const current = drafts[key] ?? emptyImagePinDraft()
  const next = update(current)

  if (next === current && key in drafts) {
    return
  }

  // Re-insert so key order doubles as recency for eviction.
  const rest = { ...drafts }
  delete rest[key]
  $imagePinDrafts.set(evictOldest({ ...rest, [key]: next }, key))
}

export function updateImagePinSession(key: string, update: (session: ImagePinSession) => ImagePinSession): void {
  updateImagePinDraft(key, draft => {
    const session = update(draft.session)

    return session === draft.session ? draft : { ...draft, session }
  })
}

export function setImagePinSend(key: string, send: ImagePinSendState): void {
  updateImagePinDraft(key, draft => ({ ...draft, send }))
}

/**
 * Hash tickets per draft. A hash that finishes after a newer one started for the
 * same draft must not write. Tickets live here, not in a component ref, so a
 * remounted editor still supersedes the hash its previous instance started.
 */
const hashTickets = new Map<string, number>()

export function nextImagePinHashTicket(key: string): number {
  const ticket = (hashTickets.get(key) ?? 0) + 1
  hashTickets.set(key, ticket)

  return ticket
}

export function isCurrentImagePinHashTicket(key: string, ticket: number): boolean {
  return hashTickets.get(key) === ticket
}

export function resetImagePinSessions(): void {
  hashTickets.clear()
  $imagePinDrafts.set({})
}
