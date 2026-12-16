import { activateFreshDraftKey, freshDraftScope, rotateFreshDraftKey, takeSessionDraft } from './composer'
import { hasPendingDraftSend } from './composer-outbox'

// New-chat drafts a machine or profile switch left behind, by the owner they were typed for
// (`<connection>::<profile>`). Switching back to that owner resumes the same draft instead of a
// blank one; any other owner never sees it. Memory-only, like the attachments it keeps.
const parkedFreshDrafts = new Map<string, string>()
// The owner each new-chat draft key was opened for. Bound to the KEY, not to whichever pick is in
// flight: a queued pick that resolves later must park the draft the user actually typed under the
// owner it was typed for, never under the source that was active when that pick was clicked.
const freshDraftOwners = new Map<string, string>()
// Keys that may never be parked again: dismissed by the user, or owned by a connection that was
// removed or re-pointed. Several dismissals in a row each stay final.
const retiredFreshDrafts = new Set<string>()

export const freshDraftOwnerKey = (connectionId: string, profile: string): string => `${connectionId}::${profile}`

// The source a draft typed on a named profile's own door (no registry connection) is owned by:
// `@profile-door::<profile>`, because that door may resolve to the profile's own remote override.
export const PROFILE_DOOR_DRAFT_SOURCE = '@profile-door'

// The endpoint each owner's socket last dialed, and how many times a dial found it moved. The
// generation is what a new-chat send captures at Enter: a dial that lands the owner on another
// endpoint mid-send bumps it, so the send stops even after it passed every earlier check.
const ownerEndpoints = new Map<string, string>()
const ownerEndpointGenerations = new Map<string, number>()
let readCurrentOwner: () => null | string = () => null

/** Who owns the new chat on screen right now (profile.ts registers it; it imports this module). */
export function setFreshDraftCurrentOwnerReader(read: () => null | string): void {
  readCurrentOwner = read
}

export const freshDraftEndpointGeneration = (owner: null | string): number =>
  owner ? (ownerEndpointGenerations.get(owner) ?? 0) : 0

const freshDraftHasContent = (key: string): boolean => {
  const draft = takeSessionDraft(key)

  return Boolean(draft.text.trim() || draft.attachments.length > 0)
}

/** Park the current new-chat draft before a switch rotates it away: under the owner it was opened
 *  for, or `fallbackOwner` (the new chat's owner right now) when it was never bound. A retired
 *  (dismissed or invalidated) draft is refused here, so no later switch can bring it back. */
export function parkFreshDraft(fallbackOwner?: null | string): void {
  const key = freshDraftScope()
  const owner = freshDraftOwners.get(key) ?? fallbackOwner

  if (!owner || retiredFreshDrafts.has(key)) {
    return
  }

  for (const [other, parked] of parkedFreshDrafts) {
    if (parked === key) {
      parkedFreshDrafts.delete(other)
    }
  }

  freshDraftOwners.set(key, owner)
  parkedFreshDrafts.set(owner, key)
}

/** Never park or resume `key` again (the user dismissed it). */
export function retireFreshDraft(key: string): void {
  retiredFreshDrafts.add(key)

  for (const [owner, parked] of parkedFreshDrafts) {
    if (parked === key) {
      parkedFreshDrafts.delete(owner)
    }
  }
}

/** Every draft whose owner `owns` accepts now points at an endpoint it was not typed for: drop
 *  the ones parked for it, and retire every key opened for it so no switch re-parks it.
 *  `currentOwner` is the on-screen new chat's owner, read BEFORE anything moved the active route.
 *  When the on-screen draft is one of them, the composer moves to a blank key, so the old
 *  endpoint's words and files are neither shown nor sent, and what the user types next parks
 *  normally. */
function forgetFreshDraftsOwnedBy(owns: (owner: string) => boolean, currentOwner?: null | string): void {
  const current = freshDraftScope()
  const currentAffected = owns(freshDraftOwners.get(current) ?? currentOwner ?? '')

  for (const [key, owner] of freshDraftOwners) {
    if (owns(owner)) {
      retireFreshDraft(key)
    }
  }

  if (currentAffected) {
    retireFreshDraft(current)
    rotateFreshDraftKey()
  }
}

/** A connection was removed or re-pointed: forget every draft typed for any of its profiles. */
export function forgetFreshDraftsForConnection(connectionId: string, currentOwner?: null | string): void {
  const prefix = freshDraftOwnerKey(connectionId, '')

  forgetFreshDraftsOwnedBy(owner => owner.startsWith(prefix), currentOwner)
}

/** One owner's destination moved (a profile door's own remote override): forget its drafts only. */
export function forgetFreshDraftsForOwner(owner: string, currentOwner?: null | string): void {
  forgetFreshDraftsOwnedBy(candidate => candidate === owner, currentOwner)
}

/** A dial just resolved `owner`'s route to `endpoint`. When the owner last dialed somewhere else,
 *  its drafts were typed for that other endpoint: bump its generation and forget them right here,
 *  synchronously, before the new socket can carry them (not when a later config read catches up).
 *  A redial to the same endpoint (reconnect, wake) changes nothing. */
export function noteFreshDraftOwnerEndpoint(owner: string, endpoint: string): void {
  const previous = ownerEndpoints.get(owner)
  ownerEndpoints.set(owner, endpoint)

  if (previous === undefined || previous === endpoint) {
    return
  }

  ownerEndpointGenerations.set(owner, freshDraftEndpointGeneration(owner) + 1)
  forgetFreshDraftsForOwner(owner, readCurrentOwner())
}

/** Called only after a confirmed deletion, never because a profile list omitted a name. */
export function retireDeletedProfileDrafts(connectionId: string, profile: string): void {
  const sources = connectionId === 'local' ? [connectionId, PROFILE_DOOR_DRAFT_SOURCE] : [connectionId]
  for (const source of sources) {
    const owner = freshDraftOwnerKey(source, profile)
    ownerEndpoints.delete(owner)
    ownerEndpointGenerations.set(owner, freshDraftEndpointGeneration(owner) + 1)
    forgetFreshDraftsForOwner(owner, readCurrentOwner())
  }
}

/** A socket dialed `profile` through its own door (no registry connection id) and reached
 *  `endpoint`. The primary socket's record and a secondary's dial both report here, so a move
 *  bumps the owner's generation whichever socket carried it. */
export function noteProfileDoorDial(connectionId: null | string | undefined, profile: string, endpoint?: string): void {
  if (!connectionId) {
    noteFreshDraftOwnerEndpoint(freshDraftOwnerKey(PROFILE_DOOR_DRAFT_SOURCE, profile), endpoint ?? '')
  }
}

/** Make `owner`'s parked new-chat draft the current one again. Only a draft that still holds text or
 *  files comes back: one sent or emptied since has nothing, and `refuse` vetoes one the user
 *  dismissed. The parked entry is used up either way. */
function resumeParkedFreshDraft(owner: string, refuse?: (key: string) => boolean): boolean {
  const key = parkedFreshDrafts.get(owner)
  parkedFreshDrafts.delete(owner)

  if (!key || key === freshDraftScope() || retiredFreshDrafts.has(key) || refuse?.(key)) {
    return false
  }

  if (!freshDraftHasContent(key) && !hasPendingDraftSend(key)) {
    return false
  }

  activateFreshDraftKey(key)

  return true
}

/** The fresh-draft key a new-chat request lands on: `resumeOwner`'s parked draft when it still
 *  holds content (and `refuse` allows it), else a brand-new key, bound to `resumeOwner`. */
export function nextFreshDraftKey(resumeOwner?: string, refuse?: (key: string) => boolean): string {
  const key = resumeOwner && resumeParkedFreshDraft(resumeOwner, refuse) ? freshDraftScope() : rotateFreshDraftKey()

  if (resumeOwner && !retiredFreshDrafts.has(key)) {
    freshDraftOwners.set(key, resumeOwner)
  }

  return key
}

/** Test seam: forget every parked draft and owner binding. */
export function resetParkedFreshDrafts(): void {
  parkedFreshDrafts.clear()
  freshDraftOwners.clear()
  retiredFreshDrafts.clear()
  ownerEndpoints.clear()
  ownerEndpointGenerations.clear()
}
