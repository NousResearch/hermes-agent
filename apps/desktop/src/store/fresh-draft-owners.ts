import { activateFreshDraftKey, freshDraftScope, rotateFreshDraftKey, takeSessionDraft } from './composer'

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

/** Make `owner`'s parked new-chat draft the current one again. Only a draft that still holds text or
 *  files comes back: one sent or emptied since has nothing, and `refuse` vetoes one the user
 *  dismissed. The parked entry is used up either way. */
function resumeParkedFreshDraft(owner: string, refuse?: (key: string) => boolean): boolean {
  const key = parkedFreshDrafts.get(owner)
  parkedFreshDrafts.delete(owner)

  if (!key || key === freshDraftScope() || retiredFreshDrafts.has(key) || refuse?.(key)) {
    return false
  }

  if (!freshDraftHasContent(key)) {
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
}
