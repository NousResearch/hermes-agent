import { atom } from 'nanostores'

import type { SessionOwnerScope } from '@/store/session-request-router'

// Client-side cache eviction (Apollo-style optimistic layer): ids the user just
// deleted/archived. The backend tree is a snapshot that still lists them until
// its next refresh, so the render-time overlay strips these so the tree matches
// the live `$sessions` cache exactly — same as the flat Recents list. Pruned on
// refresh once the server snapshot has caught up.
//
// This lives beside the session stores rather than in `projects.ts` so the
// resume path can consult it without importing the project tree (which itself
// reads `store/session`).
export const $removedSessionIds = atom<Set<string>>(new Set())

/**
 * Per-id tombstone lifecycle generations (#85163). Membership alone cannot
 * distinguish "unchanged" from an add → remove ABA cycle while a by-id
 * resolve is in flight: an archive that begins AND rolls back (failed RPC)
 * mid-request leaves membership looking untouched, yet the response raced a
 * doomed row. Immutable snapshots let async publishers reject any response
 * whose target changed, without blocking unrelated ids or a later explicit
 * resume that starts after the lifecycle has settled.
 */
export type SessionTombstoneGenerationSnapshot = ReadonlyMap<string, number>
let tombstoneGenerations: SessionTombstoneGenerationSnapshot = new Map()

// Direction of the LAST lifecycle edge per id: owner (or true for an unscoped
// removal) = tombstoned, false = released. Membership alone cannot serve
// the ingestion guard: `applyProjectTreePayload` prunes a tombstone once the
// authoritative tree no longer lists the id — correct for the tree overlay,
// but it strips the guard a stale in-flight sidebar page still needs. A page
// read before the archive commit can land after the prune and resurrect the
// row (#123685). The generation counter never resets, so "the removal
// lifecycle moved toward removed after this fetch started" stays answerable
// for the renderer's whole lifetime, prune or not.
let lastRemovalEdge: ReadonlyMap<string, boolean | SessionRemovalOwner> = new Map()

function setRemovedSessionIds(next: Set<string>, explicitReleases: string[] = []): void {
  const current = $removedSessionIds.get()
  const changed = new Set<string>()

  for (const id of current) {
    if (!next.has(id)) {
      changed.add(id)
    }
  }

  for (const id of next) {
    if (!current.has(id)) {
      changed.add(id)
    }
  }

  // The tree may have already pruned an acknowledged archive. An explicit
  // unarchive must still record a release edge for the older hydrated cache.
  for (const id of explicitReleases) {
    if (lastRemovalEdge.get(id)) {
      changed.add(id)
    }
  }

  if (!changed.size) {
    return
  }

  const generations = new Map(tombstoneGenerations)

  for (const id of changed) {
    generations.set(id, (generations.get(id) ?? 0) + 1)
  }

  // Publish the generation FIRST: a subscriber reacting to membership must
  // already observe the lifecycle change when it starts a by-id lookup.
  tombstoneGenerations = generations
  const edges = new Map(lastRemovalEdge)

  for (const id of changed) {
    edges.set(id, next.has(id) ? (removalOwners.get(id) ?? true) : false)
  }

  lastRemovalEdge = edges
  $removedSessionIds.set(next)
}

/** Generation snapshot to compare against later (see `tombstoneLifecycleChanged`). */
export function captureSessionTombstoneGenerations(): SessionTombstoneGenerationSnapshot {
  return tombstoneGenerations
}

/** True when any id's tombstone lifecycle moved since `snapshot` (ABA-safe). */
export function tombstoneLifecycleChanged(
  snapshot: SessionTombstoneGenerationSnapshot,
  ids: Array<null | string | undefined>
): boolean {
  return ids.some(id => {
    const target = id?.trim()

    if (!target) {
      return false
    }

    return snapshot.get(target) !== tombstoneGenerations.get(target)
  })
}

/** True when the id's removal lifecycle moved TOWARD removal since `snapshot`:
 *  the user archived/deleted it (or a rolled-back removal re-armed) while this
 *  request was in flight. A release edge (failed RPC, explicit unarchive) does
 *  NOT count — those must re-admit the row. Answers remain valid after the
 *  projects.tree prune drops the tombstone, because the generation counter and
 *  last-edge direction survive membership changes (#123685). */
export function sessionRemovalIntersected(
  snapshot: SessionTombstoneGenerationSnapshot,
  id: null | string | undefined
): boolean {
  const target = id?.trim()

  if (!target) {
    return false
  }

  return snapshot.get(target) !== tombstoneGenerations.get(target) && Boolean(lastRemovalEdge.get(target))
}

/** Every id the row answers to, for tombstone matching: the live id, the
 *  lineage root, and every intermediate lineage segment. dropTombstoned used
 *  to match only the tip + root, so a tombstone armed on one name let a page
 *  re-inject the same conversation under another segment id (#123685). */
export function tombstoneRowIds(session: {
  _lineage_ids?: null | string[]
  _lineage_root_id?: null | string
  id: string
}): string[] {
  return [session.id, ...(session._lineage_root_id ? [session._lineage_root_id] : []), ...(session._lineage_ids ?? [])]
}

/** Shared by project fetches and the two independently cached sidebar views.
 *  The live set covers optimistic hides; the snapshot outlives tree pruning. */
export function removedFromProjectSnapshot(
  session: Parameters<typeof tombstoneRowIds>[0] & { connection_id?: null | string; profile?: null | string },
  snapshot: SessionTombstoneGenerationSnapshot,
  removed: ReadonlySet<string>
): boolean {
  return tombstoneRowIds(session).some(id => {
    if (!removed.has(id) && !sessionRemovalIntersected(snapshot, id)) {
      return false
    }

    // Pruning drains removalOwners for Portal eviction, but a held project
    // still needs the original owner to distinguish same-id conversations.
    const owner = lastRemovalEdge.get(id.trim())
    if (!owner || owner === true) {
      return true
    }

    return (
      (owner.connectionId ?? 'local') === (session.connection_id?.trim() || 'local') &&
      owner.profile === (session.profile?.trim() || 'default')
    )
  })
}

/** The agent whose chat a tombstone removed, read off the removed row's owner tags (the same
 *  `connection_id` / `profile` the Portal caches stamp on their rows). */
export interface SessionRemovalOwner {
  connectionId: null | string
  profile: string
}

/** Who a removal belongs to: the removed row's owner tags, or (a tab acting on a bare id) the owner
 *  scope the removal was routed to. */
export type SessionRemovalOwnerSource = SessionOwnerScope | { connection_id?: null | string; profile?: null | string }

// Tombstones are keyed by id alone, but another agent can hold a chat with the same id. When the
// projects.tree prune drops a settled tombstone, only the REMOVING agent's cached copies may go.
let removalOwners: ReadonlyMap<string, SessionRemovalOwner> = new Map()

function removalOwner(source: SessionRemovalOwnerSource): SessionRemovalOwner | null {
  if (!source) {
    return null
  }

  const tags = typeof source === 'string' ? { profile: source } : source
  const connectionId = 'connectionId' in tags ? tags.connectionId : 'connection_id' in tags ? tags.connection_id : null

  return { connectionId: connectionId?.trim() || null, profile: tags.profile?.trim() || 'default' }
}

/** Hide removed chats until the backend catches up. `source` names the agent they belonged to, so
 *  the prune can later evict that agent's cached copies (and nobody else's). */
export function tombstoneSessions(ids: Array<null | string | undefined>, source?: SessionRemovalOwnerSource): void {
  const next = new Set($removedSessionIds.get())
  const owners = new Map(removalOwners)
  const owner = removalOwner(source)

  for (const id of ids) {
    const trimmed = id?.trim()

    if (trimmed) {
      next.add(trimmed)

      if (owner) {
        owners.set(trimmed, owner)
      } else {
        owners.delete(trimmed)
      }
    }
  }

  removalOwners = owners
  setRemovedSessionIds(next)
}

/** Owners of the given settled removals, forgotten as they are read (the prune's eviction list). */
export function takeSessionRemovalOwners(ids: readonly string[]): Array<[string, SessionRemovalOwner]> {
  const owners = new Map(removalOwners)
  const taken: Array<[string, SessionRemovalOwner]> = []

  for (const id of ids) {
    const owner = owners.get(id)

    if (owner) {
      taken.push([id, owner])
      owners.delete(id)
    }
  }

  removalOwners = owners

  return taken
}

export function untombstoneSessions(ids: Array<null | string | undefined>): void {
  takeSessionRemovalOwners(ids.map(id => id?.trim() ?? '').filter(Boolean))
  const next = new Set($removedSessionIds.get())
  const explicitReleases: string[] = []

  for (const id of ids) {
    const trimmed = id?.trim()

    if (trimmed) {
      next.delete(trimmed)
      explicitReleases.push(trimmed)
    }
  }

  setRemovedSessionIds(next, explicitReleases)
}

// Ids whose delete/archive RPC is still in flight. Their tombstones are pinned
// against the projects.tree prune: a refresh whose snapshot predates the
// mutation completing must NOT drop the tombstone, or the row flashes back until
// the backend catches up. Keyed by id, so concurrent deletes stay independent.
export const $sessionMutationsInFlight = atom<Set<string>>(new Set())

function mutateInFlight(ids: Array<null | string | undefined>, add: boolean): void {
  const current = $sessionMutationsInFlight.get()
  const next = new Set(current)

  for (const id of ids) {
    const trimmed = id?.trim()

    if (trimmed) {
      add ? next.add(trimmed) : next.delete(trimmed)
    }
  }

  if (next.size !== current.size) {
    $sessionMutationsInFlight.set(next)
  }
}

/** Per-id claim epoch so a superseded mutation (e.g. one that began on the
 *  outgoing gateway and settled after a switch) cannot release a newer
 *  operation's same-id claim when it ends. */
export interface SessionMutationLease {
  readonly tokens: ReadonlyMap<string, number>
}

let mutationLeaseSerial = 0
const mutationLeaseTokens = new Map<string, number>()

/** Claim the ids and return a lease; pass it to endSessionMutation to release
 *  only claims this operation still owns. */
export const beginSessionMutation = (ids: Array<null | string | undefined>): SessionMutationLease => {
  mutateInFlight(ids, true)

  const tokens = new Map<string, number>()

  for (const id of ids) {
    const trimmed = id?.trim()

    if (trimmed) {
      const token = ++mutationLeaseSerial
      mutationLeaseTokens.set(trimmed, token)
      tokens.set(trimmed, token)
    }
  }

  return { tokens }
}

export const endSessionMutation = (ids: Array<null | string | undefined>, lease?: SessionMutationLease): void => {
  const current = $sessionMutationsInFlight.get()
  const next = new Set(current)

  for (const id of ids) {
    const trimmed = id?.trim()

    if (!trimmed) {
      continue
    }

    // Without a lease, release unconditionally (the historical contract).
    // With one, an id this operation no longer owns belongs to a newer claim.
    if (lease && mutationLeaseTokens.get(trimmed) !== lease.tokens.get(trimmed)) {
      continue
    }

    next.delete(trimmed)
    mutationLeaseTokens.delete(trimmed)
  }

  if (next.size !== current.size) {
    $sessionMutationsInFlight.set(next)
  }
}

/**
 * Lift the removal markers a settled mutation still owns. A failed archive that
 * settles after a gateway switch must not repaint the new gateway's lists or
 * pins, but the tombstones it armed are still its own: leaving them makes the
 * returning gateway filter out a chat the backend never archived.
 *
 * Owner-safe: an id a newer operation re-claimed (stale lease) or tombstoned
 * for another agent's same-id copy (different owner tags) stays hidden.
 */
export function releaseOwnedTombstones(
  ids: Array<null | string | undefined>,
  lease: SessionMutationLease,
  source: SessionRemovalOwnerSource
): void {
  const owner = removalOwner(source)

  const owned = ids.filter(id => {
    const trimmed = id?.trim()

    if (
      !trimmed ||
      lease.tokens.get(trimmed) === undefined ||
      mutationLeaseTokens.get(trimmed) !== lease.tokens.get(trimmed)
    ) {
      return false
    }

    const recorded = removalOwners.get(trimmed)

    return owner
      ? Boolean(recorded && recorded.connectionId === owner.connectionId && recorded.profile === owner.profile)
      : recorded === undefined
  })

  untombstoneSessions(owned)
}

/** The session is on its way out: already tombstoned, or its delete/archive RPC
 *  is still in flight. Either way the durable row is doomed, so nothing may
 *  resume it — a resume would 404 and toast "Resume failed / Session not found"
 *  for a chat the user deliberately removed.
 *
 *  Deletion tombstones synchronously and only untombstones if the RPC fails
 *  (which restores the row and the route), so this predicate is the single
 *  answer every resume actuator asks. */
export function isSessionRemovalPending(sessionId: null | string | undefined): boolean {
  const id = sessionId?.trim()

  if (!id) {
    return false
  }

  return $removedSessionIds.get().has(id) || $sessionMutationsInFlight.get().has(id)
}
