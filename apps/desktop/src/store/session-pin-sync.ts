/**
 * Reconcile the sidebar's pins with the backend "keep" flag, both directions.
 *
 * Pins drive the sidebar UI out of `$pinnedSessionIds` (localStorage), but the
 * durable record is `sessions.pinned` in each profile's state.db. Two things
 * depend on the backend copy: the `sessions.auto_archive` sweep runs
 * server-side and would otherwise hide a pinned chat, and a second Desktop app
 * pointed at the same gateway has its own, separate localStorage.
 *
 * Push: PATCH `pinned` whenever the local set changes, and re-assert the whole
 * set at boot — which transparently migrates pre-existing pins with no user
 * action.
 *
 * Pull: session rows now carry `pinned`, and the list endpoints back-fill
 * pinned conversations past their LIMIT, so a row's absence from a page no
 * longer says anything about its pin state. That makes the server row
 * authoritative: adopt pins this app hasn't seen, and drop local pins the
 * server says are gone. Only rows actually present in the payload are
 * consulted, so a backend predating the flag (`pinned === undefined`) leaves
 * the local set untouched — and a page that predates one of our own writes is
 * fenced out until a later page confirms the value we wrote.
 */

import { atom, batch } from 'nanostores'

import { ambientOwnerConnectionId } from '@/api/client'
import { setSessionPinnedRemote } from '@/hermes'
import {
  activeConnectionScopeSuffix,
  activeGatewayScopeSuffix,
  connectionScopeSuffix,
  onConnectionScopeApplied,
  onConnectionScopeChange
} from '@/lib/connection-scoped'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $pinnedSessionIds, pinSession, unpinSession } from '@/store/layout'
import { $unsyncedPinIds, $unsyncedUnpinIds, setJournaled } from '@/store/pinned-sessions'
import { $portalNonExplicitShelfSessions, $portalProjectSessions } from '@/store/portal-projects'
import { $portalCarriedSessions, $portalNoProjectPreviewSessions } from '@/store/portal-projects-carried'
import { patchPortalSessionRows, type PortalSessionOwner, portalSessionRows } from '@/store/portal-session-rows'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import {
  $connection,
  $cronSessions,
  $messagingSessions,
  $sessions,
  sessionMatchesStoredId,
  sessionPinId,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from '@/store/session'
import { isSessionRemovalPending } from '@/store/session-removal'
import type { SessionInfo } from '@/types/hermes'

// pin ids we've successfully PATCHed pinned=true this session.
const mirrored = new Set<string>()

/** Pin ids loaded from storage that no server row has answered for yet (#152798). */
const unverified = new Set<string>()

/**
 * How a change to the pin set is told apart from a repaint. A repaint loads another gateway's stored
 * pins (or, at boot, this one's): a cache the server must answer for. Anything else is the user's
 * own pin or unpin. `seededScope` is the gateway scope whose stored pins were last read as a cache
 * and `seededValue` the very array read, so the repaint's own listener call, whichever of the
 * connection and pin listeners runs first, is never taken for an edit; `listenerScope` is the scope
 * the pin listener last saw, so a repaint that arrives before the seed is not one either.
 */
let seededScope: null | string = null
let seededValue: readonly string[] | null = null
let listenerScope = ''

/** Moves on every gateway switch: a write's callback from the previous gateway must not touch the
 *  bookkeeping or the journals, which now describe this one. */
let scopeGeneration = 0

/** Above 0 while this module itself moves the pin set to match the server (not the user's edit). */
let internalEdits = 0

/** Ids the dead-session prune is about to drop: their removal is no unpin to send. */
const ignoredEdits = new Set<string>()

/** Track a pin made here whose pinned=true write the gateway has not acknowledged. Unlike a
 *  cached pin, it is intent the server never saw, so a restart must still push it. */
function markUnsynced(id: string, unsynced: boolean, scope?: string): void {
  setJournaled($unsyncedPinIds, id, unsynced, scope)
}

/** The same for an unpin: a restart must still send pinned=false. */
function markUnsyncedUnpin(id: string, unsynced: boolean, scope?: string): void {
  setJournaled($unsyncedUnpinIds, id, unsynced, scope)
}

/** Record the user's own edit to the pin set, before any connection is ready to send it. */
function recordPinEdit(next: readonly string[], previous: readonly string[]): void {
  const before = new Set(previous)
  const after = new Set(next)

  for (const id of next) {
    if (!before.has(id) && !ignoredEdits.delete(id)) {
      unverified.delete(id)
      markUnsyncedUnpin(id, false)
      markUnsynced(id, true)
    }
  }

  for (const id of previous) {
    if (!after.has(id) && !ignoredEdits.delete(id)) {
      markUnsynced(id, false)
      markUnsyncedUnpin(id, true)
    }
  }
}

/**
 * Per pin id, how many pins and unpins made in this app have reached the pin
 * set, not counting ones adopted from a page or settled from the sidebar. A
 * write already out when the count moves is older than the user's intent.
 */
const localToggles = new Map<string, number>()

export function localPinToggleCount(id: string): number {
  return localToggles.get(id) ?? 0
}

function countLocalToggle(id: string): void {
  localToggles.set(id, localPinToggleCount(id) + 1)
}

/**
 * The local toggle counts for a row's conversation, by every id it can be
 * pinned under. A row on a gateway the pin set is not scoped to cannot be
 * touched by it, so its snapshot never moves.
 */
export function localPinToggles(row: SessionInfo): string {
  if (!ownedByPinScope(row)) {
    return ''
  }

  return [sessionPinId(row), row.id, ...(row._lineage_ids ?? [])].map(localPinToggleCount).join()
}
// pin ids awaiting their row so we can resolve the owning profile before PATCH.
const pending = new Set<string>()
// Writes we've issued, id -> the value we wrote and when. A list page already
// in flight when we PATCH still carries the OLD value, and it can land after
// our ack — so the ack is not proof the page we're reading is newer than the
// write. Hold the guard until a page actually CONFIRMS the written value,
// with a cooldown so a row that never comes back can't fence itself forever.
const unconfirmed = new Map<string, { at: number; value: boolean }>()
// Marker stamped on rows this module repainted to match a local toggle. They
// carry OUR intent, not the server's, so they may never confirm (release) a
// write guard — only a row a real list page delivered can do that. It is an
// enumerable symbol so a value copy (`{ ...row }`) carries it too: rows are
// re-spread on ordinary user paths (touchSessionActivity on send,
// applySessionTitle on rename), and identity-keyed tracking would drop
// exactly those copies, letting our own painted value read as a remote
// confirmation and release the guard mid-flight.
const optimisticPin = Symbol('optimisticPin')

type OptimisticSessionRow = SessionInfo & { [optimisticPin]?: true }

function isOptimisticRow(row: SessionInfo): boolean {
  return (row as OptimisticSessionRow)[optimisticPin] === true
}

/**
 * The ids `unconfirmed` currently fences, for readers outside this module.
 *
 * The sidebar's Pinned section falls back to the server `pinned` flag for rows
 * the local set doesn't know about, and that fallback needs the same fence the
 * pull pass uses: a row whose flag our own in-flight write contradicts is not
 * news, it's the past. Without it an unpin re-lists the session under Pinned
 * until the next page lands.
 *
 * Re-published only when the key set actually changes, so a sidebar memo keyed
 * on it survives an ordinary session refresh.
 */
export const $unconfirmedPinWrites = atom<ReadonlySet<string>>(new Set())

// How long an unconfirmed write outranks a page that contradicts it. Long
// enough to cover a list request issued just before the PATCH (those are the
// slow ones), short enough that a genuine server-side change still wins.
const WRITE_GUARD_MS = 10_000

// A newer shared pin write supersedes older optimistic values in other pin surfaces.
export const $sessionPinWriteIntent = atom<{
  id: string
  connectionId: string | null
  profile: string
  value: boolean
} | null>(null)

function publishUnconfirmed(): void {
  const published = $unconfirmedPinWrites.get()

  if (published.size === unconfirmed.size && [...unconfirmed.keys()].every(id => published.has(id))) {
    return
  }

  $unconfirmedPinWrites.set(new Set(unconfirmed.keys()))
}

function profileFor(pinId: string): null | string | undefined {
  return loadedRowFor(pinId)?.profile
}

/** The machine the primary socket's pool belongs to: `local` for a local primary, else its registry
 *  id. A primary with no id describes no machine, and the ambient request tag answers instead. */
function primaryConnectionOwner(): string | undefined {
  const primary = $primaryGatewayRoute.get()

  return primary.mode === 'local' ? 'local' : primary.connectionId?.trim() || undefined
}

/** The machine the pin set follows: `$connection` is rescoped on every gateway pick. */
function ambientConnectionOwner(): string {
  return $connection.get()?.connectionId?.trim() || ambientOwnerConnectionId() || 'local'
}

/** The machine a row answers to. Its own tag wins; an untagged row belongs to the primary pool,
 *  except inside a Portal cache, whose map key names the machine the copy was read from (`local` for
 *  a `[null, profile]` agent key). Reading untagged Portal rows as "whatever the primary route says"
 *  adopted leftover local rows into a newly-fronted remote gateway's pin set. */
function rowConnectionId(row: SessionInfo, portalOwner?: string): string {
  const tag = row.connection_id?.trim()

  if (tag) {
    return tag === 'local' ? 'local' : tag
  }

  return portalOwner?.trim() || primaryConnectionOwner() || ambientOwnerConnectionId() || 'local'
}

/**
 * Whether `row` lives on the gateway the pin set is scoped to.
 *
 * `$pinnedSessionIds` follows `$connection` (setConnection rescopes it), but
 * the loaded slices can hold other gateways' rows: a gateway pick publishes
 * the new connection while the previous one's rows are still painted, and
 * kept gateways pool their rows into the same lists. Another gateway's
 * `pinned` flag says nothing about this gateway's state.db, and a PATCH for it
 * would ride the ambient connection to a backend that never had the row. A
 * row with no `connection_id` belongs to the primary pool (the row stamp never
 * tags `local` or the primary's own rows), unless a Portal cache key names its
 * machine; a descriptor that names no connection falls back to the ambient
 * owner id (the request scope's tag, or `local` for the local pool).
 */
function ownedByPinScope(row: SessionInfo, portalOwner?: string): boolean {
  return rowConnectionId(row, portalOwner) === ambientConnectionOwner()
}

function loadedSessionRows(): SessionInfo[] {
  return [...$sessions.get(), ...$cronSessions.get(), ...$messagingSessions.get(), ...portalSessionRows()].filter(row =>
    ownedByPinScope(row)
  )
}

/**
 * The row a stored pin id resolves to, across every slice. Same tie-break as
 * `rowsByPinId`: when two profiles share the id, the write must target the
 * row the pull adopted — the active gateway's — or an unpin PATCHes the other
 * profile and the next page re-adopts the pin.
 */
function loadedRowFor(pinId: string): SessionInfo | undefined {
  const rows = loadedSessionRows().filter(row => sessionMatchesStoredId(row, pinId))
  const gateway = normalizeProfileKey($activeGatewayProfile.get())

  return rows.find(row => normalizeProfileKey(row.profile) === gateway) ?? rows[0]
}

/**
 * One authoritative row per durable pin id. Session ids are only unique inside
 * a profile, so the cross-profile list can legitimately hold two rows with the
 * same `sessionPinId` but different `pinned` flags (copied/imported profile
 * databases). Iterating both would pin then unpin the same id in one pass and
 * re-fire `reconcile` forever — the runaway that overflows nanostores'
 * listenerQueue. Collapse to a single row per id, preferring the active
 * gateway's profile (the same tie-break `resolveLoadedRow` uses), so the pull
 * is deterministic and never oscillates.
 */
function rowsByPinId(rows: readonly SessionInfo[]): Map<string, SessionInfo> {
  const byId = new Map<string, SessionInfo>()
  const gateway = normalizeProfileKey($activeGatewayProfile.get())

  for (const row of rows) {
    const pinId = sessionPinId(row)
    const existing = byId.get(pinId)

    if (!existing) {
      byId.set(pinId, row)

      continue
    }

    // Prefer the active gateway's profile; otherwise keep the first seen.
    if (normalizeProfileKey(row.profile) === gateway && normalizeProfileKey(existing.profile) !== gateway) {
      byId.set(pinId, row)
    }
  }

  return byId
}

/**
 * Paint the local intent onto every loaded row for `pinId`, in every slice.
 *
 * Without this the cached row keeps the pre-toggle flag until a page replaces
 * it — and a row kept alive as a survivor (open tile, selection, recently
 * settled, or simply no refresh yet) never is. Once the write guard's cooldown
 * lapsed, the next unrelated slice change read that frozen `pinned: true` as a
 * remote pin and re-listed the chat the user had just unpinned (and the mirror
 * image for a fresh pin). Rows without the flag (backend predating it) are left
 * alone so the pull still has no opinion on them.
 */
function applyRowPinned(
  pinId: string,
  pinned: boolean,
  profile?: null | string,
  markMatching = false,
  connectionId?: null | string
): void {
  // Session ids are only unique per profile; when the write names its owner,
  // leave a same-id twin in another profile carrying its own server flag.
  const owner = profile == null ? null : normalizeProfileKey(profile)
  // A named owner fences the paint to that machine: the same chat can be cached
  // for the local pool and for a remote gateway, and one gateway's write must
  // never flip the other's copy.
  const connection = connectionId?.trim()
    ? connectionId.trim() === 'local'
      ? 'local'
      : connectionId.trim()
    : undefined

  const patchRows = (rows: SessionInfo[], portalOwner?: PortalSessionOwner): SessionInfo[] => {
    let changed = false

    const next = rows.map(row => {
      if (
        typeof row.pinned !== 'boolean' ||
        (row.pinned === pinned && (!markMatching || (row as OptimisticSessionRow)[optimisticPin])) ||
        !sessionMatchesStoredId(row, pinId) ||
        !(connection
          ? rowConnectionId(row, portalOwner?.connectionId) === connection
          : ownedByPinScope(row, portalOwner?.connectionId)) ||
        (owner != null && normalizeProfileKey(row.profile) !== owner)
      ) {
        return row
      }

      changed = true
      const updated: OptimisticSessionRow = { ...row, pinned, [optimisticPin]: true }

      return updated
    })

    return changed ? next : rows
  }

  setSessions(patchRows)
  setCronSessions(patchRows)
  setMessagingSessions(patchRows)
  patchPortalSessionRows(patchRows)
}

/** PATCH the flag, guarding reads against pages that predate the write. */
function writePin(id: string, pinned: boolean, profile?: null | string, connectionId?: null | string): Promise<void> {
  const ownerConnectionId =
    connectionId?.trim() || $connection.get()?.connectionId?.trim() || ambientOwnerConnectionId() || null
  const resolvedProfile = normalizeProfileKey(profile || $activeGatewayProfile.get())
  $sessionPinWriteIntent.set({
    id,
    connectionId: ownerConnectionId,
    profile: resolvedProfile,
    value: pinned
  })
  unconfirmed.set(id, { at: Date.now(), value: pinned })
  applyRowPinned(id, pinned, profile, false, connectionId)

  const scopeConnectionId = connectionId?.trim() || $connection.get()?.connectionId?.trim() || ''
  const scope = scopeConnectionId ? { connectionId: scopeConnectionId, profile: resolvedProfile } : profile

  const generation = scopeGeneration

  return setSessionPinnedRemote(id, pinned, scope).then(
    () => {
      // Deliberately NOT cleared here: a list request issued before this PATCH
      // can still land after the ack carrying the pre-write value. The guard
      // is released by pullRemotePins when a page confirms the written value,
      // or by the cooldown if none ever does.
    },
    (err: unknown) => {
      // A failed write leaves the server on the old value, so the guard would
      // be fencing out the truth. Drop it and let the page win.
      // The painted rows are left as-is (pin or unpin alike): a failed pin is
      // retried by the caller (repainting here would fire a reconcile before
      // that retry is booked and drop the pin), a failed unpin keeps the local
      // value until the next real page, and the next page replaces them anyway.
      if (generation === scopeGeneration) {
        unconfirmed.delete(id)
        publishUnconfirmed()
      }

      throw err
    }
  )
}

/**
 * Remember that this pass accepted `row`'s unpin, so the Portal copies still
 * saying `pinned: true` can be cleared once the loop is done. A row we held is
 * the server's answer once both fences passed; one that confirmed (or outlived)
 * a write guard is equally final. Rows we painted ourselves carry our intent,
 * not the server's, and a row with no local hold and no guard settles nothing.
 */
function recordAcceptedUnpin(
  unpinned: Map<string, string>,
  pinId: string,
  row: SessionInfo,
  heldLocally: boolean,
  guard: { at: number; value: boolean } | undefined
): void {
  if (row.pinned || isOptimisticRow(row) || (!heldLocally && !guard)) {
    return
  }

  unpinned.set(pinId, normalizeProfileKey(row.profile))
}

/**
 * Clear `pinned: true` from every Portal copy of an unpin this pass accepted.
 *
 * The caches outlive a list page: once recents rolls the row off (it is no
 * longer a survivor `mergeSessionPage` keeps), a stale copy here is the only
 * row left and the very next pass adopts its pin right back. This is a repaint,
 * not a write — the server already holds `false` — and the callback hands back
 * its input when nothing matched, so no unrelated pass republishes a slice.
 */
function carryAcceptedUnpins(unpinned: ReadonlyMap<string, string>): void {
  if (!unpinned.size) {
    return
  }

  patchPortalSessionRows((rows, owner) => {
    let changed = false

    const next = rows.map(row => {
      if (
        !row.pinned ||
        unpinned.get(sessionPinId(row)) !== normalizeProfileKey(row.profile?.trim() || owner.profile) ||
        !ownedByPinScope(row, owner.connectionId)
      ) {
        return row
      }

      changed = true

      return { ...row, pinned: false }
    })

    return changed ? next : rows
  })
}

/**
 * Settle a pin read from storage against the first row that answers for it:
 * adopt it (already pinned server-side) or drop it locally without a PATCH.
 * Clearing it before the caller's branches keeps the nested reconcile an unpin
 * fires from seeing it as a tracked pin to write (#152798).
 */
function settleCachedPin(pinId: string, row: { id: string; pinned?: boolean | null }): void {
  const cachedId = unverified.has(pinId) ? pinId : unverified.has(row.id) ? row.id : null

  if (!cachedId) {
    return
  }

  unverified.delete(cachedId)

  if (row.pinned) {
    mirrored.add(cachedId)
  }
}

/**
 * Adopt the server's pin state for every row in the current page.
 *
 * Runs after the push pass so local intent is already fenced (`pending` /
 * `unconfirmed`) by the time the page is read — a fresh local toggle whose
 * PATCH hasn't landed yet must win over the stale row, not be reverted by it
 * (#74570). Remote pins adopted here are marked mirrored before the local set
 * changes, so the re-entrant reconcile doesn't echo them back as a PATCH.
 */
function pullRemotePins(): void {
  const local = new Set($pinnedSessionIds.get())
  // Unpins this pass accepted, pin id -> the profile that owns the row. A chat
  // recents just confirmed unpinned can still have a `pinned: true` copy in a
  // Portal cache, and the caches outlive a page: once recents rolls the row off
  // (`mergeSessionPage` keeps only working/pinned ids), that copy is the only
  // row left and the next pass would adopt the pin right back. Clear the cached
  // copies below without a PATCH — the server already holds `false`.
  const unpinned = new Map<string, string>()

  for (const row of rowsByPinId(loadedSessionRows()).values()) {
    // A backend without the flag has no opinion; never act on `undefined`.
    if (typeof row.pinned !== 'boolean') {
      continue
    }

    // Pins are keyed on the durable lineage root so they survive compression
    // tip rotation; the row may surface under either identity.
    const pinId = sessionPinId(row)
    const heldLocally = local.has(pinId) || local.has(row.id)

    // A write of ours this page may predate. Confirmed (page agrees) → release
    // the guard, the server has caught up. Contradicted but still inside the
    // cooldown → the page was almost certainly issued before our PATCH, so our
    // write is newer: skip the row. Contradicted past the cooldown → no page
    // ever confirmed us, so stop fencing and let the server win.
    const guardKey = unconfirmed.has(pinId) ? pinId : unconfirmed.has(row.id) ? row.id : null
    const guard = guardKey ? unconfirmed.get(guardKey) : undefined

    if (guard && guardKey) {
      if (isOptimisticRow(row)) {
        // Our own painted row agrees by construction (as does any value copy
        // of it — the marker is enumerable and spreads with the row), so it is
        // not a confirmation. Let the cooldown retire the guard as usual; the
        // row then matches the local set and the checks below are a no-op.
        if (Date.now() - guard.at >= WRITE_GUARD_MS) {
          unconfirmed.delete(guardKey)
        }
      } else if (guard.value === row.pinned) {
        unconfirmed.delete(guardKey)
      } else if (Date.now() - guard.at < WRITE_GUARD_MS) {
        continue
      } else {
        unconfirmed.delete(guardKey)
      }
    }

    // Local intent still waiting on its PATCH (row unresolved when the push
    // pass ran) is also newer than the page — never revert it.
    if (pending.has(pinId) || pending.has(row.id)) {
      continue
    }

    recordAcceptedUnpin(unpinned, pinId, row, heldLocally, guard)
    settleCachedPin(pinId, row)

    if (row.pinned && !heldLocally) {
      // Mark mirrored first: pinSession fires the pin listener synchronously,
      // and the nested reconcile must not see this as a new pin to PATCH.
      mirrored.add(pinId)
      pinSession(pinId)
    } else if (!row.pinned && heldLocally) {
      // Same discipline on the way down: forget the mirror before the nested
      // reconcile runs, or it re-PATCHes pinned=false the server already has.
      mirrored.delete(pinId)
      mirrored.delete(row.id)
      unpinSession(local.has(pinId) ? pinId : row.id)
    }
  }

  carryAcceptedUnpins(unpinned)
}

// Re-entrancy guard: reconcile() is subscribed to every loaded-session slice
// and $pinnedSessionIds, and pullRemotePins() mutates $pinnedSessionIds (via
// pinSession/unpinSession), which fires reconcile() again synchronously.
// Without this guard, a session whose pin state oscillates — two rows with the
// same durable id but conflicting `pinned` flags, possible when profile
// databases share session ids — drives an unbounded re-entrant loop that
// overflows nanostores' shared listenerQueue and crashes the renderer with
// `RangeError: Invalid array length`.
let reconciling = false

function reconcile(): void {
  if (reconciling) {
    return
  }

  reconciling = true

  try {
    reconcileInner()
  } finally {
    reconciling = false
    // One publish per top-level pass: writePin adds guards and pullRemotePins
    // retires them, and re-entrant calls above returned without touching either.
    publishUnconfirmed()
  }
}

/**
 * A repaint loaded `current` from storage: every id is a cache the server must
 * answer for, except pins made here whose write was never acknowledged.
 */
function seedCachedPins(current: ReadonlySet<string>): void {
  const unsynced = $unsyncedPinIds.get()

  for (const id of current) {
    if (!unsynced.includes(id)) {
      unverified.add(id)
    }
  }

  const kept = unsynced.filter(id => current.has(id))

  if (kept.length !== unsynced.length) {
    $unsyncedPinIds.set(kept)
  }
}

/** Read the current gateway's stored pins as a cache, once per gateway scope. */
function seedScope(): void {
  const scope = activeGatewayScopeSuffix()

  if (seededScope === scope) {
    return
  }

  const current = new Set($pinnedSessionIds.get())
  seededScope = listenerScope = scope
  seededValue = $pinnedSessionIds.get()
  seedCachedPins(current)
  replayUnsyncedUnpins(current)
}

/** PATCH pinned=false for `id`; its journal entry goes once the gateway acknowledges it. */
function sendUnpin(id: string): void {
  const row = loadedRowFor(id)
  const scope = activeGatewayScopeSuffix()

  void writePin(id, false, row?.profile ?? profileFor(id), row?.connection_id).then(
    () => markUnsyncedUnpin(id, false, scope),
    () => {}
  )
}

/** Unpins made here that the gateway never acknowledged (offline, a failed write) are sent again
 *  once this gateway's stored pins are read; one the user pinned again since is not. */
function replayUnsyncedUnpins(current: ReadonlySet<string>): void {
  for (const id of $unsyncedUnpinIds.get()) {
    if (current.has(id)) {
      markUnsyncedUnpin(id, false)
    } else if (!isSessionRemovalPending(id)) {
      sendUnpin(id)
    }
  }
}

function reconcileInner(): void {
  // Config/session REST is only reachable through the Electron bridge.
  if (!window.hermesDesktop) {
    return
  }

  // The pin set has to be the scope of the published connection. setConnection
  // publishes $connection BEFORE it rescopes the connection-scoped stores, so
  // a reconcile that runs in that gap sees $pinnedSessionIds still holding the
  // previous (bare/local) list and pushes it to the remote gateway, re-pinning
  // chats the user unpinned there. Wait for the rescope — it repaints the pin
  // set from the new scope, whose listener runs reconcile again.
  const connection = $connection.get()

  if (!connection || activeConnectionScopeSuffix() !== connectionScopeSuffix(connection)) {
    return
  }

  // Push before pull. The pin listener fires synchronously on a local toggle,
  // so this reconcile runs before the PATCH for that toggle exists anywhere.
  // The push pass below records the intent (`pending`, then `unconfirmed` via
  // writePin) — only then may the pull read the page, where those fences stop
  // the still-stale row from silently reverting the user's action (#74570).
  seedScope()
  const current = new Set($pinnedSessionIds.get())

  // Unpinned: anything we were tracking that's no longer in the set.
  for (const id of new Set([...mirrored, ...pending, ...unverified])) {
    if (!current.has(id)) {
      mirrored.delete(id)
      pending.delete(id)
      unverified.delete(id)
      markUnsynced(id, false)
      countLocalToggle(id)

      // Removal owns the durable write; a separate unpin would race its
      // revision snapshot. Archive clears the pin in the same PATCH.
      if (!isSessionRemovalPending(id)) {
        sendUnpin(id)
      }
    }
  }

  // Newly pinned: hold until we can resolve the row (for its profile). A pin
  // read from storage is not a click: it waits for its row to settle it.
  for (const id of current) {
    if (mirrored.has(id) || pending.has(id)) {
      continue
    }

    if (!unverified.has(id)) {
      pending.add(id)
      markUnsynced(id, true)
      countLocalToggle(id)

      continue
    }

    const row = loadedRowFor(id)

    if (row && typeof row.pinned !== 'boolean') {
      unverified.delete(id)
      pending.add(id)
      countLocalToggle(id)
    }
  }

  // Flush whatever we can resolve now; unresolved ids (row not loaded yet)
  // retry on the next loaded-session slice change.
  for (const id of [...pending]) {
    const row = loadedRowFor(id)

    if (!row) {
      continue
    }

    pending.delete(id)
    mirrored.add(id)
    const generation = scopeGeneration
    const scope = activeGatewayScopeSuffix()
    void writePin(id, true, row.profile, row.connection_id).then(
      // Cleared in the gateway that acknowledged it, even after a switch: left there, its next
      // visit would replay pinned=true over whatever that gateway holds by then.
      () => markUnsynced(id, false, scope),
      () => {
        // Let a later reconcile retry the mirror (the journal keeps it for another gateway's turn).
        if (generation === scopeGeneration) {
          mirrored.delete(id)
          pending.add(id)
        }
      }
    )
  }

  pullRemotePins()
}

// Sync once, then re-sync on pin-set and session-list changes. Call once per app.
export function watchSessionPins(): void {
  // A connection rescope repaints $pinnedSessionIds from the new backend's
  // storage scope; the mirrored/pending/unconfirmed bookkeeping describes
  // the PREVIOUS backend and must reset before that reload reconciles.
  onConnectionScopeChange(resetSessionPinMirror)
  // Seed as soon as the new scope's pins are loaded, not at the next reconcile: when both scopes
  // store the same (often empty) list no change fires, and a pin made next would read as a cache.
  onConnectionScopeApplied(() => {
    if (window.hermesDesktop) {
      seedScope()
    }

    reconcile()
  })
  reconcile()
  // A connection published before the scope repaint (the local connection
  // never rescopes) still has to be reconciled once the publish lands: the
  // reconcile that ran at module init found no connection yet.
  $connection.listen(reconcile)
  listenerScope = activeGatewayScopeSuffix()
  $pinnedSessionIds.listen((next, previous) => {
    const scope = activeGatewayScopeSuffix()
    // The user's edit, not a repaint and not this module matching the server: journal it now, so
    // it survives a restart even before any connection could send it.
    const edit = !reconciling && internalEdits === 0 && scope === listenerScope && next !== seededValue
    listenerScope = scope

    if (edit) {
      recordPinEdit(next, previous)
    }

    reconcile()
  })
  $sessions.listen(reconcile)
  $cronSessions.listen(reconcile)
  $messagingSessions.listen(reconcile)
  // The Portal sidebar renders these next to `$sessions`, and a chat past the
  // page limit may live only here. A cache load is what makes its row resolvable,
  // so it must re-run the push/pull passes.
  $portalProjectSessions.listen(reconcile)
  $portalNonExplicitShelfSessions.listen(reconcile)
  $portalCarriedSessions.listen(reconcile)
  $portalNoProjectPreviewSessions.listen(reconcile)
}

/**
 * Forget what we've mirrored, because the backend we mirrored it TO is gone.
 *
 * `mirrored` / `pending` / `unconfirmed` all mean "relative to the gateway we
 * are talking to". After a soft switch the next backend has its own state.db
 * and has never seen these pins, but `mirrored` would report them as already
 * pushed and suppress the PATCHes — so the user's pins silently fail to reach
 * the new gateway (and its auto-archive sweep is free to hide them). Dropping
 * the bookkeeping makes the next reconcile re-assert the whole set, which is
 * the same path that migrates pre-existing pins at boot.
 */
export function resetSessionPinMirror(): void {
  // The repaint that follows is storage, not a click: the next reconcile reads it as a cache
  // (`seededScope`), and writes still out for the previous gateway are fenced off.
  scopeGeneration += 1
  mirrored.clear()
  pending.clear()
  // The previous scope's cached pins are not this gateway's; tracked, the
  // repaint would read them as unpins and PATCH pinned=false here.
  unverified.clear()
  unconfirmed.clear()
  publishUnconfirmed()
}

/**
 * Forget one id's sync bookkeeping. The dead-session prune calls this before
 * unpinning a pin whose session is gone, so the reconcile listener (fired
 * synchronously by `unpinSession`) doesn't re-PATCH the dead id — which would
 * produce exactly the 404 the prune exists to remove.
 */
export function forgetPinSyncState(id: string): void {
  mirrored.delete(id)
  pending.delete(id)
  unverified.delete(id)
  markUnsynced(id, false)
  markUnsyncedUnpin(id, false)
  unconfirmed.delete(id)
  ignoredEdits.add(id)
}

/**
 * A pin or unpin written outside this module (the Portal sidebar PATCHes the
 * row itself) has reached the backend. Record it the way writePin records its
 * own writes, minus the PATCH: a guard fences a loaded row or a late page that
 * still carries the old value, loaded rows are repainted, and the local pin set
 * follows. Left behind there, an unpinned chat's id whose row is not loaded
 * stays `pending`, and the push pass re-PATCHes it pinned=true as soon as the
 * row loads, so an older chat unpinned in the sidebar came back to Pinned.
 *
 * Only for a row on the gateway the pin set is scoped to, and, since pins omit
 * the profile, not when the id resolves to a same-id chat in another profile.
 * The caller skips a write a newer local toggle superseded.
 */
export function settleRemotePinWrite(row: SessionInfo, pinned: boolean): void {
  const pinId = sessionPinId(row)
  const profile = normalizeProfileKey(row.profile)
  // Pins omit the profile: an id that resolves to a same-id chat in another
  // profile is that chat's pin, not this one's.
  const ownedHere = (id: string) => {
    const resolved = loadedRowFor(id)

    return !resolved || normalizeProfileKey(resolved.profile) === profile
  }

  // A row on another machine (a kept secondary gateway), or an id that belongs
  // to a same-id chat in another profile, must not move this window's pin set.
  // Its own cached copies still have to learn the value the sidebar just
  // PATCHed: leaving the stale `pinned: true` behind makes the chat return to
  // Pinned the moment the caller's 10 s guard expires. Paint strictly under the
  // row's own (connection, profile) and touch no bookkeeping.
  if (!ownedByPinScope(row) || !ownedHere(pinId)) {
    applyRowPinned(pinId, pinned, row.profile, true, rowConnectionId(row))

    return
  }

  // Every held id this conversation resolves to: the header can hold an older
  // tip of the lineage, not just its root or the current id.
  const held = $pinnedSessionIds
    .get()
    .filter(candidate => sessionMatchesStoredId(row, candidate) && ownedHere(candidate))
  const ids = held.length ? held : [pinId]

  // One reconcile, after every change here: a pass that saw half of it (a
  // still-held id no longer pending, say) would PATCH pinned=true.
  internalEdits += 1
  try {
    batch(() => {
      // The pull looks a guard up by the row's root or current id, so the root
      // is guarded too when only an older tip is held.
      for (const id of new Set([...ids, pinId])) {
        pending.delete(id)
        unverified.delete(id)
        markUnsynced(id, false)
        unconfirmed.set(id, { at: Date.now(), value: pinned })
      }

      // Loaded rows already showing the value are marked too: a row cached
      // before this write is no confirmation of it, so only a later real page
      // releases the guard.
      applyRowPinned(pinId, pinned, row.profile, true, rowConnectionId(row))

      // The mirror matches what the backend now has, so the push pass sends
      // nothing, now or once the row loads.
      for (const id of ids) {
        if (pinned) {
          mirrored.add(id)
        } else {
          mirrored.delete(id)
        }
      }

      if (pinned && !held.length) {
        pinSession(pinId)
      } else if (!pinned) {
        held.forEach(id => unpinSession(id))
      }

      for (const id of new Set([...ids, pinId])) {
        markUnsyncedUnpin(id, false)
      }
    })
  } finally {
    internalEdits -= 1
  }
  publishUnconfirmed()
}
