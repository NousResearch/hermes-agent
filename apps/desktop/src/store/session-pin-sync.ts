/**
 * Reconcile the sidebar's pins with the backend "keep" flag, both directions.
 *
 * Pins drive the sidebar UI out of `$pinnedSessionIds` (localStorage), but the
 * durable record is `sessions.pinned` in each profile's state.db. Two things
 * depend on the backend copy: the `sessions.auto_archive` sweep runs
 * server-side and would otherwise hide a pinned chat, and a second Desktop app
 * pointed at the same gateway has its own, separate localStorage.
 *
 * Push: PATCH user edits, including ones still awaiting acknowledgement at
 * restart. Only a live row without a pin flag warrants migrating a cached pin.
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

import {
  ambientOwnerConnectionId,
  getApiRequestConnection,
  getApiRequestProfile,
  type ProfileScope,
  sessionMutationOwnerPin
} from '@/api/client'
import { setSessionPinnedRemote } from '@/hermes'
import {
  activeConnectionScopeSuffix,
  activeGatewayScopeSuffix,
  connectionScopeSuffix,
  onConnectionScopeChange
} from '@/lib/connection-scoped'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $pinnedSessionIds, adoptPinnedSession, dropPinnedSession } from '@/store/layout'
import {
  type PinIntent,
  type PinIntents,
  readPinIntents,
  setPinIntentSink,
  updatePinIntent,
  withoutPinIntent
} from '@/store/pinned-sessions'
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
import { isSessionNotFoundError } from '@/store/session-gone-latch'
import { isSessionRemovalPending } from '@/store/session-removal'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'
import type { SessionInfo } from '@/types/hermes'

// pin ids we've successfully PATCHed pinned=true this session.
const mirrored = new Set<string>()

/** Pin ids loaded from storage that no server row has answered for yet (#152798). */
const unverified = new Set<string>()

/** Moves on every gateway switch: a write's callback from the previous gateway must not touch the
 *  bookkeeping, which now describes this one. */
let scopeGeneration = 0

/** Intents with a write out, id -> the rev it carries: one PATCH per edit, not one per reconcile. */
const inflight = new Map<string, number>()

let lastRev = 0

/** Edits the gateway answered it cannot apply to this chat now. Every list refresh reconciles, so resending
 *  each time PATCHed one broken chat every few seconds for days (#155582). The edit stays journaled and is
 *  resent at a growing interval; a new edit (another rev) is sent at once. */
const refusedWrites = new Map<string, { delay: number; retryAt: number; rev: number | undefined }>()
const REFUSED_RETRY_MS = 10_000
const REFUSED_RETRY_MAX_MS = 15 * 60_000

/** The chat is not there for this edit: the read routes answer "Session not found", the mutation route
 *  only its bare reason (`404: {"detail":"not_found"}`). */
function isChatGoneForEdit(error: unknown): boolean {
  return isSessionNotFoundError(error) || /\bnot_found\b/.test(String((error as Error)?.message ?? error))
}

function noteRefusedWrite(id: string, rev: number | undefined, error: unknown): void {
  if (!isChatGoneForEdit(error) && !/storage_unavailable/.test(String((error as Error)?.message ?? error))) {
    return // offline, a restart, a conflict: the next reconcile sends it again
  }

  const last = refusedWrites.get(id)
  const delay = last?.rev === rev && last ? Math.min(last.delay * 2, REFUSED_RETRY_MAX_MS) : REFUSED_RETRY_MS
  refusedWrites.set(id, { delay, retryAt: Date.now() + delay, rev })
}

function awaitingRefusedRetry(id: string, rev: number | undefined): boolean {
  const last = refusedWrites.get(id)

  return Boolean(last && last.rev === rev && Date.now() < last.retryAt)
}

function needsPinMigration(row: SessionInfo): boolean {
  return !isSidebarSnapshotRow(row) && typeof row.pinned !== 'boolean'
}

/**
 * Journal the user's pin or unpin of `id` (layout's pinSession/unpinSession, the SDK). Only this
 * is intent: a pin read from storage is a cache the server answers for, and a pin the app adopts
 * from a page or drops for a gone chat matches the server. The owner is recorded now, so a replay
 * after a restart writes this chat, not a same-id one in the ambient profile.
 */
function recordPinIntent(id: string, pinned: boolean): void {
  const row = loadedRowFor(id)
  lastRev = Math.max(Date.now(), lastRev + 1, (readPinIntents()[id]?.rev ?? 0) + 1)
  updatePinIntent(id, {
    pinned,
    rev: lastRev,
    profile: row?.profile?.trim() || null,
    connectionId: row?.connection_id?.trim() || null
  })
  countLocalToggle(id)

  if (pinned) {
    unverified.delete(id)
  }
}

/** The acknowledged edit leaves the journal of the gateway it was sent to, unless the user has
 *  edited the pin again since. */
function settleIntent(id: string, rev: number, scope: string, generation: number): void {
  updatePinIntent(id, null, { onlyRev: rev, scope })

  if (generation === scopeGeneration) {
    if (inflight.get(id) === rev) {
      inflight.delete(id)
    }

    // The page may have moved on while the write was out: the write guard decides what it shows.
    reconcile()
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

interface PinOwnerTarget {
  connectionId: null | string
  profile: string
  requestedProfile: string
}

export interface CapturedPinEdits {
  /** The pin-sync generation the request started in; a switch makes it stale. */
  generation: number
  intents: PinIntents
  matches: (edit: PinIntent) => boolean
  /** Whether the edited row belonged to the pin scope the request started in. */
  owned: boolean
  /** The gateway storage scope the journal snapshot was read from. */
  scope: string
  superseded: () => boolean
}

/** The pre-request snapshot a late acknowledgement may drop pin journal entries against. */
export type CapturedPinSync = Pick<CapturedPinEdits, 'generation' | 'intents' | 'matches' | 'owned' | 'scope'>

function effectiveSidebarOwner(row: SessionInfo): PinOwnerTarget {
  const connectionId = trimmed(row.connection_id) || null
  const requestedProfile = normalizeProfileKey(row.profile)
  const ownerPin = connectionId ? {} : sessionMutationOwnerPin(row.id, { profile: requestedProfile })
  const effectiveConnectionId =
    connectionId ||
    trimmed(ownerPin.connectionId) ||
    trimmed(getApiRequestConnection()) ||
    trimmed($connection.get()?.connectionId) ||
    null

  return {
    connectionId: effectiveConnectionId,
    profile: normalizeProfileKey(trimmed(ownerPin.profile) || requestedProfile),
    requestedProfile
  }
}

/**
 * Whether `edit` was the user's pin of the chat `owner` describes. Two routes to one gateway count
 * as one machine when the roster folds their `installId`s: a PATCH sent over `ssh` settles the
 * journal entry journaled for the local route, and a local toggle supersedes that write. Unknown or
 * distinct install ids stay separate machines — only a positive shared identity widens the match.
 */
function matchesPinOwner(
  edit: PinIntent,
  owner: PinOwnerTarget,
  installIdOf?: (connectionId: string) => string | undefined
): boolean {
  if (edit.profile !== null) {
    const editProfile = normalizeProfileKey(edit.profile)

    if (editProfile !== owner.profile && (edit.routeLocked || editProfile !== owner.requestedProfile)) {
      return false
    }
  }

  const editConnection = trimmed(edit.connectionId) || null

  // An edit that names no machine and was not frozen onto the primary route is this window's.
  if (!editConnection && !edit.routeLocked) {
    return true
  }

  // A bare route reaches the primary machine: whatever its socket (or the ambient request) talks to.
  const primaryOwner = primaryConnectionOwner() || ambientOwnerConnectionId() || 'local'
  const editRoute = editConnection || primaryOwner
  const ownerRoute = owner.connectionId || primaryOwner

  if (editRoute === ownerRoute) {
    return true
  }

  if (!installIdOf) {
    return false
  }

  const editInstall = installIdOf(editRoute)?.trim()
  const ownerInstall = installIdOf(ownerRoute)?.trim()

  return Boolean(editInstall && editInstall === ownerInstall)
}

/** Other windows change the journal without moving this window's toggle counts. `installIdOf` folds
 *  two routes to one gateway, so a write sent over a secondary route captures the shared pin scope
 *  (and its journal entries) rather than reading itself as another machine's. */
export function capturePinEdits(
  row: SessionInfo,
  installIdOf?: (connectionId: string) => string | undefined
): CapturedPinEdits {
  const generation = scopeGeneration
  const baseOwned = ownedByPinScope(row)
  const owned = ownedByPinScopeForInstall(row, installIdOf)
  const scope = activeGatewayScopeSuffix()
  const owner = effectiveSidebarOwner(row)
  const matches = (edit: PinIntent) => matchesPinOwner(edit, owner, installIdOf)
  const ids = [sessionPinId(row), row.id, ...(row._lineage_ids ?? [])]
  const toggles = ids.map(localPinToggleCount)
  const intents = readPinIntents(scope)

  function superseded(): boolean {
    if (generation !== scopeGeneration || baseOwned !== ownedByPinScope(row)) {
      return true
    }

    if (!ownedByPinScopeForInstall(row, installIdOf)) {
      return false
    }
    const current = readPinIntents()

    return ids.some((id, i) => {
      if (localPinToggleCount(id) !== toggles[i]) {
        return true
      }

      const edit = current[id]

      return Boolean(edit && edit.rev !== intents[id]?.rev && matches(edit))
    })
  }

  return { generation, intents, matches, owned, scope, superseded }
}

// pin ids awaiting their row so we can resolve the owning profile before PATCH.
const pending = new Set<string>()
// Writes we've issued, id -> the value we wrote and when. A list page already
// in flight when we PATCH still carries the OLD value, and it can land after
// our ack — so the ack is not proof the page we're reading is newer than the
// write. Hold the guard until a page actually CONFIRMS the written value,
// with a cooldown so a row that never comes back can't fence itself forever.
const unconfirmed = new Map<string, { at: number; profile?: string; value: boolean }>()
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

/** Whether an unconfirmed write guard applies to this row: scoped to the ambient pin-scope gateway
 *  (including its same-install aliases) and, when recorded, the edited profile, so unpinning a local
 *  chat never hides a same-ID pinned twin on another machine or profile. */
export function isUnconfirmedPinWriteForRow(
  row: SessionInfo,
  pendingIds: ReadonlySet<string>,
  installIdOf?: (connectionId: string) => string | undefined
): boolean {
  const pinId = sessionPinId(row)

  if (!pendingIds.has(row.id) && !pendingIds.has(pinId)) {
    return false
  }

  if (!ownedByPinScopeForInstall(row, installIdOf)) {
    return false
  }

  const entry = unconfirmed.get(pinId) ?? unconfirmed.get(row.id)

  if (entry?.profile) {
    const listedProfile = normalizeProfileKey(row.profile)
    const targetProfile = normalizeProfileKey(sessionOwnerRouteFromRow(row)?.targetProfile ?? row.profile)

    if (listedProfile !== entry.profile && targetProfile !== entry.profile) {
      return false
    }
  }
  return true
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

/**
 * `ownedByPinScope`, but two routes to one gateway count as one machine. A sidebar write can travel
 * over an `ssh` (or other secondary) connection while the pin set follows the local primary; when
 * the roster folds both to the same `installId`, that write is still this window's pin and must
 * settle `$pinnedSessionIds` (and its guard) or a pre-PATCH list page resurrects the old value.
 * Unknown or distinct install ids stay false: only a positive shared identity widens the scope.
 */
function ownedByPinScopeForInstall(
  row: SessionInfo,
  installIdOf?: (connectionId: string) => string | undefined,
  portalOwner?: string
): boolean {
  if (ownedByPinScope(row, portalOwner)) {
    return true
  }

  if (!installIdOf) {
    return false
  }

  const installId = installIdOf(rowConnectionId(row, portalOwner))?.trim()

  return Boolean(installId && installId === installIdOf(ambientConnectionOwner())?.trim())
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
    if (isSidebarSnapshotRow(row)) {
      continue
    }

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
  connectionId?: null | string,
  installIdOf?: (connectionId: string) => string | undefined
): void {
  // Session ids are only unique per profile; when the write names its owner,
  // leave a same-id twin in another profile carrying its own server flag.
  const owner = profile == null ? null : normalizeProfileKey(profile)
  // A named owner fences the paint to that machine: the same chat can be cached
  // for the local pool and for a remote gateway, and one gateway's write must
  // never flip the other's copy. Two connections that reach ONE gateway (a
  // direct address and an SSH route sharing an install id) are that same
  // machine, so both copies learn the value (#HADESK-1258).
  const connection = connectionId?.trim()
    ? connectionId.trim() === 'local'
      ? 'local'
      : connectionId.trim()
    : undefined
  const install = connection ? installIdOf?.(connection) : undefined
  const matchesPinnedConnection = (row: SessionInfo, portalOwner?: string) => {
    if (!connection) {
      return ownedByPinScope(row, portalOwner)
    }

    const rowConnection = rowConnectionId(row, portalOwner)

    return rowConnection === connection || Boolean(install && installIdOf?.(rowConnection) === install)
  }

  const patchRows = (rows: SessionInfo[], portalOwner?: PortalSessionOwner): SessionInfo[] => {
    let changed = false

    const next = rows.map(row => {
      if (
        typeof row.pinned !== 'boolean' ||
        (row.pinned === pinned && (!markMatching || (row as OptimisticSessionRow)[optimisticPin])) ||
        !sessionMatchesStoredId(row, pinId) ||
        !matchesPinnedConnection(row, portalOwner?.connectionId) ||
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

function trimmed(value?: null | string): string {
  return value?.trim() || ''
}

function resolveLockedPinRoute(intent: PinIntent) {
  const connectionId = trimmed(intent.connectionId) || null
  const profile = normalizeProfileKey(trimmed(intent.profile))
  const scope: ProfileScope = connectionId
    ? { connectionId, profile }
    : { connectionId: null, pinnedRoute: true, profile }

  return {
    connectionId: connectionId ?? undefined,
    effectiveConnectionId: connectionId,
    ownerPin: {} as { connectionId?: string; profile?: string },
    profile,
    resolvedProfile: profile,
    scope
  }
}

function resolvePinWriteRoute(id: string, row: SessionInfo | undefined, intent?: PinIntent) {
  if (intent?.routeLocked) {
    return resolveLockedPinRoute(intent)
  }

  const profile = trimmed(intent?.profile) || trimmed(row?.profile) || undefined
  const connectionId = trimmed(intent?.connectionId) || trimmed(row?.connection_id) || undefined
  const scopeConnectionId = connectionId || trimmed($connection.get()?.connectionId) || null
  const requestProfile = profile || (scopeConnectionId ? $activeGatewayProfile.get() : getApiRequestProfile())
  const ownerPin = scopeConnectionId ? {} : sessionMutationOwnerPin(id, requestProfile || undefined)
  const effectiveConnectionId =
    scopeConnectionId || trimmed(ownerPin.connectionId) || trimmed(getApiRequestConnection()) || null
  const resolvedProfile = normalizeProfileKey(trimmed(ownerPin.profile) || requestProfile)
  const scope: ProfileScope = scopeConnectionId
    ? { connectionId: scopeConnectionId, profile: resolvedProfile }
    : profile

  return { connectionId, effectiveConnectionId, ownerPin, profile, resolvedProfile, scope }
}

/** PATCH the flag, guarding reads against pages that predate the write. */
function writePin(id: string, pinned: boolean, row: SessionInfo | undefined, intent?: PinIntent): Promise<void> {
  const { connectionId, effectiveConnectionId, ownerPin, profile, resolvedProfile, scope } = resolvePinWriteRoute(
    id,
    row,
    intent
  )
  // A pin can predate its row, and bare writes follow sessionMutationOwnerPin. Freeze the effective route at
  // first dispatch so a retry hits the same target after a profile switch or owner-hint change.
  if (
    intent &&
    (!intent.routeLocked || intent.profile !== resolvedProfile || intent.connectionId !== effectiveConnectionId)
  ) {
    updatePinIntent(
      id,
      { ...intent, profile: resolvedProfile, connectionId: effectiveConnectionId, routeLocked: true },
      { onlyRev: intent.rev }
    )
  }

  $sessionPinWriteIntent.set({
    id,
    connectionId: effectiveConnectionId || ambientOwnerConnectionId() || null,
    profile: resolvedProfile,
    value: pinned
  })
  unconfirmed.set(id, { at: Date.now(), profile: normalizeProfileKey(resolvedProfile), value: pinned })
  applyRowPinned(
    id,
    pinned,
    ownerPin.profile ? resolvedProfile : profile,
    false,
    ownerPin.connectionId ? effectiveConnectionId : connectionId
  )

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
 * Move the local set to a settled server row: adopt its pin, or drop the pin `held` (the id the
 * set holds it under; null when not held). An unpin made here and not yet acknowledged (offline, a
 * failed write) is newer than the page: it is sent rather than the pin adopted back.
 */
function followServerPin(pinId: string, row: SessionInfo, held: null | string, intents: PinIntents): void {
  if (row.pinned && !held && intents[pinId]?.pinned !== false && intents[row.id]?.pinned !== false) {
    // Mark mirrored first: the pin listener fires synchronously, and the
    // nested reconcile must not see this as a new pin to PATCH.
    mirrored.add(pinId)
    adoptPinnedSession(pinId)
  } else if (!row.pinned && held && !intents[held]?.pinned) {
    // A pin intent goes only with its own write's acknowledgement (which reconciles again, so the
    // page then takes the pin down); until then no row can. Same discipline on the way down:
    // forget the mirror before the nested reconcile runs, or it re-PATCHes pinned=false the
    // server already has.
    mirrored.delete(pinId)
    mirrored.delete(row.id)
    dropPinnedSession(held)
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
function pullRemotePins(intents: PinIntents): void {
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

    followServerPin(pinId, row, heldLocally ? (local.has(pinId) ? pinId : row.id) : null, intents)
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

/** PATCH pinned=false for an unpin the user made; journaled until the gateway acknowledges it. */
function sendUnpin(id: string, intent: PinIntent): void {
  const scope = activeGatewayScopeSuffix()
  const generation = scopeGeneration
  const row = loadedRowFor(id)
  inflight.set(id, intent.rev)

  void writePin(id, false, row, intent).then(
    () => settleIntent(id, intent.rev, scope, generation),
    (error: unknown) => {
      if (isChatGoneForEdit(error)) {
        // The chat is gone on the profile it was unpinned in: nothing is left to unpin.
        settleIntent(id, intent.rev, scope, generation)
      } else if (generation === scopeGeneration && inflight.get(id) === intent.rev) {
        noteRefusedWrite(id, intent.rev, error)
        inflight.delete(id) // the next reconcile sends it again
      }
    }
  )
}

/** Write the pending pins whose rows have loaded; unresolved ids (row not loaded yet) retry on the
 *  next loaded-session slice change. */
function flushPendingPins(intents: PinIntents): void {
  for (const id of [...pending]) {
    const row = loadedRowFor(id)

    if (!row) {
      continue
    }

    const intent = intents[id]?.pinned ? intents[id] : undefined

    if (awaitingRefusedRetry(id, intent?.rev)) {
      continue
    }

    pending.delete(id)

    // Settled meanwhile (another window's acknowledged write cleared the intent): a cache now.
    if (!intent && !needsPinMigration(row)) {
      unverified.add(id)

      continue
    }

    mirrored.add(id)
    const generation = scopeGeneration
    const scope = activeGatewayScopeSuffix()
    const rev = intent?.rev

    // The owner recorded with the pin, not whichever same-id row resolved first.
    void writePin(id, true, row, intent).then(
      () => {
        if (rev !== undefined) {
          settleIntent(id, rev, scope, generation)
        }
      },
      (error: unknown) => {
        // Let a later reconcile retry the mirror (the journal keeps the intent across a restart).
        if (generation === scopeGeneration) {
          noteRefusedWrite(id, rev, error)
          mirrored.delete(id)
          pending.add(id)
        }
      }
    )
  }
}

/** An edit made before its row loaded: no profile is known to own it, and no write has locked its route. */
function awaitsOwner(intent: PinIntent): boolean {
  return !trimmed(intent.profile) && !intent.routeLocked
}

/** Unpins still waiting for a row to name their owner (`flushUnpinIntents`). Only proof that the chat is
 *  gone on every profile settles one without a write (the dead-session prune). */
export function unpinsAwaitingOwner(): string[] {
  return Object.entries(readPinIntents())
    .filter(([, intent]) => !intent.pinned && awaitsOwner(intent))
    .map(([id]) => id)
}

/** Unpins the user made that no write has carried yet (now, or before a restart). */
function flushUnpinIntents(current: ReadonlySet<string>, intents: PinIntents): void {
  for (const [id, intent] of Object.entries(intents)) {
    if (intent.pinned || inflight.get(id) === intent.rev || awaitingRefusedRetry(id, intent.rev)) {
      continue
    }

    if (current.has(id)) {
      // Back in this window's list without a newer pin (a stale window's write to the shared list):
      // the unpin is still the latest intent.
      dropPinnedSession(id)
    }

    // An unpin made before its row loaded does not know which profile owns the chat. Sent now, it
    // would go to (and lock onto) the ambient profile, whose not_found would settle it while the
    // owner keeps the pin. Like a pending pin, it waits for its row (#155582).
    if (awaitsOwner(intent) && !loadedRowFor(id)) {
      continue
    }

    if (!isSessionRemovalPending(id)) {
      // Removal owns the durable write; a separate unpin would race its
      // revision snapshot. Archive clears the pin in the same PATCH.
      sendUnpin(id, intent)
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
  const intents = readPinIntents()
  // A pin another window of this gateway made is the user's too, though that window's copy of the
  // shared pin list may have been written over since.
  const missing = Object.keys(intents).filter(id => intents[id].pinned && !$pinnedSessionIds.get().includes(id))

  if (missing.length) {
    withoutPinIntent(() => missing.forEach(id => adoptPinnedSession(id)))
  }

  const current = new Set($pinnedSessionIds.get())

  // Gone from the set (the user's unpin, or the app matching the server): stop tracking it. Only
  // a journaled unpin is sent, below.
  for (const id of new Set([...mirrored, ...pending, ...unverified])) {
    if (!current.has(id)) {
      mirrored.delete(id)
      pending.delete(id)
      unverified.delete(id)
    }
  }

  // In the set: the user's journaled pin waits for its row (for its profile), then is written. Any
  // other id is a cache read from storage (at boot, or a switch to this gateway): it waits for a
  // server row to settle it, never replayed over a newer unpin made elsewhere (#152798).
  for (const id of current) {
    if (mirrored.has(id) || pending.has(id)) {
      continue
    }

    if (intents[id]?.pinned) {
      unverified.delete(id)
      pending.add(id)

      continue
    }

    unverified.add(id)
    const row = loadedRowFor(id)

    // A backend predating the flag has no opinion to wait for: migrate the local pin.
    if (row && needsPinMigration(row)) {
      unverified.delete(id)
      pending.add(id)
      countLocalToggle(id)
    }
  }

  flushPendingPins(intents)
  flushUnpinIntents(new Set($pinnedSessionIds.get()), intents)
  pullRemotePins(intents)
}

// Sync once, then re-sync on pin-set and session-list changes. Call once per app.
export function watchSessionPins(): void {
  // A connection rescope repaints $pinnedSessionIds from the new backend's
  // storage scope; the mirrored/pending/unconfirmed bookkeeping describes
  // the PREVIOUS backend and must reset before that reload reconciles.
  onConnectionScopeChange(resetSessionPinMirror)
  // Only where the pins can be written (the Electron bridge): elsewhere there is nothing to send.
  if (window.hermesDesktop) {
    setPinIntentSink(recordPinIntent)
  }
  reconcile()
  // A connection published before the scope repaint (the local connection
  // never rescopes) still has to be reconciled once the publish lands: the
  // reconcile that ran at module init found no connection yet.
  $connection.listen(reconcile)
  $pinnedSessionIds.listen(reconcile)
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
  // Writes still out for the previous gateway are fenced off; the repaint that
  // follows is storage, which the next reconcile reads as a cache.
  scopeGeneration += 1
  refusedWrites.clear()
  inflight.clear()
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
 *
 * `captured` bounds the journal clear to the edit observed before the request:
 * the journal is shared across profiles, so a same-lineage-root edit made for
 * another profile, or a newer revision written while the request was out, is
 * not this deletion's to drop.
 */
export function forgetPinSyncState(id: string, captured?: CapturedPinSync): void {
  if (!captured) {
    mirrored.delete(id)
    pending.delete(id)
    unverified.delete(id)
    inflight.delete(id)
    updatePinIntent(id, null)
    unconfirmed.delete(id)
    // Dropped here, quietly: the prune's own removal that follows is no unpin to send.
    dropPinnedSession(id)

    return
  }

  const edit = readPinIntents(captured.scope)[id]
  const unchanged = Boolean(edit && captured.intents[id]?.rev === edit.rev && captured.matches(edit))

  // The live bookkeeping now describes another gateway, or the deleted row was never the pin
  // scope's. Settle only the captured gateway's own journal; B's pin set and guards stay.
  if (captured.generation !== scopeGeneration || !captured.owned) {
    if (edit && unchanged) {
      updatePinIntent(id, null, { onlyRev: edit.rev, scope: captured.scope })
    }

    return
  }

  // Another profile's edit, or a newer one written while the request was out, owns this id's
  // bookkeeping too: leaving it alone keeps its pending PATCH and pin in place.
  if (edit && !unchanged) {
    return
  }

  mirrored.delete(id)
  pending.delete(id)
  unverified.delete(id)
  inflight.delete(id)
  updatePinIntent(id, null, edit ? { onlyRev: edit.rev, scope: captured.scope } : { scope: captured.scope })
  unconfirmed.delete(id)
  dropPinnedSession(id)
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
export function settleRemotePinWrite(
  row: SessionInfo,
  pinned: boolean,
  captured?: Pick<CapturedPinEdits, 'intents' | 'matches'>,
  installIdOf?: (connectionId: string) => string | undefined
): void {
  const pinId = sessionPinId(row)
  const profile = normalizeProfileKey(row.profile)
  const intents = captured?.intents ?? readPinIntents()
  const matches = (edit: PinIntent) =>
    matchesPinOwner(edit, effectiveSidebarOwner(row), installIdOf) || Boolean(captured?.matches(edit))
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
  if (!ownedByPinScopeForInstall(row, installIdOf) || !ownedHere(pinId)) {
    applyRowPinned(pinId, pinned, row.profile, true, rowConnectionId(row), installIdOf)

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
  batch(() => {
    // The pull looks a guard up by the row's root or current id, so the root
    // is guarded too when only an older tip is held.
    for (const id of new Set([...ids, pinId])) {
      pending.delete(id)
      unverified.delete(id)
      unconfirmed.set(id, { at: Date.now(), profile, value: pinned })

      inflight.delete(id)
      const edit = intents[id]
      if (edit && matches(edit)) {
        updatePinIntent(id, null, { onlyRev: edit.rev })
      }
    }

    // Loaded rows already showing the value are marked too: a row cached
    // before this write is no confirmation of it, so only a later real page
    // releases the guard.
    applyRowPinned(pinId, pinned, row.profile, true, rowConnectionId(row), installIdOf)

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
      adoptPinnedSession(pinId)
    } else if (!pinned) {
      held.forEach(id => dropPinnedSession(id))
    }
  })
  publishUnconfirmed()
}
