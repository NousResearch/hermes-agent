import type { MutableRefObject } from 'react'

import { getApiRequestProfile } from '@/api/client'
import { clearLatestSessionMessagesPrefetch } from '@/api/sessions'
import type { ClientSessionState } from '@/app/types'
import { purgeInFlightTurnJournals } from '@/lib/inflight-turn-journal'
import { stampRowsWithOwningConnection } from '@/lib/session-owner-stamp'
import { dropClosedChat } from '@/store/closed-tabs'
import { clearQueuedPrompts } from '@/store/composer-queue'
import { resetSessionBackground } from '@/store/composer-status'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { clearSessionGoal } from '@/store/goals'
import { ownerKeyOf } from '@/store/item-index'
import { $pinnedSessionIds } from '@/store/layout'
import { forgetDeletedChat } from '@/store/library-keep'
import { clearNotifications } from '@/store/notifications'
import { dropPendingSubmissions } from '@/store/pending-submissions'
import { withoutPinIntent } from '@/store/pinned-sessions'
import { prunePreviewTabsForSession } from '@/store/preview'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $projectTree, getProjectTreeConnectionId, refreshProjectTree } from '@/store/projects'
import { forgetRemovedChat } from '@/store/removed-chat-copies'
import {
  $connection,
  $cronSessions,
  $freshDraftKey,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHint,
  getSessionOwnerHints,
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  sessionPinId
} from '@/store/session'
import { clearSessionControl } from '@/store/session-control'
import { type CapturedPinSync, capturePinEdits, forgetPinSyncState } from '@/store/session-pin-sync'
import {
  beginSessionMutation,
  type SessionRemovalOwnerSource,
  tombstoneSessions,
  untombstoneSessions
} from '@/store/session-removal'
import {
  isSessionOwnerRoute,
  profileScopeForSessionOwner,
  type SessionOwnerRoute,
  sessionOwnerRouteFromRow,
  type SessionOwnerScope
} from '@/store/session-request-router'
import {
  $sessionStates,
  $sessionTiles,
  closeSessionTile,
  closeTileInOtherWindows,
  dropSessionState,
  runtimeSessionOwner
} from '@/store/session-states'
import { sameSessionOwner } from '@/store/session-tile-identity'
import { forgetSessionUnread } from '@/store/session-unread'
import { $deleteKeepsNotifications, $sessionListSpansProfiles } from '@/store/shell-policy'
import { $archivedSessions } from '@/store/sidebar-archive'
import { clearSessionSubagents } from '@/store/subagents'
import { clearSessionTodos } from '@/store/todos'
import { dropTranscriptTail, dropTranscriptTailEverywhere } from '@/store/transcript-tail-cache'
import type { SessionInfo } from '@/types/hermes'

import { resumeRouteStillCurrent } from '../session-context-drift'

import {
  dropListedSession,
  findListedSession,
  type ListedSessionSlice,
  listedSliceTarget,
  restoreListedSession
} from './listed-rows'

const listedStores = { sessions: $sessions, messaging: $messagingSessions, cron: $cronSessions }

/** Classic (main) dismisses every toast when a delete starts; see `$deleteKeepsNotifications`. */
export function clearNotificationsForDeletion(): void {
  if (!$deleteKeepsNotifications.get()) {
    clearNotifications()
  }
}

type ListedSession = { session: SessionInfo; slice: ListedSessionSlice } | undefined

interface DeletionCleanup {
  storedSessionId: string
  removedIds: Array<string | null | undefined>
  mutationIds: Array<string | null | undefined>
  closingRuntimeId: string | null
  mappedRuntimeId: string | undefined
  runtimeByStoredId: Map<string, string>
  statesByRuntimeId: Map<string, ClientSessionState>
}

interface SessionRemoval {
  removedIds: Array<string | null | undefined>
  mutationIds: Array<string | null | undefined>
  /** Puts the evicted rows back; returns the row whose usage a restored selection re-applies. */
  rollback: () => SessionInfo | undefined
}

export interface SessionDeletion {
  canClearId: (id: string) => boolean
  ownsRuntime: (runtimeId: string | null | undefined, storedId: string) => boolean
  removeRows: (storedSessionId: string, removed: SessionInfo | undefined) => SessionRemoval
  cleanup: (args: DeletionCleanup) => void
}

interface SessionDeletionPolicy {
  row: (storedId: string, explicit: SessionInfo | undefined, listed: SessionInfo | undefined) => SessionInfo | undefined
  route: (removed: SessionInfo | undefined, profile: string | undefined) => SessionOwnerScope
  owner: (
    owner: SessionOwnerScope,
    profile: string | undefined,
    listed: ListedSession,
    runtimeIdsForStoredId: (id: string) => Array<string | null | undefined>
  ) => SessionDeletion
  captureDraft: (
    getRouteToken: () => string,
    selectedId: MutableRefObject<string | null>,
    activeId: MutableRefObject<string | null>
  ) => () => boolean
}

/** A failed deletion may restore only the draft it opened, not newer navigation. */
function captureDeletionDraft(
  getRouteToken: () => string,
  selectedId: MutableRefObject<string | null>,
  activeId: MutableRefObject<string | null>
): () => boolean {
  const draftKey = $freshDraftKey.get()
  const routeToken = getRouteToken()
  const connection = $connection.get()
  const profile = $activeGatewayProfile.get()

  return () =>
    selectedId.current === null &&
    activeId.current === null &&
    $freshDraftKey.get() === draftKey &&
    resumeRouteStillCurrent(routeToken, getRouteToken(), '__new__') &&
    $connection.get() === connection &&
    $activeGatewayProfile.get() === profile
}

function primaryConnectionOwner(): string | undefined {
  const primary = $primaryGatewayRoute.get()

  if (primary.mode === 'local') {
    return 'local'
  }

  const registered = primary.connectionId?.trim() || $fleetRoster.get()?.primaryConnectionId?.trim()

  if (primary.mode === 'remote') {
    // An unregistered remote primary has no connectionId — never default it to 'local',
    // or deleting a local same-ID twin would treat the untagged remote primary row as local.
    return registered || undefined
  }

  return registered || 'local'
}

function rowOwner(row: SessionInfo): SessionOwnerScope {
  const route = sessionOwnerRouteFromRow(row)

  if (route) {
    return route
  }

  // An untagged row belongs to the primary gateway (never whichever remote gateway is currently in
  // front). Without this, deleting a tagged remote twin while that remote is in front would also
  // clear an untagged local primary row, its pin, and its queued prompts.
  const profile = row.profile?.trim()

  if (!profile) {
    return undefined
  }

  const primaryConnection = primaryConnectionOwner()

  return primaryConnection ? { connectionId: primaryConnection, profile } : profile
}

/** The install id a registry connection reaches, when the roster or the registry knows it. */
function installIdForConnection(connectionId: string): string | undefined {
  const id = connectionId.trim()

  if (!id) {
    return undefined
  }

  const live = $fleetRoster
    .get()
    ?.sources.find(source => source.connectionId === id)
    ?.installId?.trim()

  if (live) {
    return live
  }

  return (
    $connectionsRegistry
      .get()
      ?.connections.find(connection => connection.id === id)
      ?.installId?.trim() || undefined
  )
}

/** The route an owner names. A bare profile, or a route with no connection, describes the primary
 *  gateway (an untagged primary row), so it resolves there before any install comparison. */
function ownerRoute(owner: SessionOwnerScope): SessionOwnerRoute | undefined {
  if (isSessionOwnerRoute(owner)) {
    if (owner.connectionId.trim()) {
      return owner
    }

    const primaryConnection = primaryConnectionOwner()

    return primaryConnection ? { ...owner, connectionId: primaryConnection } : undefined
  }

  const profile = typeof owner === 'string' ? owner.trim() : ''
  const primaryConnection = profile ? primaryConnectionOwner() : undefined

  return profile && primaryConnection ? { connectionId: primaryConnection, profile } : undefined
}

/** Owner equality for deletion. Two connections saved for ONE gateway (a direct address and an
 *  SSH route sharing an install id) are the same machine, so deleting through one must also clear
 *  the other's copy. An untagged row and its same-install SSH alias are one machine too. An unknown
 *  install id, or two different ones, stay strictly separate — a genuine same-id twin on another
 *  gateway must survive. */
function sameDeletionOwner(left: SessionOwnerScope, right: SessionOwnerScope): boolean {
  if (sameSessionOwner(left, right)) {
    return true
  }

  const leftRoute = ownerRoute(left)
  const rightRoute = ownerRoute(right)

  if (!leftRoute || !rightRoute) {
    return false
  }

  const sameProfile = (a: SessionOwnerRoute, b: SessionOwnerRoute) =>
    normalizeProfileKey(a.profile) === normalizeProfileKey(b.profile) &&
    normalizeProfileKey(a.targetProfile ?? a.profile) === normalizeProfileKey(b.targetProfile ?? b.profile)

  if (!sameProfile(leftRoute, rightRoute)) {
    return false
  }

  if (leftRoute.connectionId === rightRoute.connectionId) {
    return true
  }

  const install = installIdForConnection(leftRoute.connectionId)

  return Boolean(install && install === installIdForConnection(rightRoute.connectionId))
}

/** Read before the delete request (a switch of machine may follow it): drops, once the delete
 *  succeeded, what the Library's lists kept about the chat under any id it has had. */
export function captureLibraryRecords(
  owner: SessionOwnerScope,
  removed: SessionInfo | undefined
): (ids: Iterable<null | string | undefined>) => void {
  const named = isSessionOwnerRoute(owner) ? owner.profile : owner
  const profile = named?.trim() || removed?.profile?.trim() || getApiRequestProfile() || 'default'

  // A row with no connection of its own deletes through the window's current gateway, so the
  // Library's lists are cleaned there. Resolving it to the primary would clean 'local' for a
  // remote delete, leaving the remote's kept records behind and taking a local twin's with it.
  const target: SessionOwnerRoute =
    isSessionOwnerRoute(owner) && owner.connectionId.trim()
      ? owner
      : {
          connectionId: ownerKeyOf($activeConnectionId.get()),
          profile,
          ...(isSessionOwnerRoute(owner) && owner.targetProfile ? { targetProfile: owner.targetProfile } : {})
        }

  return ids => {
    const deleted = { target, ids: Array.from(ids).filter((id): id is string => !!id) }

    removeLibraryRecords(deleted)
    libraryDeletes?.postMessage(deleted)
  }
}

// A collection's Undo lives in the window that removed it. A confirmed delete
// in a sibling window must invalidate those records there too, even when the
// collection was their only list and the shared storage no longer names them.
interface LibraryDeletion {
  target: SessionOwnerRoute
  ids: string[]
}

function removeLibraryRecords({ target, ids }: LibraryDeletion): void {
  forgetDeletedChat(ids, (connectionId, profile) => sameDeletionOwner(target, { connectionId, profile }))
}

const libraryDeletes = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel('hermes:library-deletes')

libraryDeletes?.addEventListener('message', ({ data }: MessageEvent<LibraryDeletion>) => {
  if (isSessionOwnerRoute(data?.target) && Array.isArray(data.ids)) {
    removeLibraryRecords(data)
  }
})

function projectRows(): SessionInfo[] {
  return $projectTree
    .get()
    .flatMap(project => [
      ...(project.previewSessions ?? []),
      ...(project.shelfSessions ?? []),
      ...project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions))
    ])
}

/** Project rows retain profile-door shape; deletion needs their captured source. */
function ownerScopedDeletionRow(
  storedId: string,
  explicit: SessionInfo | undefined,
  listed: SessionInfo | undefined
): SessionInfo | undefined {
  const match = (row: SessionInfo) => sessionMatchesStoredId(row, storedId)
  const removed = explicit ?? listed ?? $archivedSessions.get().find(match)

  if (removed) {
    return removed
  }

  const project = projectRows().find(match)

  return project ? stampRowsWithOwningConnection([project], getProjectTreeConnectionId(), true)[0] : undefined
}

function ownerRows(): SessionInfo[] {
  return [
    ...ownerLookupSessionRows(),
    // The general lookup intentionally masks same-id stubs with visible rows.
    // Deletion must still see hidden canonical chats behind those rows.
    ...$unlistedSessionOwnerRows.get(),
    ...$archivedSessions.get(),
    ...stampRowsWithOwningConnection(projectRows(), getProjectTreeConnectionId(), true)
  ]
}

/** ID-only caches cannot distinguish twins. Preserve their shared slot whenever
 * another owner claims it; owner-tagged rows and transcript tails can be evicted
 * exactly. Re-read claims after awaits so a newly selected twin survives too. */
function ownerScopedDeletion(
  owner: SessionOwnerScope,
  runtimeIdsForStoredId: (id: string) => Array<string | null | undefined>
): SessionDeletion {
  const rowsAtStart = ownerRows()
  const tilesAtStart = $sessionTiles.get()
  // The pre-request pin journal snapshot, taken by removeRows for cleanup to bound its clear to.
  let pinEdits: CapturedPinSync | undefined
  // Every id a compressed chat has had: a send is journaled under the tip of its time.
  let lineageIds: readonly string[] = []
  let forgetLibraryRecords: ReturnType<typeof captureLibraryRecords> | undefined
  let removedFrom: SessionRemovalOwnerSource
  const conflicts = (candidate: SessionOwnerScope) => Boolean(candidate && !sameDeletionOwner(owner, candidate))

  const canClearId = (id: string): boolean => {
    if (getSessionOwnerHints(id).some(conflicts) || conflicts(runtimeSessionOwner(id))) {
      return false
    }

    if (runtimeIdsForStoredId(id).some(runtimeId => conflicts(runtimeSessionOwner(runtimeId)))) {
      return false
    }

    if ([...rowsAtStart, ...ownerRows()].some(row => sessionMatchesStoredId(row, id) && conflicts(rowOwner(row)))) {
      return false
    }

    if (
      [...tilesAtStart, ...$sessionTiles.get()].some(
        tile =>
          (tile.storedSessionId === id || tile.runtimeId === id) &&
          conflicts(tile.ownerRoute ?? tile.ownerProfile ?? runtimeSessionOwner(tile.runtimeId))
      )
    ) {
      return false
    }

    return !Object.entries($sessionStates.get()).some(
      ([runtimeId, state]) => state?.storedSessionId === id && conflicts(runtimeSessionOwner(runtimeId))
    )
  }

  const ownsRow = (row: SessionInfo): boolean => {
    const candidate = rowOwner(row)

    return candidate ? sameDeletionOwner(owner, candidate) : canClearId(row.id)
  }

  const ownsRuntime = (runtimeId: string | null | undefined, storedId: string): boolean => {
    if (runtimeId && !canClearId(runtimeId)) {
      return false
    }

    const tile = $sessionTiles
      .get()
      .find(item => (runtimeId ? item.runtimeId === runtimeId : item.storedSessionId === storedId))

    const candidate =
      runtimeSessionOwner(runtimeId) ?? tile?.ownerRoute ?? tile?.ownerProfile ?? getSessionOwnerHint(storedId)

    return candidate ? sameDeletionOwner(owner, candidate) : canClearId(storedId)
  }

  const removeRows = (storedSessionId: string, removed: SessionInfo | undefined): SessionRemoval => {
    const matchesRemoved = (row: SessionInfo) => sessionMatchesStoredId(row, storedSessionId) && ownsRow(row)
    const removedIds = [storedSessionId, removed?.id, removed?._lineage_root_id]
    // A search-result row carries no lineage ids; the loaded row does.
    lineageIds = removed?._lineage_ids ?? rowsAtStart.find(matchesRemoved)?._lineage_ids ?? []
    forgetLibraryRecords = captureLibraryRecords(owner, removed)
    removedFrom = removed ?? owner
    // Taken before the request: the journal is shared across profiles and revisions, so only the
    // edit this deletion saw is its own to drop once the RPC lands. The route the DELETE uses names
    // the owner, which a listed/search row can omit.
    const route = typeof owner === 'object' && owner ? owner : undefined
    const ownerProfile = route ? (route.targetProfile ?? route.profile) : typeof owner === 'string' ? owner : undefined
    pinEdits = capturePinEdits(
      {
        ...removed,
        connection_id: route?.connectionId ?? removed?.connection_id,
        id: removed?.id ?? storedSessionId,
        profile: ownerProfile?.trim() || removed?.profile?.trim() || getApiRequestProfile() || undefined
      } as SessionInfo,
      installIdForConnection
    )
    const mutationIds = removedIds.filter((id): id is string => Boolean(id && canClearId(id)))
    const removedPinId = removed ? sessionPinId(removed) : storedSessionId
    const previousPins = $pinnedSessionIds.get()
    const removedPins = previousPins.filter(id => (id === storedSessionId || id === removedPinId) && canClearId(id))
    const stores = [$sessions, $messagingSessions, $cronSessions, $unlistedSessionOwnerRows, $archivedSessions]

    const snapshots = stores.map(store => {
      const rows = store.get()
      const removedRows = rows.filter(matchesRemoved)

      if (removedRows.length) {
        store.set(rows.filter(row => !matchesRemoved(row)))
      }

      return { store, removedRows }
    })

    tombstoneSessions(mutationIds, removed ?? owner)
    beginSessionMutation(mutationIds)
    withoutPinIntent(() => $pinnedSessionIds.set(previousPins.filter(id => !removedPins.includes(id))))

    const rollback = () => {
      for (const { store, removedRows } of snapshots) {
        for (const row of removedRows) {
          const target =
            store === $unlistedSessionOwnerRows || store === $archivedSessions
              ? store
              : listedStores[listedSliceTarget(row)]

          const current = target.get()

          // `ownsRow` folds two routes to one gateway, which is right for removal but wrong here:
          // the `direct` row restored just now would stand in for the `ssh` row's copy, and a
          // failed delete would lose that route's row. Only the exact owner (connection +
          // profile + id) means this particular row is already back.
          const alreadyRestored = current.some(existing => {
            if (!sessionMatchesStoredId(existing, row.id)) {
              return false
            }

            const back = rowOwner(existing)
            const removedOwner = rowOwner(row)

            return back && removedOwner ? sameSessionOwner(back, removedOwner) : back === removedOwner
          })

          if (!alreadyRestored) {
            target.set([row, ...current])
          }
        }
      }

      untombstoneSessions(mutationIds, removed ?? owner)
      withoutPinIntent(() =>
        $pinnedSessionIds.set([...new Set([...$pinnedSessionIds.get(), ...removedPins.filter(canClearId)])])
      )

      // The listed lookup may now resolve a surviving twin; usage belongs to the deleted row.
      return removed
    }

    return { removedIds, mutationIds, rollback }
  }

  const cleanup = ({
    storedSessionId,
    removedIds,
    mutationIds,
    closingRuntimeId,
    mappedRuntimeId,
    runtimeByStoredId,
    statesByRuntimeId
  }: DeletionCleanup): void => {
    // A deleted chat's journaled pin edits have nothing left to write (a twin keeps its own).
    removedIds
      .filter((id): id is string => Boolean(id && canClearId(id)))
      .forEach(id => forgetPinSyncState(id, pinEdits))
    forgetLibraryRecords?.([...removedIds, ...lineageIds])
    forgetRemovedChat(removedFrom, [...removedIds, ...lineageIds])

    // With no twin claiming the id, sweep every scope (#94914: the save-path and delete-path
    // scopes derive from different sources); a twin keeps its own tail.
    if (canClearId(storedSessionId)) {
      dropTranscriptTailEverywhere(storedSessionId)
    } else if (owner) {
      dropTranscriptTail(storedSessionId, profileScopeForSessionOwner(owner))
    }

    const cleanupIds = removedIds.filter((id): id is string => Boolean(id && canClearId(id)))

    const cleanupRuntimeIds = [...new Set([closingRuntimeId, mappedRuntimeId])].filter((id): id is string =>
      Boolean(id && ownsRuntime(id, storedSessionId) && canClearId(id))
    )

    untombstoneSessions(
      mutationIds.filter(id => id && !canClearId(id)),
      owner
    )

    if (cleanupIds.length !== removedIds.filter(Boolean).length) {
      // A global tombstone would hide the surviving twin. Refresh the tree
      // instead; its existing generation fence rejects stale source responses.
      void refreshProjectTree()
    }

    forgetSessionUnread(cleanupIds, typeof owner === 'string' ? owner : (owner?.targetProfile ?? owner?.profile))
    purgeInFlightTurnJournals([...cleanupIds, ...cleanupRuntimeIds])
    dropPendingSubmissions([...cleanupIds, ...cleanupRuntimeIds, ...lineageIds.filter(canClearId)])

    for (const id of cleanupIds) {
      clearQueuedPrompts(id)
      prunePreviewTabsForSession(id)
    }

    for (const id of cleanupRuntimeIds) {
      clearQueuedPrompts(id)
      clearSessionControl(id)
    }

    // Capture eligibility before closing a tile drops its runtime owner ledger.
    const tiledRuntimeId = mappedRuntimeId && cleanupRuntimeIds.includes(mappedRuntimeId) ? mappedRuntimeId : null
    const tiles = $sessionTiles.get().filter(tile => tile.storedSessionId === storedSessionId)

    if (
      tiles.length &&
      tiles.every(tile => {
        const tileOwner = tile.ownerRoute ?? tile.ownerProfile

        return tileOwner ? sameDeletionOwner(owner, tileOwner) : ownsRuntime(tile.runtimeId, storedSessionId)
      })
    ) {
      closeSessionTile(storedSessionId)
    }

    closeTileInOtherWindows(storedSessionId, ownerRoute(owner) ?? owner)
    dropClosedChat([storedSessionId, ...cleanupIds], ownerRoute(owner) ?? owner)

    if (tiledRuntimeId && runtimeByStoredId.get(storedSessionId) === tiledRuntimeId) {
      runtimeByStoredId.delete(storedSessionId)
      statesByRuntimeId.delete(tiledRuntimeId)
      dropSessionState(tiledRuntimeId)
    }

    for (const id of new Set([...cleanupIds, ...cleanupRuntimeIds])) {
      clearSessionSubagents(id)
      clearSessionTodos(id)
      clearSessionGoal(id)
      resetSessionBackground(id)
    }

    clearLatestSessionMessagesPrefetch()
  }

  return { canClearId, cleanup, ownsRuntime, removeRows }
}

/** Main's delete: the list shows one profile, so a stored id names one session and every
 *  id-keyed cache for it goes. */
function idScopedDeletion(profile: string | undefined, listed: ListedSession): SessionDeletion {
  // The pre-request pin journal snapshot, taken by removeRows for cleanup to bound its clear to.
  let pinEdits: CapturedPinSync | undefined
  // Every id a compressed chat has had: a send is journaled under the tip of its time.
  let lineageIds: readonly string[] = []
  let owner: SessionOwnerScope = profile
  let forgetLibraryRecords: ReturnType<typeof captureLibraryRecords> | undefined
  let removedFrom: SessionRemovalOwnerSource

  const removeRows = (storedSessionId: string, removed: SessionInfo | undefined): SessionRemoval => {
    const previousPinned = $pinnedSessionIds.get()
    const previousArchived = $archivedSessions.get()
    // Classic shares the connection-scoped journal across profiles too: only the edit this
    // deletion saw is its own to drop once the RPC lands.
    pinEdits = capturePinEdits({
      ...removed,
      id: removed?.id ?? storedSessionId,
      profile:
        removed?.profile?.trim() ||
        (removed?.connection_id ? 'default' : profile?.trim() || getApiRequestProfile() || undefined)
    } as SessionInfo)
    // Pins are keyed on the durable lineage-root id; the stored id may be the
    // live tip after compression. Drop both so the pin can't linger.
    const removedPinId = removed ? sessionPinId(removed) : storedSessionId
    const removedIds = [storedSessionId, removed?.id, removed?._lineage_root_id]
    // Only the row's own: the listed row may be another profile's chat with this id.
    lineageIds = removed?._lineage_ids ?? []
    owner = sessionOwnerRouteFromRow(removed) ?? profile
    removedFrom = removed ?? profile
    forgetLibraryRecords = captureLibraryRecords(
      removed?.connection_id ? { connectionId: removed.connection_id, profile: removed.profile || 'default' } : profile,
      removed
    )

    dropListedSession(storedSessionId)
    $archivedSessions.set(previousArchived.filter(session => !sessionMatchesStoredId(session, storedSessionId)))
    // Evict from the project tree's optimistic layer too (the backend snapshot
    // still lists it until its next refresh), so grouped + flat views drop the
    // row in lockstep. Pin the tombstone against the projects.tree prune while
    // the delete RPC is in flight, so a racing refresh can't flash it back.
    tombstoneSessions(removedIds, removed ?? profile)
    beginSessionMutation(removedIds)
    withoutPinIntent(() =>
      $pinnedSessionIds.set(previousPinned.filter(id => id !== storedSessionId && id !== removedPinId))
    )

    const rollback = () => {
      if (listed) {
        restoreListedSession(listed.session, listed.slice)
      }

      // Restore the archived-view row too (no-op when it wasn't archived).
      $archivedSessions.set(previousArchived)

      untombstoneSessions(removedIds, removed ?? profile)
      withoutPinIntent(() => $pinnedSessionIds.set(previousPinned))

      return findListedSession(storedSessionId)?.session
    }

    return { removedIds, mutationIds: removedIds, rollback }
  }

  const cleanup = ({
    storedSessionId,
    removedIds,
    closingRuntimeId,
    runtimeByStoredId,
    statesByRuntimeId
  }: DeletionCleanup): void => {
    // A deleted chat's journaled pin edits have nothing left to write (another profile's or a
    // newer one keeps its own).
    removedIds.filter((id): id is string => Boolean(id)).forEach(id => forgetPinSyncState(id, pinEdits))
    forgetLibraryRecords?.([...removedIds, ...lineageIds])
    forgetRemovedChat(removedFrom, [...removedIds, ...lineageIds])
    dropTranscriptTailEverywhere(storedSessionId)
    // Only after the RPC lands — the optimistic eviction above can roll
    // back, and a rolled-back row must keep its watermark/marker.
    forgetSessionUnread(removedIds, profile)
    clearQueuedPrompts(storedSessionId)
    // The journaled in-flight tail holds this session's prompt and tool
    // calls in localStorage; a deleted session must not leave that copy
    // behind to age out on its own. Purge after the RPC lands (same
    // rollback argument as the unread watermark above), passing every id
    // the delete holds: the stored tip, the row id, the lineage root, and
    // the closing runtime id — the journal keys on the stored id.
    purgeInFlightTurnJournals([...removedIds, closingRuntimeId])
    // Its sends' records hold the same prompts under the same ids.
    dropPendingSubmissions([...removedIds, closingRuntimeId, ...lineageIds])

    // Preview tabs are session-owned: drop them with the session (pinned
    // tabs survive — they belong to the workspace, not the session).
    for (const id of removedIds) {
      if (id) {
        prunePreviewTabsForSession(id)
      }
    }

    if (closingRuntimeId) {
      clearQueuedPrompts(closingRuntimeId)
      clearSessionControl(closingRuntimeId)
    }

    // A tiled copy of this session must not outlive it: collapse the pane
    // and evict its mirrored runtime state so nothing submits to (or renders)
    // a deleted session.
    const tiledRuntimeId = runtimeByStoredId.get(storedSessionId)
    closeSessionTile(storedSessionId)
    closeTileInOtherWindows(storedSessionId, owner)
    dropClosedChat([storedSessionId, ...removedIds.filter(id => id != null)], owner)

    if (tiledRuntimeId) {
      runtimeByStoredId.delete(storedSessionId)
      statesByRuntimeId.delete(tiledRuntimeId)
      dropSessionState(tiledRuntimeId)
    }

    // Live per-session stores (the same four the stop paths clear) key on
    // the gateway event's session_id, i.e. the runtime id. When the deleted
    // row is selected, closingRuntimeId is the foreground runtime, which can
    // differ from the stored→runtime mapping (cached/tiled runtime), so
    // clear the stored id and both runtime ids — once per distinct id.
    for (const sid of new Set([storedSessionId, closingRuntimeId, tiledRuntimeId].filter(Boolean) as string[])) {
      clearSessionSubagents(sid)
      clearSessionTodos(sid)
      clearSessionGoal(sid)
      resetSessionBackground(sid)
    }

    clearLatestSessionMessagesPrefetch()
  }

  return { canClearId: () => true, cleanup, ownsRuntime: () => true, removeRows }
}

const idScopedPolicy: SessionDeletionPolicy = {
  // The clicked row (a search-only hit included) is the only copy that names its owner; fall back
  // to the listed/archived row only when the caller has none.
  row: (storedId, explicit, listed) =>
    explicit ?? listed ?? $archivedSessions.get().find(session => sessionMatchesStoredId(session, storedId)),
  route: (removed, profile) =>
    removed?.connection_id ? { connectionId: removed.connection_id, profile: removed.profile || 'default' } : profile,
  owner: (_owner, profile, listed) => idScopedDeletion(profile, listed),
  captureDraft: () => () => true
}

const ownerScopedPolicy: SessionDeletionPolicy = {
  row: ownerScopedDeletionRow,
  route: (removed, profile) => sessionOwnerRouteFromRow(removed) ?? profile,
  owner: (owner, _profile, _listed, runtimeIdsForStoredId) => ownerScopedDeletion(owner, runtimeIdsForStoredId),
  captureDraft: captureDeletionDraft
}

/** Read once per delete so a mid-delete shell flip cannot mix the two strategies. When the list
 *  spans profiles the same stored id can be twins in two owners, so only the deleted owner's
 *  rows and caches go; classic deletes by id exactly as main does. */
export function sessionDeletionPolicy(): SessionDeletionPolicy {
  return $sessionListSpansProfiles.get() ? ownerScopedPolicy : idScopedPolicy
}
