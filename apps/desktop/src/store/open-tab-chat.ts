/**
 * Which chat an open tab shows, for the actions in its menu.
 *
 * A stored id is not enough: a profile copied to a second machine has the same chat ids on both, and
 * a lookup by id then archives, deletes or moves whichever copy the lists hold first. So the tab's
 * own owner is settled first, and only that owner's row is used. When the owner cannot be settled
 * between two copies the tab offers no such action at all.
 */
import { computed } from 'nanostores'

import { ambientOwnerConnectionId } from '@/api/client'
import { routeSessionId, routeSessionOwnerFromHash } from '@/app/routes'
import { stampRowsWithOwningConnection } from '@/lib/session-owner-stamp'
import type { SessionInfo } from '@/types/hermes'

import { $projectTree, getProjectTreeConnectionId } from './projects'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  getSessionOwnerHint,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from './session'
import { isOtherCopy, primaryConnectionId, type SessionCopy } from './session-copy'
import { TILE_PANE_PREFIX } from './session-focus'
import {
  isSessionOwnerRoute,
  type SessionOwnerRoute,
  sessionOwnerRouteFromRow,
  type SessionOwnerScope
} from './session-request-router'
import { $resumeVisit } from './session-resume-visit'
import { $sessionStates, $sessionTiles } from './session-states'

export const MAIN_TAB_PANE = 'workspace'

export interface OpenTabChat {
  /** False when two copies of this chat are known and nothing says which one the tab shows. */
  certain: boolean
  /** The exact machine and agent; undefined for a chat of the window's own primary. */
  ownerRoute?: SessionOwnerRoute
  /** The loaded row of THAT chat, naming its owner. Never another copy's. */
  row?: SessionInfo
}

/** The owner main opened *id* for, as use-route-resume picks it: the request that opened it, else the
 *  address. A request outlives its visit, so after Back it can still name another agent's same-id chat. */
export function openedRoute(id: string) {
  const request = $sessionResumeRequest.get()
  const current = request?.sessionId === id && request.sequence > $resumeVisit.get().expiredSequence
  const routed = routeSessionId(window.location.hash.replace(/^#/, '')) === id

  return (current ? request.ownerRoute : undefined) ?? (routed ? routeSessionOwnerFromHash() : undefined)
}

/** The owner main's running session is bound to. Its own store: the session states change per token. */
export const $mainBoundOwner = computed([$activeSessionId, $sessionStates], (runtimeId, states) =>
  runtimeId ? states[runtimeId]?.owner : undefined
)

function boundOwner(runtimeId: null | string | undefined, storedSessionId: string): SessionOwnerScope {
  const state = runtimeId ? $sessionStates.get()[runtimeId] : undefined

  return state?.storedSessionId === storedSessionId ? state.owner : undefined
}

/** An owner the way list rows name it: the profile its backend serves, on a named machine. */
function copyOf(owner: SessionOwnerScope): SessionCopy | undefined {
  if (!owner) {
    return undefined
  }

  return typeof owner === 'string'
    ? { connection_id: primaryConnectionId(), profile: owner }
    : { connection_id: owner.connectionId, profile: owner.targetProfile || owner.profile || 'default' }
}

/** What the tab itself says about its owner, before any list is read. `conflict` while main is being
 *  switched from one copy to the other. */
function tabOwner(storedSessionId: string, paneId: string): { conflict: boolean; owner: SessionOwnerScope } {
  if (paneId !== MAIN_TAB_PANE) {
    const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

    return {
      conflict: false,
      owner: tile?.ownerRoute ?? boundOwner(tile?.runtimeId, storedSessionId) ?? getSessionOwnerHint(storedSessionId)
    }
  }

  const opened = $selectedStoredSessionId.get() === storedSessionId ? openedRoute(storedSessionId) : undefined
  const bound = boundOwner($activeSessionId.get(), storedSessionId)
  const openedCopy = copyOf(opened)
  const boundCopy = copyOf(bound)

  return {
    conflict: Boolean(openedCopy && boundCopy && isOtherCopy(openedCopy, boundCopy)),
    owner: opened ?? bound ?? getSessionOwnerHint(storedSessionId)
  }
}

function loadedRows(storedSessionId: string): SessionInfo[] {
  const treeRows = $projectTree
    .get()
    .flatMap(p => [
      ...p.repos.flatMap(r => r.groups.flatMap(g => g.sessions)),
      ...(p.previewSessions ?? []),
      ...(p.shelfSessions ?? [])
    ])

  return [
    ...ownerLookupSessionRows(),
    // The tree is read through one machine and does not say which on its rows.
    ...stampRowsWithOwningConnection(treeRows, getProjectTreeConnectionId(), primaryConnectionId() !== 'local')
  ].filter(row => sessionMatchesStoredId(row, storedSessionId))
}

/** One row per different chat among same-id rows. */
const distinctCopies = (rows: SessionInfo[]) =>
  rows.filter((row, index) => rows.findIndex(other => !isOtherCopy(row, other)) === index)

/** The row with its owner written on it, so every later step of an action names the same machine. */
function ownedRow(row: SessionInfo, route: SessionOwnerRoute | undefined): SessionInfo {
  const copy = copyOf(route)

  return !copy || (row.connection_id === copy.connection_id && row.profile === copy.profile) ? row : { ...row, ...copy }
}

/** The loaded row of the chat `route` names; without a route, the only copy known. */
export function ownTabRow(storedSessionId: string, route: SessionOwnerRoute | undefined): SessionInfo | undefined {
  const copies = distinctCopies(loadedRows(storedSessionId))
  const owner = copyOf(route)

  if (!owner) {
    return copies.length === 1 ? copies[0] : undefined
  }

  const row = copies.find(copy => !isOtherCopy({ ...copy, profile: copy.profile?.trim() || 'default' }, owner))

  return row && ownedRow(row, route)
}

export function openTabChat(storedSessionId: string, paneId: string): OpenTabChat {
  const { conflict, owner } = tabOwner(storedSessionId, paneId)
  const copies = distinctCopies(loadedRows(storedSessionId))

  if (conflict || (!owner && copies.length > 1)) {
    return { certain: false }
  }

  if (isSessionOwnerRoute(owner) && owner.connectionId) {
    const { connectionId, profile, targetProfile } = owner
    const ownerRoute = { connectionId, profile, ...(targetProfile ? { targetProfile } : {}) }

    return { certain: true, ownerRoute, row: ownTabRow(storedSessionId, ownerRoute) }
  }

  // Known by profile alone: a chat of the window's own primary. It keeps the ambient path unless that
  // path can reach another machine's copy; then the primary is named.
  const primary = copyOf(typeof owner === 'string' ? owner : undefined)
  const row = primary ? copies.find(copy => !isOtherCopy(copy, primary)) : copies[0]
  const tagged = sessionOwnerRouteFromRow(row)

  if (tagged) {
    return { certain: true, ownerRoute: tagged, row }
  }

  const connectionId = primaryConnectionId()
  const elsewhere = copies.length > (row ? 1 : 0) || (ambientOwnerConnectionId() ?? connectionId) !== connectionId

  if (!elsewhere) {
    return { certain: true, row }
  }

  const profile = row?.profile?.trim() || primary?.profile

  if (!connectionId || !profile) {
    return { certain: false }
  }

  const ownerRoute = { connectionId, profile }

  return { certain: true, ownerRoute, row: row && ownedRow(row, ownerRoute) }
}

/** Whether an open tab with this id shows a different machine's copy than `row`: acting on `row`
 *  leaves that tab alone. */
export function tabShowsOtherCopy(storedSessionId: string, paneId: string, row: SessionCopy | undefined): boolean {
  const shown = copyOf(openTabChat(storedSessionId, paneId).ownerRoute)

  return Boolean(row && shown && isOtherCopy(row, shown))
}

/** The pane that shows a focused chat. */
export const openTabPane = (storedSessionId: string): string =>
  $selectedStoredSessionId.get() === storedSessionId ? MAIN_TAB_PANE : `${TILE_PANE_PREFIX}${storedSessionId}`
