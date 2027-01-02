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
import { $sessionStates, $sessionTiles, tileOpenedElsewhere } from './session-states'

export const MAIN_TAB_PANE = 'workspace'

export interface OpenTabChat {
  /** False when two copies of this chat are known and nothing says which one the tab shows. */
  certain: boolean
  /** The exact machine and agent; undefined for a chat of the window's own primary. */
  ownerRoute?: SessionOwnerRoute
  /** The agent, when only its name is known: one of the window's own primary. */
  profile?: string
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

/** The owner a second tab carries itself. Loading the tab uses it too, so its menu and its transcript
 *  are one chat's. */
export function ownTileOwner(storedSessionId: string): SessionOwnerScope {
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

  return tile?.ownerRoute ?? boundOwner(tile?.runtimeId, storedSessionId) ?? tile?.ownerProfile
}

/** The owner remembered from an earlier open. It can be another copy's: with a loaded row of any
 *  other chat it decides nothing. */
function rememberedOwner(storedSessionId: string, copies: SessionInfo[]) {
  const hint = getSessionOwnerHint(storedSessionId)

  const names = (row: SessionInfo) =>
    [hint?.targetProfile, hint?.profile].some(
      profile => profile && !isOtherCopy(row, { connection_id: hint?.connectionId, profile })
    )

  return { conflict: Boolean(hint) && !copies.every(names), owner: hint }
}

/** Whose chat the tab shows. `conflict` when what is known disagrees, as while main is being switched
 *  from one copy to the other. */
function tabOwner(
  storedSessionId: string,
  paneId: string,
  copies: SessionInfo[]
): { conflict: boolean; owner: SessionOwnerScope } {
  if (paneId !== MAIN_TAB_PANE) {
    const own = ownTileOwner(storedSessionId)

    return own ? { conflict: false, owner: own } : rememberedOwner(storedSessionId, copies)
  }

  const opened = $selectedStoredSessionId.get() === storedSessionId ? openedRoute(storedSessionId) : undefined
  const bound = boundOwner($activeSessionId.get(), storedSessionId)
  const openedCopy = copyOf(opened)
  const boundCopy = copyOf(bound)

  if (!opened && !bound) {
    return rememberedOwner(storedSessionId, copies)
  }

  return {
    conflict: Boolean(openedCopy && boundCopy && isOtherCopy(openedCopy, boundCopy)),
    owner: opened ?? bound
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

/** A tab known by its agent's name alone, or not at all: a chat of the window's own primary. It keeps
 *  the ambient path unless that path can reach another machine's copy; then the primary is named. */
function unroutedTabChat(storedSessionId: string, agent: string | undefined, copies: SessionInfo[]): OpenTabChat {
  const primary = copyOf(agent)
  const row = primary ? copies.find(copy => !isOtherCopy(copy, primary)) : copies[0]
  const tagged = sessionOwnerRouteFromRow(row)

  if (tagged) {
    return { certain: true, ownerRoute: tagged, row }
  }

  const connectionId = primaryConnectionId()
  const remembered = copyOf(getSessionOwnerHint(storedSessionId))

  const elsewhere =
    copies.length > (row ? 1 : 0) ||
    (ambientOwnerConnectionId() ?? connectionId) !== connectionId ||
    // An unnamed request for this id follows the remembered owner.
    Boolean(primary && remembered && isOtherCopy(primary, remembered))

  if (!elsewhere) {
    return { certain: true, profile: primary?.profile, row }
  }

  const profile = row?.profile?.trim() || primary?.profile

  if (!connectionId || !profile) {
    return { certain: false }
  }

  const ownerRoute = { connectionId, profile }

  return { certain: true, ownerRoute, row: row && ownedRow(row, ownerRoute) }
}

export function openTabChat(storedSessionId: string, paneId: string): OpenTabChat {
  const copies = distinctCopies(loadedRows(storedSessionId))
  const { conflict, owner } = tabOwner(storedSessionId, paneId, copies)

  if (conflict || (!owner && copies.length > 1)) {
    return { certain: false }
  }

  if (isSessionOwnerRoute(owner) && owner.connectionId) {
    const { connectionId, profile, targetProfile } = owner
    const ownerRoute = { connectionId, profile, ...(targetProfile ? { targetProfile } : {}) }

    return { certain: true, ownerRoute, row: ownTabRow(storedSessionId, ownerRoute) }
  }

  // A restored tab can name only the machine it was opened on: a row listed here is another copy's.
  if (
    paneId !== MAIN_TAB_PANE &&
    $sessionTiles.get().some(tile => tile.storedSessionId === storedSessionId && tileOpenedElsewhere(tile))
  ) {
    return { certain: false }
  }

  return unroutedTabChat(storedSessionId, typeof owner === 'string' ? owner : undefined, copies)
}

/** Whether this chat id is really open in the pane. */
const isOpenIn = (storedSessionId: string, paneId: string) =>
  paneId === MAIN_TAB_PANE
    ? $selectedStoredSessionId.get() === storedSessionId
    : $sessionTiles.get().some(tile => tile.storedSessionId === storedSessionId)

/** The machine and agent of the chat a tab shows; undefined when nothing names them. */
export const shownCopy = (chat: OpenTabChat): SessionCopy | undefined =>
  copyOf(chat.ownerRoute ?? chat.profile) ?? chat.row

/** Whether `owner` may be the shown chat's. A route names its agent as the window or as its backend does. */
export function ownsTabChat(owner: SessionOwnerScope, chat: OpenTabChat): boolean {
  const shown = shownCopy(chat)
  const names = isSessionOwnerRoute(owner) ? [owner, { ...owner, targetProfile: undefined }] : [owner]

  return names.map(copyOf).some(copy => !shown || !copy || !isOtherCopy(shown, copy))
}

/** Whether the pane has this id open and shows a different machine's copy than `row`: acting on `row`
 *  leaves that tab alone. */
export function tabShowsOtherCopy(storedSessionId: string, paneId: string, row: SessionCopy | undefined): boolean {
  if (!isOpenIn(storedSessionId, paneId)) {
    return false
  }

  const chat = openTabChat(storedSessionId, paneId)
  const shown = shownCopy(chat)

  return Boolean(row && shown && isOtherCopy(row, shown))
}

/** Whether some open tab shows, or may show, the chat `row` is. */
export const openTabShows = (row: SessionInfo): boolean =>
  [MAIN_TAB_PANE, `${TILE_PANE_PREFIX}${row.id}`].some(
    pane => isOpenIn(row.id, pane) && !tabShowsOtherCopy(row.id, pane, row)
  )

/** The pane that shows a focused chat. */
export const openTabPane = (storedSessionId: string): string =>
  $selectedStoredSessionId.get() === storedSessionId ? MAIN_TAB_PANE : `${TILE_PANE_PREFIX}${storedSessionId}`
