import { sessionRouteOwner } from '@/lib/route-owner'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayGeneration } from '@/store/gateway-primary-route'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions, idsShareLineage } from '@/store/session'
import { $focusedTreePaneId, TILE_PANE_PREFIX } from '@/store/session-focus'
import { currentUserSessionOpen } from '@/store/session-open-intent'
import { isSessionRemovalPending } from '@/store/session-removal'
import { $sessionTiles, focusOpenSession, type SessionTile, type SessionTileWorkspaceScope } from '@/store/session-states'
import { sameSessionOwner, tileWorkspaceMode } from '@/store/session-tile-identity'

import { chatAddressFor, type ParsedSessionRouteOwner, routeSessionId, sessionRoute } from '../../routes'

/** The identity of a session tab, without the live tile object: a page visit can outlive a
 *  reconnect (runtime rebind) or a compression (stored-id rotation), so the remembered copy must be
 *  re-matched against `$sessionTiles` instead of held by reference. */
export type TileIdentity = Pick<
  SessionTile,
  | 'openedIn'
  | 'ownerProfile'
  | 'ownerRoute'
  | 'runtimeId'
  | 'storedSessionId'
  | 'workspaceMode'
  | 'workspaceOwnerKey'
>

/** What a Chats return needs, captured while a chat is on screen.
 *
 *  A page fronts the workspace, so the chat under it loses focus without changing the route. The
 *  main URL and the focused tab are kept SEPARATELY: routing to the tab's own id would pull it out
 *  of the split (a chat resumed into main closes its tile). */
export interface ChatReturn {
  /** Stored id the main route named; null on a fresh draft. */
  main: string | null
  /** The main route exactly as shown, connection/profile query and hash included. */
  route: string
  owner: ParsedSessionRouteOwner | null
  /** Live runtime of the main chat, the one continuity a stored-id rotation preserves. */
  runtime: string | null
  /** Backend the window's foreground socket served. A different one is a different machine. */
  connectionId: string | null
  profile: string
  /** Primary socket generation: a swap means the route's backend is no longer in front. */
  generation: number
  /** `currentUserSessionOpen()` when the remembered tab was last in front. An explicit chat open
   *  after that supersedes the tab, whether or not the URL moved. */
  userOpen: number
  tile?: TileIdentity
}

export interface ChatReturnTarget {
  /** The chat route to show, or null when the remembered main chat no longer applies. */
  route: string | null
  /** The live tab that was fronted. Its visit rides on the return navigation. */
  tile: SessionTile | null
}

/** The session tab in front, when the focused pane is one. */
export function focusedTile(pane = $focusedTreePaneId.get()): SessionTile | undefined {
  if (!pane?.startsWith(TILE_PANE_PREFIX)) {
    return undefined
  }

  const id = pane.slice(TILE_PANE_PREFIX.length)

  return $sessionTiles.get().find(tile => tile.storedSessionId === id)
}

export function rememberChat(pathname: string, search = '', hash = ''): ChatReturn {
  const tile = focusedTile()

  return {
    main: routeSessionId(pathname),
    route: pathname + search + hash,
    owner: sessionRouteOwner(search),
    runtime: $activeSessionId.get(),
    connectionId: $activeConnectionId.get(),
    profile: $activeGatewayProfile.get(),
    generation: $primaryGatewayGeneration.get(),
    userOpen: currentUserSessionOpen(),
    ...(tile ? { tile: tileIdentity(tile) } : {})
  }
}

/** Follow a tab the user brought to the front after the chat route's own capture. */
export function noteTileFocus(chat: ChatReturn, tile: SessionTile): void {
  chat.tile = tileIdentity(tile)
  chat.userOpen = currentUserSessionOpen()
}

/** Re-record the revision when an explicit open targets the tab already in front.
 *
 *  Selecting that tab changes neither the pane nor the route, so no other capture sees the open:
 *  without this the remembered revision lags, and `restoreTile` reads the still-open tab as one a
 *  later chat choice superseded. Another chat's open leaves the revision test intact. */
export function refreshTileFocus(chat: ChatReturn | null): void {
  if (!chat?.tile) {
    return
  }

  const live = liveTile(chat.tile)

  if (live && focusedTile() === live) {
    chat.userOpen = currentUserSessionOpen()
  }
}

export function restoreChat(chat: ChatReturn | null): ChatReturnTarget {
  if (!chat) {
    return { route: null, tile: null }
  }

  return { route: restoreMainRoute(chat), tile: restoreTile(chat) }
}

/** The rail's remembered chat, for actions that write to the chat Chats will bring back. */
let shared: { current: ChatReturn | null } | null = null

/** Publish the rail's tracker while it is mounted. */
export function shareChatReturn(tracker: { current: ChatReturn | null }): () => void {
  shared = tracker

  return () => {
    if (shared === tracker) {
      shared = null
    }
  }
}

/** The tab Chats would front now, or null when it would show the main chat. Changes no focus. */
export const chatReturnTile = (): SessionTile | null => (shared?.current ? returnTile(shared.current) : null)

/** Where Chats goes, from its rail button or its shortcut: the remembered chat, else the selected one,
 *  else a new chat. Fronts the tab it returns. The classic shell has no rail to remember a chat, so
 *  there it is the selected one as it was addressed. */
export function returnToChats(chat = shared?.current ?? null): { route: string; tile: SessionTile | null } {
  const { route, tile } = restoreChat(chat)
  const selected = $selectedStoredSessionId.get()
  const fallback = chat && selected ? sessionRoute(selected) : chatAddressFor(selected)

  return { route: route ?? fallback, tile }
}

function restoreTile(chat: ChatReturn): SessionTile | null {
  const live = returnTile(chat)

  return live && focusOpenSession(live.storedSessionId, tileScope(live)) === 'tile' ? live : null
}

/** Validate the remembered tab against the live set.
 *
 *  Deliberately independent of the foreground gateway and profile: a tab with its own exact owner
 *  stays restorable when the window's ambient connection changes. Only an explicit user open
 *  (`$userSessionOpenRevision`) or a pending removal supersedes it. */
function returnTile(chat: ChatReturn): SessionTile | null {
  const remembered = chat.tile

  if (!remembered) {
    return null
  }

  const live = liveTile(remembered)

  if (!live || isSessionRemovalPending(live.storedSessionId)) {
    return null
  }

  // A tab that is already in front needs no supersession test: it is the tab the user is looking at.
  if (focusedTile() !== live && chat.userOpen !== currentUserSessionOpen()) {
    return null
  }

  return live
}

/** Find the remembered tab in the live set: exact stored id first, then a runtime that survived a
 *  stored-id rotation. Runtime ids are recycled after a reconnect, so they are never accepted on
 *  their own — the owner must still match exactly. Ambiguous matches are rejected. */
function liveTile(remembered: TileIdentity): SessionTile | null {
  const tiles = $sessionTiles.get()
  const exact = tiles.filter(
    tile => tile.storedSessionId === remembered.storedSessionId && sameTileIdentity(remembered, tile)
  )

  if (exact.length > 1 && remembered.runtimeId) {
    const bound = exact.filter(tile => tile.runtimeId === remembered.runtimeId)

    if (bound.length === 1) {
      return bound[0]
    }
  }

  if (exact.length > 0) {
    return exact.length === 1 ? exact[0] : null
  }

  if (!remembered.runtimeId) {
    return null
  }

  const rotated = tiles.filter(
    tile => tile.runtimeId === remembered.runtimeId && sameTileIdentity(remembered, tile)
  )

  return rotated.length === 1 ? rotated[0] : null
}

function sameTileIdentity(remembered: TileIdentity, live: SessionTile): boolean {
  const mode = tileWorkspaceMode(live)

  if (mode !== (remembered.workspaceMode ?? 'sessions')) {
    return false
  }

  if (mode === 'bots' && (remembered.workspaceOwnerKey || live.workspaceOwnerKey)) {
    return (
      Boolean(remembered.workspaceOwnerKey) && remembered.workspaceOwnerKey === live.workspaceOwnerKey
    )
  }

  // An exact route is the tab's identity. One routed and one unrouted tab are different tabs, not
  // a match with a missing detail.
  if (remembered.ownerRoute || live.ownerRoute) {
    return Boolean(
      remembered.ownerRoute && live.ownerRoute && sameSessionOwner(remembered.ownerRoute, live.ownerRoute)
    )
  }

  // Legacy ownerless tabs: the profile pool and the backend scope the tab was opened in are all the
  // identity there is. `openedIn` is bookkeeping — it never routes a request.
  return (
    normalizeProfileKey(remembered.ownerProfile) === normalizeProfileKey(live.ownerProfile) &&
    remembered.openedIn === live.openedIn
  )
}

function tileIdentity(tile: SessionTile): TileIdentity {
  return {
    ...(tile.openedIn ? { openedIn: tile.openedIn } : {}),
    ...(tile.ownerProfile ? { ownerProfile: tile.ownerProfile } : {}),
    ...(tile.ownerRoute ? { ownerRoute: tile.ownerRoute } : {}),
    ...(tile.runtimeId ? { runtimeId: tile.runtimeId } : {}),
    storedSessionId: tile.storedSessionId,
    ...(tile.workspaceMode ? { workspaceMode: tile.workspaceMode } : {}),
    ...(tile.workspaceOwnerKey ? { workspaceOwnerKey: tile.workspaceOwnerKey } : {})
  }
}

function tileScope(tile: SessionTile): SessionTileWorkspaceScope {
  return {
    ...(tile.openedIn ? { openedIn: tile.openedIn } : {}),
    ...(tile.ownerProfile ? { ownerProfile: tile.ownerProfile } : {}),
    ...(tile.ownerRoute ? { ownerRoute: tile.ownerRoute } : {}),
    workspaceMode: tileWorkspaceMode(tile),
    ...(tile.workspaceOwnerKey ? { workspaceOwnerKey: tile.workspaceOwnerKey } : {}),
    ...(tile.workspaceTabTitle ? { workspaceTabTitle: tile.workspaceTabTitle } : {})
  }
}

/** The route the main pane should show, or null when the page visit invalidated it.
 *
 *  Fenced on the environment the URL was captured in (primary socket, profile, foreground backend):
 *  switching to another machine with the same profile name changes the foreground gateway without
 *  bumping the primary generation. */
function restoreMainRoute(chat: ChatReturn): string | null {
  if (chat.generation !== $primaryGatewayGeneration.get()) {
    return null
  }

  if (normalizeProfileKey(chat.profile) !== normalizeProfileKey($activeGatewayProfile.get())) {
    return null
  }

  if (chat.connectionId && chat.connectionId !== $activeConnectionId.get()) {
    return null
  }

  const selected = $selectedStoredSessionId.get()

  if (selected === chat.main) {
    return chat.route
  }

  // The stored id can rotate through compression with the live runtime unchanged. That automatic
  // rotation is a continuation; a chat the user chose since is not, however it relates by lineage.
  const sameRuntime = Boolean(selected && chat.main && chat.runtime && chat.runtime === $activeSessionId.get())
  const rotated =
    chat.userOpen === currentUserSessionOpen() &&
    Boolean(selected && chat.main) &&
    (sameRuntime || idsShareLineage(chat.main as string, selected as string, $sessions.get()))

  return rotated ? sessionRoute(selected as string, chat.owner) : null
}
