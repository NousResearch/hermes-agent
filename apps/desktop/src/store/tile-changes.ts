// Tab changes that hold for every window: a chat is gone, its saved id moved, or its agent was
// deleted or renamed. Each window keeps its own copy of its tabs (window-storage.ts), so the window
// that makes such a change tells the others, and each applies it to its own tabs. Closing a tab is
// private to its window and never travels here.
import { backendScopeKey, LOCAL_CONNECTION_ID } from '@hermes/shared'

import { normalizeProfileKey } from './profile'
import { renameLocalOwnerRoute } from './profile-owner-rename'
import type { SessionProfileRoute } from './session-request-router'
import { mergeSessionTile, type StoredTile, tilesShareOwner } from './session-tile-identity'
import { BOTS_TILE_BUCKET, type TileBuckets, tileHome, WINDOW_TILE_BUCKET } from './session-tile-window'

/** `scope` is the chat's exact owner, machine and agent, as a tile bucket key. */
export type TileChange =
  | { connection: string; kind: 'drop'; profile: string; route?: Partial<SessionProfileRoute> }
  | { from: string; kind: 'rename'; to: string }
  | { id: string; kind: 'close'; scope: string }
  | { id: string; kind: 'rekey'; scope: string; to: string }

const channel = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel('hermes:tiles')

/** Never delivered to the window that posts it. */
export const announceTileChange = (change: TileChange): void => channel?.postMessage(change)

export function onTileChange(handler: (change: TileChange) => void): void {
  if (channel) {
    channel.onmessage = (event: MessageEvent<TileChange>) => handler(event.data)
  }
}

/** The machine and agent a saved tab belongs to. */
export function tileScope(tile: StoredTile, bucket: string): string {
  const scope = tileHome(tile) ?? bucket

  return tile.ownerProfile && !tile.ownerRoute
    ? scope.slice(0, scope.startsWith('conn:') ? scope.lastIndexOf('::') + 2 : 0) + tile.ownerProfile
    : scope
}

/** Whether a deleted agent is the one `owner` names. */
export function droppedOwner(
  { connection, profile, route }: Extract<TileChange, { kind: 'drop' }>,
  owner: SessionProfileRoute | undefined
): boolean {
  if (!owner) {
    return false
  }

  const ownerProfile = normalizeProfileKey(owner.profile)
  const ownerTarget = normalizeProfileKey(owner.targetProfile)
  const ownerConnection = String(owner.connectionId ?? '').trim()

  if (route?.profile) {
    // Source-scoped delete: the route's desktop profile name, backend target,
    // and connection must all agree with the tile's owner route.
    return (
      ownerProfile === normalizeProfileKey(route.profile) &&
      (!route.targetProfile || ownerTarget === normalizeProfileKey(route.targetProfile)) &&
      (!connection || ownerConnection === connection)
    )
  }

  // Ambient delete: only the active connection owns this profile. Legacy
  // owner routes without an id can be matched to local, but not guessed onto
  // an id-less remote — that would delete a same-named local Bot tab.
  return (
    (ownerProfile === profile || ownerTarget === profile) && (ownerConnection || LOCAL_CONNECTION_ID) === connection
  )
}

/** The bucket holding only the deleted agent's own chats. */
export const droppedScope = ({ connection, profile, route }: Extract<TileChange, { kind: 'drop' }>): string =>
  backendScopeKey(connection, route?.profile ? normalizeProfileKey(route.profile) : profile)

/** `tile` after `change`, or null when it goes. */
export function changeTile<T extends StoredTile>(change: TileChange, tile: T, bucket: string): null | T {
  const shared = bucket === BOTS_TILE_BUCKET || bucket === WINDOW_TILE_BUCKET

  if (change.kind === 'drop') {
    const scope = droppedScope(change)

    return (
      shared ? droppedOwner(change, tile.ownerRoute) || (!tile.ownerRoute && tile.openedIn === scope) : bucket === scope
    )
      ? null
      : tile
  }

  if (change.kind === 'rename') {
    const ownerRoute = renameLocalOwnerRoute(tile.ownerRoute, change.from, change.to)
    const openedIn = tile.openedIn === change.from ? change.to : tile.openedIn

    return (!shared && bucket !== change.from) || (ownerRoute === tile.ownerRoute && openedIn === tile.openedIn)
      ? tile
      : { ...tile, ...(openedIn ? { openedIn } : {}), ownerRoute }
  }

  if (tile.storedSessionId !== change.id || tileScope(tile, bucket) !== change.scope) {
    return tile
  }

  return change.kind === 'close' ? null : { ...tile, storedSessionId: change.to }
}

/** Move `stale` to its chat's new id, into the tab already open on that id when there is one. */
export function rekeyTile<T extends StoredTile>(tiles: T[], stale: T, id: string): T[] {
  const open = tiles.find(tile => tile.storedSessionId === id && tilesShareOwner(stale, tile))

  return tiles
    .filter(tile => !open || tile !== stale)
    .map(tile =>
      tile === open
        ? (mergeSessionTile(stale, tile, id) as T)
        : tile === stale
          ? { ...tile, storedSessionId: id }
          : tile
    )
}

/** `tiles` itself when the change touches none of them. */
export function changeTiles<T extends StoredTile>(change: TileChange, tiles: T[], bucketOf: (tile: T) => string): T[] {
  const next = tiles.map(tile => changeTile(change, tile, bucketOf(tile)))
  const at = next.findIndex((tile, index) => tile !== tiles[index])

  if (at < 0) {
    return tiles
  }

  return change.kind === 'rekey' ? rekeyTile(tiles, tiles[at], change.to) : next.filter(tile => tile !== null)
}

/** Apply `change` to a saved tab set in place. False when it touches nothing. */
export function changeTileBuckets(change: TileChange, buckets: TileBuckets): boolean {
  let changed = false

  for (const [bucket, tiles] of Object.entries(buckets)) {
    const next = changeTiles(change, tiles, () => bucket)
    const key = change.kind === 'rename' && bucket === change.from ? change.to : bucket

    if (next === tiles && key === bucket) {
      continue
    }

    changed = true
    delete buckets[bucket]

    if (next.length > 0) {
      buckets[key] = [...(buckets[key] ?? []), ...next]
    }
  }

  return changed
}
