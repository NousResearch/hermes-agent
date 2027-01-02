import { backendScopeKey } from '@hermes/shared'

import { normalizeProfileKey } from './profile'
import { type SessionTile, type StoredTile, toStoredTile } from './session-tile-identity'

export const BOTS_TILE_BUCKET = '__bots_workspace__'
/** The redesign's one tab set. A per-backend bucket's key says where its tabs live; this one
 *  cannot, so a tab with no recorded owner carries that scope as `openedIn`. */
export const WINDOW_TILE_BUCKET = '__window__'

export type TileBuckets = Record<string, StoredTile[]>

/** What storage keeps for a tab set: nothing at all when no tab is open. */
export const savedTiles = (buckets: TileBuckets) => (Object.keys(buckets).length === 0 ? null : buckets)

/** Note where an ownerless tab was opened, before it leaves the bucket whose key said so. */
export const stampOpenedIn = <T extends StoredTile>(tile: T, scope: string): T =>
  tile.ownerRoute || tile.openedIn ? tile : { ...tile, openedIn: scope }

/** The per-backend bucket a tab belongs to: its exact owner's, else the one it was opened in. */
export function tileHome(tile: StoredTile): string | undefined {
  return tile.ownerRoute
    ? backendScopeKey(tile.ownerRoute.connectionId, normalizeProfileKey(tile.ownerRoute.profile))
    : tile.openedIn
}

/** Fold every per-backend bucket (older builds, or classic) into the window's set. One pane per
 *  stored id, so the first copy of an id wins. False when there was nothing to fold. */
export function foldTilesIntoWindow(buckets: TileBuckets): boolean {
  const keys = Object.keys(buckets).filter(key => key !== BOTS_TILE_BUCKET && key !== WINDOW_TILE_BUCKET)
  const tiles = new Map((buckets[WINDOW_TILE_BUCKET] ?? []).map(tile => [tile.storedSessionId, tile]))

  for (const key of keys) {
    for (const tile of buckets[key]) {
      if (!tiles.has(tile.storedSessionId)) {
        tiles.set(tile.storedSessionId, stampOpenedIn(tile, key))
      }
    }

    delete buckets[key]
  }

  if (keys.length > 0) {
    buckets[WINDOW_TILE_BUCKET] = [...tiles.values()]
  }

  return keys.length > 0
}

/** Leaving the redesign: each tab returns to its own backend's bucket. Returns the ones `scope` shows. */
export function returnTilesToBuckets(live: SessionTile[], buckets: TileBuckets, scope: string): SessionTile[] {
  // Kept, this set would resurrect tabs closed in classic.
  delete buckets[WINDOW_TILE_BUCKET]

  return live.filter(tile => {
    const home = tileHome(tile) ?? scope

    if (tile.workspaceMode === 'bots' || home === scope) {
      return true
    }

    buckets[home] = [...(buckets[home] ?? []), toStoredTile(tile)]

    return false
  })
}
