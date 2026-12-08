import { atom } from 'nanostores'

import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree, moveTreePane } from '@/components/pane-shell/tree/store'
import { readJson, writeJson } from '@/lib/storage'

import type { SplitDir } from './session-states'

/**
 * Route (page) tiles — a full-page view (Capabilities / Messaging / Artifacts,
 * or any plugin route) rendered as a layout-tree pane BESIDE the main thread,
 * the page analog of session tiles. Persisted by path so they re-open on boot.
 */
export interface RouteTile {
  /** The route path this tile renders, e.g. `/capabilities`. */
  path: string
  /** Edge to dock against main on adoption (default right). */
  dir?: SplitDir
}

const TILES_KEY = 'hermes.desktop.routeTiles.v1'

/** A page tile's layout-tree pane id is `${ROUTE_TILE_PREFIX}:${path}`. */
export const ROUTE_TILE_PREFIX = 'route-tile'

function loadTiles(): RouteTile[] {
  const parsed = readJson<unknown>(TILES_KEY)

  return Array.isArray(parsed)
    ? parsed
        .filter((t): t is RouteTile => Boolean(t && typeof (t as RouteTile).path === 'string'))
        .map(t => ({ dir: t.dir, path: t.path }))
    : []
}

export const $routeTiles = atom<RouteTile[]>(loadTiles())

function saveTiles(tiles: RouteTile[]) {
  $routeTiles.set(tiles)
  writeJson(TILES_KEY, tiles.length === 0 ? null : tiles)
}

/** Open a page tile for a route, docked on `dir` (default right). An already-open
 *  tile asked for ANOTHER edge moves there, as an open session tile does: the
 *  rail's "Open in split → Right" on a page docked left used to do nothing. */
export function openRouteTile(path: string, dir: SplitDir = 'right') {
  const tiles = $routeTiles.get()
  const open = tiles.find(t => t.path === path)

  if (!open) {
    saveTiles([...tiles, { dir, path }])

    return
  }

  if ((open.dir ?? 'right') === dir) {
    return
  }

  const tree = $layoutTree.get()
  const workspace = tree ? findGroupOfPane(tree, 'workspace') : null

  if (!workspace) {
    return
  }

  // pane-mirror docks only on first adoption, so the move is the tree pane's own.
  moveTreePane(`${ROUTE_TILE_PREFIX}:${path}`, { before: null, groupId: workspace.id, pos: dir })
  saveTiles(tiles.map(t => (t.path === path ? { ...t, dir } : t)))
}

export function closeRouteTile(path: string) {
  saveTiles($routeTiles.get().filter(t => t.path !== path))
}
