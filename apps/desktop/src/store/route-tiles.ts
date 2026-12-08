import { atom } from 'nanostores'

import { allPaneIds, findGroupOfPane, type LayoutNode } from '@/components/pane-shell/tree/model'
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

/** Which side of the chat `paneId` sits on in the live tree, read at the first split that
 *  separates them: `center` when they share a zone, null when either is not in the tree. */
function edgeOfChat(node: LayoutNode, paneId: string): 'center' | null | SplitDir {
  if (node.type === 'group') {
    return node.panes.includes(paneId) && node.panes.includes('workspace') ? 'center' : null
  }

  const holding = (id: string) => node.children.findIndex(child => allPaneIds(child).includes(id))
  const page = holding(paneId)
  const chat = holding('workspace')

  if (page < 0 || chat < 0) {
    return null
  }

  if (page === chat) {
    return edgeOfChat(node.children[page], paneId)
  }

  const row = node.orientation === 'row'

  return page < chat ? (row ? 'left' : 'top') : row ? 'right' : 'bottom'
}

const paneOf = (path: string) => `${ROUTE_TILE_PREFIX}:${path}`

/** The side of the chat a tile is on: the live tree first (a drag moves it without
 *  telling the tile), else its dock hint (not adopted yet). */
function sideOf(tree: LayoutNode | null, tile: RouteTile) {
  return (tree ? edgeOfChat(tree, paneOf(tile.path)) : null) ?? tile.dir ?? 'right'
}

/** Open a page tile for a route, docked on `dir` (default right). Each side of the
 *  chat holds ONE page: any other page already on `dir` closes and this one takes its
 *  place. An already-open tile asked for ANOTHER edge moves there, as an open session
 *  tile does: the rail's "Open in split → Right" on a page docked left used to do
 *  nothing. The chosen edge is saved as the dock hint a layout reset re-docks by. */
export function openRouteTile(path: string, dir: SplitDir = 'right') {
  const tiles = $routeTiles.get()
  const open = tiles.find(t => t.path === path)
  const tree = $layoutTree.get()
  const at = open ? sideOf(tree, open) : null
  // Session tiles are not pages: only route tiles count toward the side's one page.
  const kept = tiles.filter(t => t.path === path || sideOf(tree, t) !== dir)

  if (!open) {
    saveTiles([...kept, { dir, path }])

    return
  }

  if (kept.length !== tiles.length) {
    saveTiles(kept)
  }

  // Re-read: closing the occupant reshapes the tree. pane-mirror docks only on first
  // adoption, so the move is the tree pane's own.
  const live = $layoutTree.get()
  const workspace = live ? findGroupOfPane(live, 'workspace') : null

  if (workspace && at !== dir) {
    moveTreePane(paneOf(path), { before: null, groupId: workspace.id, pos: dir })
  }

  if ((open.dir ?? 'right') !== dir) {
    saveTiles(kept.map(t => (t.path === path ? { ...t, dir } : t)))
  }
}

export function closeRouteTile(path: string) {
  saveTiles($routeTiles.get().filter(t => t.path !== path))
}
