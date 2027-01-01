import { atom } from 'nanostores'

import { allPaneIds, findGroupOfPane, type LayoutNode } from '@/components/pane-shell/tree/model'
import { $layoutTree, moveTreePane } from '@/components/pane-shell/tree/store'
import { readWindowJson, writeWindowJson } from '@/lib/window-storage'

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
  const parsed = readWindowJson<unknown>(TILES_KEY)

  return Array.isArray(parsed)
    ? parsed
        .filter((t): t is RouteTile => Boolean(t && typeof (t as RouteTile).path === 'string'))
        .map(t => ({ dir: t.dir, path: t.path }))
    : []
}

export const $routeTiles = atom<RouteTile[]>(loadTiles())

function saveTiles(tiles: RouteTile[]) {
  $routeTiles.set(tiles)
  writeWindowJson(TILES_KEY, tiles.length === 0 ? null : tiles)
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

/** The side of the chat a tile is on in the live tree (a drag moves it without telling
 *  the tile); null when it is not in the tree yet. */
const placedSide = (tree: LayoutNode | null, tile: RouteTile) => (tree ? edgeOfChat(tree, paneOf(tile.path)) : null)

/** The side of the chat a tile is on: the live tree first, else its dock hint. */
const sideOf = (tree: LayoutNode | null, tile: RouteTile) => placedSide(tree, tile) ?? tile.dir ?? 'right'

/** The ONE seam for "each side of the chat holds one page". On a side holding several
 *  pages the winner is a page `wins` names (the one just opened or dragged there), else
 *  the one nearest the chat in the tree; the rest are dropped. A page tabbed into the
 *  chat's own zone (`center`) is on no side. `unplaced` says how a tile not in the tree
 *  yet counts: by its dock hint (an open that has not docked) or not at all (the tree
 *  watcher judges it once adoption lands it). */
function onePagePerSide(
  tiles: RouteTile[],
  tree: LayoutNode | null,
  wins: (path: string) => boolean,
  unplaced: 'hint' | 'skip'
): RouteTile[] {
  const order = tree ? allPaneIds(tree) : []
  const chat = order.indexOf('workspace')

  const distance = (tile: RouteTile) => {
    const at = order.indexOf(paneOf(tile.path))

    return at < 0 || chat < 0 ? Infinity : Math.abs(at - chat)
  }

  const bySide = new Map<string, RouteTile[]>()

  for (const tile of tiles) {
    const side = unplaced === 'hint' ? sideOf(tree, tile) : placedSide(tree, tile)

    if (side && side !== 'center') {
      bySide.set(side, [...(bySide.get(side) ?? []), tile])
    }
  }

  const dropped = new Set<RouteTile>()

  for (const crowd of bySide.values()) {
    const [keep] = [...crowd].sort((a, b) => Number(wins(b.path)) - Number(wins(a.path)) || distance(a) - distance(b))

    crowd.filter(tile => tile !== keep).forEach(tile => dropped.add(tile))
  }

  return dropped.size === 0 ? tiles : tiles.filter(tile => !dropped.has(tile))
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
  const opened = (p: string) => p === path

  if (!open) {
    saveTiles(onePagePerSide([...tiles, { dir, path }], tree, opened, 'hint'))

    return
  }

  const workspace = tree ? findGroupOfPane(tree, 'workspace') : null

  // pane-mirror docks only on first adoption, so the move is the tree pane's own.
  if (workspace && sideOf(tree, open) !== dir) {
    moveTreePane(paneOf(path), { before: null, groupId: workspace.id, pos: dir })
  }

  // Re-read both: the move may already have closed the occupant (watchOnePagePerSide).
  const placed = $routeTiles.get().map(t => (t.path === path ? { ...t, dir } : t))
  const kept = onePagePerSide(placed, $layoutTree.get(), opened, 'hint')

  if ((open.dir ?? 'right') !== dir || kept.length !== $routeTiles.get().length) {
    saveTiles(kept)
  }
}

/** Hold one page per side for every tree change: a page tab dragged onto a side that
 *  holds another page (the generic pane move, not `openRouteTile`) closes the occupant,
 *  and a saved layout restored with two pages on one side keeps the one nearest the
 *  chat. A page whose side changed since the last tree wins its side. Returns the
 *  unsubscribe. */
export function watchOnePagePerSide(): () => void {
  let sides = new Map<string, null | string>()

  return $layoutTree.subscribe(tree => {
    const tiles = $routeTiles.get()
    const previous = sides

    sides = new Map(tiles.map(t => [t.path, placedSide(tree, t)]))

    // Only a page that WAS on a side and changed it; one just adopted is not a move.
    const moved = (path: string) => previous.get(path) != null && previous.get(path) !== sides.get(path)
    const kept = onePagePerSide(tiles, tree, moved, 'skip')

    if (kept !== tiles) {
      saveTiles(kept)
    }
  })
}

export function closeRouteTile(path: string) {
  saveTiles($routeTiles.get().filter(t => t.path !== path))
}
