/**
 * Pure geometry for the hover dependency edges: rectangles in, SVG paths out.
 * No DOM, no React. Coordinates are relative to the lane content (scroll origin).
 */
import type { DependencyLinesMode } from './api'
import type { KanbanEdge } from './types'

export const DEPENDENCY_LINES_MODES: readonly DependencyLinesMode[] = ['off', 'hover', 'always']
export const EDGE_SAME_COLUMN_BULGE = 16

/** Which edges of a hovered or pinned group are drawn: its direct links, or the whole group. */
export type EdgeScope = 'direct' | 'cluster'

export interface EdgeRect {
  left: number
  top: number
  right: number
  bottom: number
}

/** A rendered card: its rect, its column index, and the visible band of its column body. */
export interface EdgeCardBox {
  rect: EdgeRect
  column: number
  clip: { top: number; bottom: number }
}

export interface EdgePoint {
  x: number
  y: number
}

export interface EdgePath {
  parent: string
  child: string
  d: string
  from: EdgePoint
  to: EdgePoint
  fromClamped: 'top' | 'bottom' | null
  toClamped: 'top' | 'bottom' | null
}

/** Vertical anchor at the card's middle, pulled to the column's visible band when it lies outside. */
function anchor(box: EdgeCardBox, x: number): { point: EdgePoint; clamped: 'top' | 'bottom' | null } {
  const middle = (box.rect.top + box.rect.bottom) / 2

  if (middle < box.clip.top) {
    return { point: { x, y: box.clip.top }, clamped: 'top' }
  }

  if (middle > box.clip.bottom) {
    return { point: { x, y: box.clip.bottom }, clamped: 'bottom' }
  }

  return { point: { x, y: middle }, clamped: null }
}

function edgePath(parent: string, child: string, p: EdgeCardBox, k: EdgeCardBox): EdgePath {
  // Parent on the left leaves from its right edge; on the right, from its left edge.
  // Same column: both ends on the right edges, and the curve bulges outward.
  const fromX = p.column > k.column ? p.rect.left : p.rect.right
  const toX = p.column < k.column ? k.rect.left : k.rect.right
  const from = anchor(p, fromX)
  const to = anchor(k, toX)

  let d: string

  if (p.column === k.column) {
    const bulgeX = Math.max(p.rect.right, k.rect.right) + EDGE_SAME_COLUMN_BULGE * 2
    d = `M ${from.point.x} ${from.point.y} C ${bulgeX} ${from.point.y} ${bulgeX} ${to.point.y} ${to.point.x} ${to.point.y}`
  } else {
    const half = (to.point.x - from.point.x) / 2
    d = `M ${from.point.x} ${from.point.y} C ${from.point.x + half} ${from.point.y} ${to.point.x - half} ${to.point.y} ${to.point.x} ${to.point.y}`
  }

  return { parent, child, d, from: from.point, to: to.point, fromClamped: from.clamped, toClamped: to.clamped }
}

/** One path per edge whose both ends are in `cards`, in the order of `edges`. */
export function layoutDependencyEdges(
  edges: readonly KanbanEdge[],
  cards: ReadonlyMap<string, EdgeCardBox>
): EdgePath[] {
  const paths: EdgePath[] = []

  for (const { parent, child } of edges) {
    const p = cards.get(parent)
    const k = cards.get(child)

    if (p && k) {
      paths.push(edgePath(parent, child, p, k))
    }
  }

  return paths
}

/** A stored value that is not an admitted mode reads as the default, hover. */
export function parseDependencyLinesMode(value: unknown): DependencyLinesMode {
  return DEPENDENCY_LINES_MODES.find(mode => mode === value) ?? 'hover'
}

/** Adjacency of one version of `edges`: the links both ways, and the parents and children of each card. */
export interface EdgeIndex {
  linkedTo: Map<string, string[]>
  parentsOf: Map<string, string[]>
  childrenOf: Map<string, string[]>
}

const linksOf = (pairs: readonly (readonly [string, string])[]) => {
  const links = new Map<string, string[]>()

  for (const [from, to] of pairs) {
    links.set(from, [...(links.get(from) ?? []), to])
  }

  return links
}

export function buildEdgeIndex(edges: readonly KanbanEdge[]): EdgeIndex {
  return {
    linkedTo: linksOf(edges.flatMap(({ parent, child }) => [[parent, child], [child, parent]])),
    parentsOf: linksOf(edges.map(({ parent, child }) => [child, parent])),
    childrenOf: linksOf(edges.map(({ parent, child }) => [parent, child]))
  }
}

/** Direct parents and children of `id` only: never the transitive lineage. */
export function directRelatives(edges: readonly KanbanEdge[], id: string): { parents: Set<string>; children: Set<string> } {
  const parents = new Set<string>()
  const children = new Set<string>()

  for (const edge of edges) {
    if (edge.child === id) {
      parents.add(edge.parent)
    }

    if (edge.parent === id) {
      children.add(edge.child)
    }
  }

  return { parents, children }
}
