import { describe, expect, it } from 'vitest'

import { directRelatives, type EdgeCardBox, type EdgePath, layoutDependencyEdges } from './dependency-edges'
import type { KanbanEdge } from './types'

// Pure geometry contract (G1–G7). Coordinates are relative to the lane content.
// Assertions read the endpoints of `d` as numbers, so the path's shape can change
// (cubic, quadratic, ...) without breaking the contract.

const FREE_CLIP = { top: -10_000, bottom: 10_000 }

const box = (
  left: number,
  top: number,
  right: number,
  bottom: number,
  column: number,
  clip: { top: number; bottom: number } = FREE_CLIP
): EdgeCardBox => ({ rect: { left, top, right, bottom }, column, clip })

const cards = (entries: Record<string, EdgeCardBox>) => new Map(Object.entries(entries))

const edge = (parent: string, child: string): KanbanEdge => ({ parent, child })

const pairsOf = (d: string): Array<{ x: number; y: number }> => {
  const nums = (d.match(/-?\d+(?:\.\d+)?/g) ?? []).map(Number)
  const out: Array<{ x: number; y: number }> = []

  for (let i = 0; i + 1 < nums.length; i += 2) {
    out.push({ x: nums[i], y: nums[i + 1] })
  }

  return out
}

const expectEndpointsInD = (path: EdgePath, from: { x: number; y: number }, to: { x: number; y: number }) => {
  const points = pairsOf(path.d)

  expect(points.length, `d="${path.d}" must hold at least a start and an end point`).toBeGreaterThanOrEqual(2)
  expect(points[0], `d must start at the from point (${path.parent}>${path.child})`).toEqual(from)
  expect(points[points.length - 1], `d must end at the to point (${path.parent}>${path.child})`).toEqual(to)
}

describe('layoutDependencyEdges: G1 parent left of child', () => {
  it('leaves the parent from its right edge and enters the child at its left edge', () => {
    const paths = layoutDependencyEdges(
      [edge('P', 'K')],
      cards({ P: box(0, 0, 100, 50, 0), K: box(200, 0, 300, 50, 1) })
    )

    expect(paths.length, 'one edge with both ends known must yield one path').toBe(1)
    const [path] = paths

    expect(path.from, 'from must be the parent right edge at its vertical middle').toEqual({ x: 100, y: 25 })
    expect(path.to, 'to must be the child left edge at its vertical middle').toEqual({ x: 200, y: 25 })
    expect(path.fromClamped, 'a fully visible parent must not be clamped').toBeNull()
    expect(path.toClamped, 'a fully visible child must not be clamped').toBeNull()
    expectEndpointsInD(path, { x: 100, y: 25 }, { x: 200, y: 25 })
  })
})

describe('layoutDependencyEdges: G2 parent right of child', () => {
  it('leaves the parent from its left edge and enters the child at its right edge', () => {
    const paths = layoutDependencyEdges(
      [edge('P', 'K')],
      cards({ P: box(400, 0, 500, 50, 2), K: box(0, 100, 100, 150, 0) })
    )

    expect(paths.length, 'one edge with both ends known must yield one path').toBe(1)
    const [path] = paths

    expect(path.from, 'from must be the parent left edge at its vertical middle').toEqual({ x: 400, y: 25 })
    expect(path.to, 'to must be the child right edge at its vertical middle').toEqual({ x: 100, y: 125 })
    expectEndpointsInD(path, { x: 400, y: 25 }, { x: 100, y: 125 })
  })
})

describe('layoutDependencyEdges: G3 same column', () => {
  it('leaves and enters on the right edges, and bulges right of both by at least 16', () => {
    const paths = layoutDependencyEdges(
      [edge('P', 'K')],
      cards({ P: box(200, 0, 300, 50, 1), K: box(200, 100, 300, 150, 1) })
    )

    expect(paths.length, 'same-column edge with both ends known must yield one path').toBe(1)
    const [path] = paths

    expect(path.from, 'from must be the parent right edge at its vertical middle').toEqual({ x: 300, y: 25 })
    expect(path.to, 'to must be the child right edge at its vertical middle').toEqual({ x: 300, y: 125 })
    expectEndpointsInD(path, { x: 300, y: 25 }, { x: 300, y: 125 })

    const points = pairsOf(path.d)
    const controls = points.slice(1, -1)

    expect(controls.length, 'a same-column edge must bulge through at least one control point').toBeGreaterThanOrEqual(1)
    for (const point of controls) {
      expect(point.x, `control point ${JSON.stringify(point)} must sit at least 16 right of max(right edges) = 300`).toBeGreaterThanOrEqual(316)
    }
  })
})

describe('layoutDependencyEdges: G4 missing endpoint', () => {
  it('produces no path for an edge whose parent or child is not in the cards map, and keeps the others', () => {
    const paths = layoutDependencyEdges(
      [edge('P', 'K'), edge('P', 'GONE'), edge('GONE', 'K')],
      cards({ P: box(0, 0, 100, 50, 0), K: box(200, 0, 300, 50, 1) })
    )

    expect(
      paths.map(path => `${path.parent}>${path.child}`),
      'only the edge whose two ends are both known may produce a path'
    ).toEqual(['P>K'])
  })
})

describe('layoutDependencyEdges: G5 clamping to the column clip, per endpoint', () => {
  it('clamps a parent whose middle is below the clip bottom, and leaves a visible child unclamped', () => {
    const clip = { top: 10, bottom: 200 }
    const paths = layoutDependencyEdges(
      [edge('P', 'K')],
      cards({ P: box(0, 400, 100, 460, 0, clip), K: box(200, 100, 300, 140, 1, clip) })
    )

    expect(paths.length, 'a clamped endpoint still yields the path').toBe(1)
    const [path] = paths

    expect(path.from, 'parent middle (430) is below clip.bottom (200): y must be clip.bottom').toEqual({ x: 100, y: 200 })
    expect(path.fromClamped, 'the parent endpoint must be marked bottom-clamped').toBe('bottom')
    expect(path.to, 'child middle (120) is inside the clip: y must stay 120').toEqual({ x: 200, y: 120 })
    expect(path.toClamped, 'the child endpoint must not be marked clamped').toBeNull()
  })

  it('clamps a child whose middle is above the clip top, and leaves a visible parent unclamped', () => {
    const clip = { top: 10, bottom: 200 }
    const paths = layoutDependencyEdges(
      [edge('P', 'K')],
      cards({ P: box(0, 0, 100, 50, 0, clip), K: box(200, -100, 300, -60, 1, clip) })
    )

    expect(paths.length, 'a clamped endpoint still yields the path').toBe(1)
    const [path] = paths

    expect(path.from, 'parent middle (25) is inside the clip: y must stay 25').toEqual({ x: 100, y: 25 })
    expect(path.fromClamped, 'the parent endpoint must not be marked clamped').toBeNull()
    expect(path.to, 'child middle (-80) is above clip.top (10): y must be clip.top').toEqual({ x: 200, y: 10 })
    expect(path.toClamped, 'the child endpoint must be marked top-clamped').toBe('top')
  })
})

describe('layoutDependencyEdges: G6 output order', () => {
  it('returns the paths in the order of the input edges', () => {
    const paths = layoutDependencyEdges(
      [edge('Q', 'K'), edge('P', 'K')],
      cards({ P: box(0, 0, 100, 50, 0), Q: box(0, 100, 100, 150, 0), K: box(200, 0, 300, 50, 1) })
    )

    expect(
      paths.map(path => `${path.parent}>${path.child}`),
      'paths must follow the order of `edges`, not the order of `cards`'
    ).toEqual(['Q>K', 'P>K'])
  })
})

describe('directRelatives: G7 direct relatives only', () => {
  const chain = [edge('A', 'B'), edge('B', 'C'), edge('C', 'D')]

  it('returns the direct parents and children of a node, never its transitive lineage', () => {
    const { parents, children } = directRelatives(chain, 'C')

    expect(parents, 'parents of C must be only B (A is a grandparent)').toEqual(new Set(['B']))
    expect(children, 'children of C must be only D').toEqual(new Set(['D']))
  })

  it('returns empty sets for a node that has no links', () => {
    const { parents, children } = directRelatives(chain, 'Z')

    expect(parents.size, 'an unknown node has no parents').toBe(0)
    expect(children.size, 'an unknown node has no children').toBe(0)
  })
})
