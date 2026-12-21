import { describe, expect, it } from 'vitest'

import { edgeGroupIds, group, split } from './model'

const node = (id: string) => group([id], { active: id, id })
const all = () => true

describe('edgeGroupIds', () => {
  it('takes the first/last child of a row', () => {
    expect(edgeGroupIds(split('row', [node('a'), node('b')]), all)).toEqual({ leadingId: 'a', trailingId: 'b' })
  })

  it('takes the TOP child for BOTH corners of a column', () => {
    // The window's top-right corner is above `b`, not down at its bottom edge.
    expect(edgeGroupIds(split('column', [node('a'), node('b')]), all)).toEqual({ leadingId: 'a', trailingId: 'a' })
  })

  it('resolves a row of columns down the top row', () => {
    const tree = split('row', [split('column', [node('a'), node('b')]), split('column', [node('c'), node('d')])])

    expect(edgeGroupIds(tree, all)).toEqual({ leadingId: 'a', trailingId: 'c' })
  })

  it('keeps a stacked right column on its top zone', () => {
    const tree = split('row', [node('a'), split('column', [node('b'), node('c')])])

    expect(edgeGroupIds(tree, all)).toEqual({ leadingId: 'a', trailingId: 'b' })
  })

  it('walks past children without a match', () => {
    const middle = node('b')
    const tree = split('row', [node('a'), split('column', [node('skip'), middle, node('skip-2')])])

    expect(edgeGroupIds(tree, candidate => candidate === middle)).toEqual({ leadingId: 'b', trailingId: 'b' })
  })

  it('reports null when nothing matches', () => {
    expect(edgeGroupIds(split('row', [node('a'), node('b')]), () => false)).toBeNull()
    expect(edgeGroupIds(null, all)).toBeNull()
  })
})
