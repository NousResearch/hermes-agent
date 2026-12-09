import { describe, expect, it } from 'vitest'

import {
  allPaneIds,
  equalizeAllSplits,
  findGroup,
  findGroupOfPane,
  group,
  insertAtRootEdge,
  type LayoutNode,
  split,
  type SplitNode,
  swapPanes
} from './model'

const splitNode = (node: LayoutNode): SplitNode => {
  if (node.type !== 'split') {
    throw new Error('expected a split node')
  }

  return node
}

describe('insertAtRootEdge', () => {
  it('wraps a single group in a full-height column on left/right', () => {
    const left = insertAtRootEdge(group(['a'], { id: 'main' }), 'b', 'left')

    expect(left).toMatchObject({
      type: 'split',
      orientation: 'row',
      weights: [1, 1],
      children: [{ type: 'group', panes: ['b'] }, { type: 'group', panes: ['a'] }]
    })

    const right = insertAtRootEdge(group(['a']), 'b', 'right')

    expect(right).toMatchObject({
      orientation: 'row',
      children: [{ type: 'group', panes: ['a'] }, { type: 'group', panes: ['b'] }]
    })
  })

  it('wraps a nested row (not the edge leaf) on top/bottom', () => {
    const tree = split('row', [group(['a'], { id: 'ga' }), group(['b'], { id: 'gb' })], [1, 1], 'root')
    const next = insertAtRootEdge(tree, 'c', 'bottom')

    expect(next).toMatchObject({
      type: 'split',
      orientation: 'column',
      weights: [1, 1],
      children: [tree, { type: 'group', panes: ['c'] }]
    })
    expect(allPaneIds(next)).toEqual(['a', 'b', 'c'])
  })

  it('moves an existing pane out of a 2×2 grid and prunes its emptied zone', () => {
    const twoByTwo = split(
      'row',
      [
        split('column', [group(['a'], { id: 'tl' }), group(['c'], { id: 'bl' })], [1, 1], 'left'),
        split('column', [group(['b'], { id: 'tr' }), group(['d'], { id: 'br' })], [1, 1], 'right')
      ],
      [1, 1],
      'root'
    )

    const next = insertAtRootEdge(twoByTwo, 'd', 'left')

    expect(next).toMatchObject({ type: 'split', orientation: 'row' })
    expect(splitNode(next).children[0]).toMatchObject({ type: 'group', panes: ['d'] })
    expect(allPaneIds(next)).toEqual(['d', 'a', 'c', 'b'])
    expect(findGroup(next, 'br')).toBeNull()
  })

  it('lands a multi-tab selection as one group in strip order', () => {
    const next = insertAtRootEdge(group(['a']), ['b', 'c'], 'top')

    expect(next).toMatchObject({
      type: 'split',
      orientation: 'column',
      children: [{ type: 'group', panes: ['b', 'c'], active: 'b' }, { type: 'group', panes: ['a'] }]
    })
  })

  it('is a no-op when the pane is the whole tree', () => {
    const tree = group(['a'], { id: 'only' })

    expect(insertAtRootEdge(tree, 'a', 'bottom')).toBe(tree)
  })

  it('is a no-op when an outermost pane lands on its own edge, preserving weights', () => {
    const row = split('row', [group(['a'], { id: 'left' }), group(['b'], { id: 'right' })], [2, 1], 'root')

    expect(insertAtRootEdge(row, 'a', 'left')).toBe(row)
    expect(insertAtRootEdge(row, 'b', 'right')).toBe(row)

    const column = split('column', [group(['x'], { id: 'top' }), group(['y'], { id: 'bottom' })], [3, 1], 'col')

    expect(insertAtRootEdge(column, 'y', 'bottom')).toBe(column)
  })
})

describe('swapPanes', () => {
  const tree = split(
    'row',
    [
      split(
        'column',
        [group(['a', 'b'], { id: 'stack', active: 'b' }), group(['c'], { id: 'corner' })],
        [2, 1],
        'left'
      ),
      group(['d'], { id: 'right', active: 'd' })
    ],
    [3, 1],
    'root'
  )

  it('exchanges tab indexes inside one group, keeping every other slot', () => {
    const next = swapPanes(group(['a', 'b', 'c'], { id: 'g', active: 'b' }), 'a', 'c')

    expect(next).toMatchObject({ type: 'group', panes: ['c', 'b', 'a'], active: 'b' })
  })

  it('moves panes between groups and follows the active tab', () => {
    const next = swapPanes(tree, 'b', 'd')

    expect(findGroup(next, 'stack')).toMatchObject({ panes: ['a', 'd'], active: 'd' })
    expect(findGroup(next, 'right')).toMatchObject({ panes: ['b'], active: 'b' })
  })

  it('leaves every split weight and both strips in place', () => {
    const next = splitNode(swapPanes(tree, 'b', 'd'))

    expect(next.weights).toEqual([3, 1])
    expect(splitNode(next.children[0]!).weights).toEqual([2, 1])
    expect(findGroup(next, 'corner')).toMatchObject({ panes: ['c'] })
  })

  it('returns the same tree when either pane is unknown', () => {
    expect(swapPanes(tree, 'a', 'missing')).toBe(tree)
    expect(swapPanes(tree, 'a', 'a')).toBe(tree)
    expect(findGroupOfPane(tree, 'a')?.id).toBe('stack')
  })
})

describe('equalizeAllSplits', () => {
  it('resets nested split weights to uniform shares and leaves groups alone', () => {
    const tree = split(
      'row',
      [
        group(['a'], { id: 'ga' }),
        split('column', [group(['b'], { id: 'gb' }), group(['c'], { id: 'gc' })], [2, 3], 'inner')
      ],
      [4, 6],
      'root'
    )

    const next = splitNode(equalizeAllSplits(tree))

    expect(next.weights).toEqual([1, 1])
    expect(splitNode(next.children[1]!).weights).toEqual([1, 1])
    expect(findGroup(next, 'gb')).toMatchObject({ panes: ['b'] })
    expect(equalizeAllSplits(next)).toBe(next)
  })
})
