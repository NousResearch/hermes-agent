// @vitest-environment jsdom
import { afterEach, beforeAll, describe, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'

import { swapTreePaneWithNext } from './layout-commands'
import { findGroupOfPane, group, split } from './model'
import { $activeTreeGroup, $collapsedTreeSides, $hiddenTreePanes, $hoveredTreeGroup, $layoutTree } from './store'

beforeAll(() => {
  for (const [id, placement] of [
    ['workspace', 'main'],
    ['review', 'main'],
    ['files', 'right'],
    ['terminal', 'bottom']
  ]) {
    registry.register({ area: 'panes', data: { placement }, id, render: () => null, title: id })
  }
})

afterEach(() => {
  $layoutTree.set(null)
  $hiddenTreePanes.set(new Set())
  $collapsedTreeSides.set(new Set())
  $activeTreeGroup.set(null)
  $hoveredTreeGroup.set(null)
})

describe('swapTreePaneWithNext', () => {
  it('skips a hidden zone such as the default review rail', () => {
    $hiddenTreePanes.set(new Set(['review']))
    $layoutTree.set(
      split(
        'row',
        [
          group(['workspace'], { active: 'workspace', id: 'main' }),
          group(['review'], { active: 'review', id: 'review' }),
          group(['files'], { active: 'files', id: 'files' })
        ],
        [1, 1, 1],
        'root'
      )
    )

    swapTreePaneWithNext()

    const tree = $layoutTree.get()!

    expect(findGroupOfPane(tree, 'workspace')?.id).toBe('files')
    expect(findGroupOfPane(tree, 'files')?.id).toBe('main')
    // The hidden review rail is never a swap target.
    expect(findGroupOfPane(tree, 'review')?.id).toBe('review')
  })

  it('skips minimized zones and swaps with the next on-screen zone', () => {
    $layoutTree.set(
      split(
        'row',
        [
          group(['workspace'], { active: 'workspace', id: 'main' }),
          group(['files'], { active: 'files', id: 'files', minimized: true }),
          group(['terminal'], { active: 'terminal', id: 'terminal' })
        ],
        [1, 1, 1],
        'root'
      )
    )

    swapTreePaneWithNext()

    const tree = $layoutTree.get()!

    expect(findGroupOfPane(tree, 'workspace')?.id).toBe('terminal')
    expect(findGroupOfPane(tree, 'terminal')?.id).toBe('main')
    expect(findGroupOfPane(tree, 'files')?.id).toBe('files')
  })

  it('is a no-op on the last on-screen zone', () => {
    const tree = split(
      'row',
      [group(['workspace'], { active: 'workspace', id: 'main' }), group(['terminal'], { active: 'terminal', id: 'terminal' })],
      [1, 1],
      'root'
    )

    $layoutTree.set(tree)
    $activeTreeGroup.set('terminal')
    $hoveredTreeGroup.set('terminal')
    swapTreePaneWithNext()

    expect($layoutTree.get()).toBe(tree)
  })
})
