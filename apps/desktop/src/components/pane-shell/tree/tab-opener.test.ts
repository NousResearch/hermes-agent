// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { findGroup, group, split } from './model'
import { $layoutTree, activateTreePane, dismissTreePane, moveTreePane } from './store'
import { resetTabOpenersForTests } from './tab-opener'

vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))

const strip = () => findGroup($layoutTree.get()!, 'g')

describe('closing a just-opened tab returns to its opener', () => {
  beforeEach(() => {
    resetTabOpenersForTests()
    // Zone g = [a, b, c] on `a`; `p` waits in another zone and is opened INTO g (appended, fronted).
    $layoutTree.set(
      split('row', [group(['a', 'b', 'c'], { active: 'a', id: 'g' }), group(['p', 'q'], { active: 'p', id: 'side' })])
    )
    moveTreePane('p', { groupId: 'g', pos: 'center' })
    expect(strip()).toMatchObject({ active: 'p', panes: ['a', 'b', 'c', 'p'] })
  })

  it('fronts the opener, not the neighbour that slides into the slot', () => {
    dismissTreePane('p')

    expect(strip()).toMatchObject({ active: 'a', panes: ['a', 'b', 'c'] })
  })

  it('forgets the opener once another tab was fronted, falling back to the slot rule', () => {
    activateTreePane('g', 'b')
    activateTreePane('g', 'p')
    dismissTreePane('p')

    expect(strip()).toMatchObject({ active: 'c', panes: ['a', 'b', 'c'] })
  })
})
