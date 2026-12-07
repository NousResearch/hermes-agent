// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'

import { findGroup, group, split } from './model'
import {
  $dismissedPanes,
  $layoutTree,
  activateTreePane,
  adoptContributedPanes,
  dismissTreePane,
  moveTreePane,
  revealTreePane
} from './store'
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

describe('a tab adopted behind the active one and fronted by a later reveal', () => {
  const disposers: (() => void)[] = []

  beforeEach(() => {
    resetTabOpenersForTests()
    $dismissedPanes.set(new Set())
    $layoutTree.set(group(['a', 'b', 'c'], { active: 'a', id: 'g' }))
  })

  afterEach(() => {
    disposers.splice(0).forEach(dispose => dispose())
  })

  it('still returns to the tab it was opened from (session tabs open this way)', () => {
    // The same two commits a session tab goes through: registry adoption appends it, then
    // focusOpenSession -> revealTreePane fronts it.
    disposers.push(
      registry.register({ area: 'panes', data: { dock: { pane: 'a', pos: 'center' } }, id: 'p', render: () => null, title: 'p' })
    )
    adoptContributedPanes()
    expect(strip()).toMatchObject({ active: 'a', panes: ['a', 'b', 'c', 'p'] })

    revealTreePane('p')
    expect(strip()?.active).toBe('p')

    dismissTreePane('p')
    expect(strip()).toMatchObject({ active: 'a', panes: ['a', 'b', 'c'] })
  })
})
