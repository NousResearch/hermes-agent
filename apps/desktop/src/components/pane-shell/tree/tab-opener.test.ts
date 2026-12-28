// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'

import { findGroup, group, split } from './model'
import {
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  activateTreePane,
  adoptContributedPanes,
  dismissTreePane,
  moveTreePane,
  revealTreePane
} from './store'
import { holdTabOpeners, resetTabOpenersForTests } from './tab-opener'

vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))

const strip = () => findGroup($layoutTree.get()!, 'g')

const registerPanes = (ids: string[]) =>
  ids.map(id => registry.register({ area: 'panes', data: {}, id, render: () => null, title: id }))

describe('closing a just-opened tab returns to its opener', () => {
  const disposers: (() => void)[] = []

  afterEach(() => {
    disposers.splice(0).forEach(dispose => dispose())
    $hiddenTreePanes.set(new Set())
  })

  beforeEach(() => {
    resetTabOpenersForTests()
    disposers.push(...registerPanes(['a', 'b', 'c', 'p', 'q']))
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

  it('never fronts an opener that is still in the zone but hidden from its strip', () => {
    $hiddenTreePanes.set(new Set(['a']))
    dismissTreePane('p')

    expect(strip()).toMatchObject({ active: 'c', panes: ['a', 'b', 'c'] })
  })
})

describe('a tab adopted behind the active one and fronted by a later reveal', () => {
  const disposers: (() => void)[] = []

  beforeEach(() => {
    resetTabOpenersForTests()
    $dismissedPanes.set(new Set())
    disposers.push(...registerPanes(['a', 'b', 'c']))
    $layoutTree.set(group(['a', 'b', 'c'], { active: 'a', id: 'g' }))
  })

  afterEach(() => {
    disposers.splice(0).forEach(dispose => dispose())
  })

  it('still returns to the tab it was opened from (session tabs open this way)', () => {
    // The same two commits a session tab goes through: registry adoption appends it, then
    // focusOpenSession -> revealTreePane fronts it.
    disposers.push(
      registry.register({
        area: 'panes',
        data: { dock: { pane: 'a', pos: 'center' } },
        id: 'p',
        render: () => null,
        title: 'p'
      })
    )
    adoptContributedPanes()
    expect(strip()).toMatchObject({ active: 'a', panes: ['a', 'b', 'c', 'p'] })

    revealTreePane('p')
    expect(strip()?.active).toBe('p')

    dismissTreePane('p')
    expect(strip()).toMatchObject({ active: 'a', panes: ['a', 'b', 'c'] })
  })
})

// The wide portal's preview reveal fronts the Overview on the way to the preview it just opened;
// held as one open, that detour must not become the preview's opener.
it('a reveal that fronts another tab on the way keeps the opener when held as one open', () => {
  resetTabOpenersForTests()
  const disposers = registerPanes(['a', 'b', 'c', 'ov', 'p', 'q'])
  $layoutTree.set(
    split('row', [
      group(['ov', 'a', 'b', 'c'], { active: 'a', id: 'g' }),
      group(['p', 'q'], { active: 'p', id: 'side' })
    ])
  )

  try {
    moveTreePane('p', { groupId: 'g', pos: 'center' })
    holdTabOpeners(
      () => {
        revealTreePane('ov')
        revealTreePane('p')
      },
      () => $layoutTree.get()
    )
    dismissTreePane('p')

    expect(strip()).toMatchObject({ active: 'a' })
  } finally {
    disposers.forEach(dispose => dispose())
  }
})
