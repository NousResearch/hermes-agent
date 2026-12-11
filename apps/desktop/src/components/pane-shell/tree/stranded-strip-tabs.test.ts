// @vitest-environment jsdom
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { bindLayoutSides } from '@/app/contrib/layout-sides'
import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'

import { group, split } from './model'
import {
  $hiddenStripTabs,
  $hiddenTreePanes,
  $layoutTree,
  activateTreePane,
  isPaneVisible,
  isStripTabHidden,
  removeTreePane,
  setStripTabHidden,
  setTreePaneHidden
} from './store'

vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))

// Pins the classic shell's layout keys, like the other strip-tab contracts.
$shellChoice.set(false)

const PAGE = 'route-tile:/capabilities'

beforeAll(() => {
  for (const [id, data] of [
    ['sessions', { placement: 'left', hideOnly: true }],
    [PAGE, { placement: 'main' }],
    ['workspace', { placement: 'main', uncloseable: true }]
  ] as const) {
    registry.register({ area: 'panes', data, id, render: () => null, title: id })
  }

  // The app's boot binder for the side columns and their toggles.
  bindLayoutSides()
})

beforeEach(() => {
  window.localStorage.clear()
  $hiddenStripTabs.set(new Set())
  $hiddenTreePanes.set(new Set())
})

const tree = (left: string[]) =>
  split('row', [
    group(left, { active: left[0], id: 'g-side' }),
    group(['workspace'], { active: 'workspace', id: 'g-main' })
  ])

describe('a hidden chats tab never strands its zone', () => {
  it('comes back once the tab it was hidden beside leaves the zone, and not before', () => {
    $layoutTree.set(tree(['sessions', PAGE]))
    activateTreePane('g-side', PAGE)
    expect(setStripTabHidden('sessions', true)).toBe(true)

    // The page still shows in the zone: the user's hide stands.
    expect(isStripTabHidden('sessions')).toBe(true)

    removeTreePane(PAGE)

    expect(isStripTabHidden('sessions')).toBe(false)
    expect(isPaneVisible('sessions')).toBe(true)
  })

  it('comes back when the tab beside it is hidden by its binding rather than removed', () => {
    $layoutTree.set(tree(['sessions', PAGE]))
    activateTreePane('g-side', PAGE)
    expect(setStripTabHidden('sessions', true)).toBe(true)

    setTreePaneHidden(PAGE, true)

    expect(isStripTabHidden('sessions')).toBe(false)
    expect(isPaneVisible('sessions')).toBe(true)
  })

  it('heals a saved hide that already left the zone empty when it loads', () => {
    $layoutTree.set(tree(['sessions']))
    // What boot hydration does with a persisted record from an earlier session or build.
    $hiddenStripTabs.set(new Set(['sessions']))

    expect(isStripTabHidden('sessions')).toBe(false)
    expect($hiddenTreePanes.get().has('sessions')).toBe(false)
  })
})
