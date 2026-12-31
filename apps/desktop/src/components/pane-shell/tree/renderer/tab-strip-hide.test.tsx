import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'

import { $layoutEditMode } from '../../edit-mode'
import { group, type GroupNode, split } from '../model'
import {
  $hiddenTreePanes,
  $layoutTree,
  markCollapsePane,
  noteActiveTreeGroup,
  registerPaneCloser,
  setTreeGroupTabStrip,
  tabStripVisibleForGroup,
  targetZoneTabStripVisible,
  toggleTargetZoneTabStrip
} from '../store'

// Whatever hides the tab strip leaves a way back that does not depend on the
// chrome it just removed.

const disposers: (() => void)[] = []

beforeEach(async () => {
  window.localStorage.clear()

  const { $dismissedPanes, $hiddenTreePanes } = await import('../store')
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())

  for (const [id, data] of [
    ['workspace', { placement: 'main', uncloseable: true }],
    ['terminal', { placement: 'bottom' }]
  ] as const) {
    disposers.push(registry.register({ area: 'panes', data, id, render: () => null, title: id }))
  }

  markCollapsePane('terminal')
  registerPaneCloser('terminal', () => undefined)

  $layoutTree.set(split('column', [group(['workspace', 'terminal'], { active: 'terminal', id: 'grp-main' })]))
})

afterEach(() => {
  disposers.splice(0).forEach(dispose => dispose())
})

const groupNode = () => {
  const node = $layoutTree.get()!

  return (node.type === 'split' ? node.children[0] : node) as GroupNode
}

describe('tab strip hide grammar', () => {
  // The state that had no way out. The command targets the zone by
  // hover/focus/workspace fallback, so restoring the strip never depends on
  // the strip — or on any other chrome the hide took away.
  it('the toggle command reaches a zone that has no chrome left to click', () => {
    setTreeGroupTabStrip('grp-main', 'never')
    expect(tabStripVisibleForGroup(groupNode())).toBe(false)

    expect(toggleTargetZoneTabStrip()).toBe('always')
    expect(tabStripVisibleForGroup(groupNode())).toBe(true)
  })

  // #171479: the last pane's strip never hides, so a stored choice would only take effect later,
  // when a second tab arrives.
  it('stores nothing for a zone whose strip has to stay', () => {
    $layoutTree.set(split('column', [group(['terminal'], { id: 'grp-main' })]))
    noteActiveTreeGroup('grp-main')

    expect(toggleTargetZoneTabStrip()).toBeNull()
    expect(groupNode().tabStrip).toBeUndefined()
    expect(tabStripVisibleForGroup(groupNode())).toBe(true)
  })
  // Layout editing shows closed tools as tabs too, so the zone has two and the first press hides them.
  it('counts the closed tools layout editing reveals', () => {
    setInterfaceMode('advanced')
    $hiddenTreePanes.set(new Set(['terminal']))
    expect(toggleTargetZoneTabStrip()).toBeNull()

    $layoutEditMode.set(true)

    try {
      expect(targetZoneTabStripVisible()).toBe(true)
      expect(toggleTargetZoneTabStrip()).toBe('never')
      expect(targetZoneTabStripVisible()).toBe(false)
      expect(toggleTargetZoneTabStrip()).toBe('always')
    } finally {
      $layoutEditMode.set(false)
      $hiddenTreePanes.set(new Set())
    }
  })
})
