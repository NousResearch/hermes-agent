// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  $userPlacedPanes,
  closeTabPane,
  isPaneVisible,
  registerPaneCloser,
  shownPanesInGroup
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'
import { closeOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { closeRightRail } from '@/store/preview'
import { $shellChoice } from '@/store/shell-variant'
import { CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY, setCloseSidePanelWithLastTab } from '@/store/side-panel-last-tab'

import { toggleDeveloperToolPanel } from './developer-tool-panel'

// «Close the side panel with its last tab»: closing the side panel's last tab hides the panel
// instead of leaving it open on Overview, as the panel toggle does. Off by default.

const A = 'preview-tile:a'
const B = 'preview-tile:b'
const SCREEN = 'plugin-workspace:hermes-bots:screen:a'

let unregister: (() => void)[] = []
const tabContribution = new Map<string, () => void>()

/** A tab's contribution leaves the registry when its owner closes it (a Browser tab's tile
 *  unregisters with its preview), so the strip stops painting it. */
function dropTab(id: string) {
  tabContribution.get(id)?.()
  tabContribution.delete(id)
}

/** The tabs the side panel paints right now ([] once it is hidden). */
function panelTabs(): string[] {
  const zone = $layoutTree.get() && findGroupOfPane($layoutTree.get()!, OVERVIEW_PANE_ID)

  return zone && !$collapsedTreeSides.get().has('right') ? shownPanesInGroup(zone) : []
}

function registerPanes(...ids: string[]) {
  unregister.push(
    registry.register({
      id: OVERVIEW_PANE_ID,
      area: 'panes',
      data: { placement: 'right', uncloseable: true },
      render: () => null
    }),
    registry.register({
      id: 'workspace',
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      render: () => null
    })
  )

  for (const id of ids) {
    tabContribution.set(id, registry.register({ id, area: 'panes', data: { placement: 'right' }, render: () => null }))
  }
}

/** The side panel on screen with `tabs` beside Overview, `active` in front. */
function sidePanel(tabs: string[], active = tabs[0]) {
  registerPanes(...tabs)
  $layoutTree.set(
    split('row', [
      group(['sessions'], { id: 'grp-sessions' }),
      group(['workspace'], { id: 'grp-main' }),
      group([OVERVIEW_PANE_ID, 'files', ...tabs], { active, id: 'grp-side' })
    ])
  )
  // Files rests closed, as it does for most users: only Overview and the tabs are painted.
  $hiddenTreePanes.set(new Set(['files']))

  // A tab's owning Close takes it away (a Browser tab's closes its preview).
  for (const id of tabs) {
    registerPaneCloser(id, () => dropTab(id))
  }
}

beforeEach(() => {
  window.localStorage.clear()
  $shellChoice.set(true)
})

afterEach(() => {
  vi.useRealTimers()
  unregister.forEach(stop => stop())
  unregister = []
  ;[...tabContribution.keys()].forEach(dropTab)

  for (const id of [A, B, SCREEN]) {
    registerPaneCloser(id)
  }

  $layoutTree.set(null)
  $collapsedTreeSides.set(new Set())
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())
  $userPlacedPanes.set(new Set())
  $narrowViewport.set(false)
  $shellChoice.set(null)
  closeOverviewPane()
  closeRightRail()
  setInterfaceMode('advanced')
  window.localStorage.clear()
})

it('is off by default: closing the last tab leaves the panel open on Overview', () => {
  sidePanel([A])

  closeTabPane(A)

  expect(window.localStorage.getItem(CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY)).toBeNull()
  expect(panelTabs()).toEqual([OVERVIEW_PANE_ID])
})

it('ON: closing the last tab hides the panel, and the panel toggle brings Overview back', () => {
  setCloseSidePanelWithLastTab(true)
  sidePanel([A])

  closeTabPane(A)

  expect(panelTabs()).toEqual([])
  // The panel is hidden, not torn down: Overview still stands in its zone.
  expect(findGroupOfPane($layoutTree.get()!, OVERVIEW_PANE_ID)?.id).toBe('grp-side')

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(panelTabs()).toEqual([OVERVIEW_PANE_ID])
})

it('ON: a tab still open keeps the panel, even when the close fronted Overview', () => {
  setCloseSidePanelWithLastTab(true)
  sidePanel([A, B])

  closeTabPane(A)

  expect(panelTabs()).toEqual([OVERVIEW_PANE_ID, B])

  closeTabPane(B)

  expect(panelTabs()).toEqual([])
})

it('ON: closing the last tab from behind Overview hides the panel too', () => {
  setCloseSidePanelWithLastTab(true)
  sidePanel([A], OVERVIEW_PANE_ID)

  expect(isPaneVisible(OVERVIEW_PANE_ID)).toBe(true)
  closeTabPane(A)

  expect(panelTabs()).toEqual([])
})

it('ON: a plugin tab (Bot Screen) counts as a tab like any other', () => {
  setCloseSidePanelWithLastTab(true)
  sidePanel([SCREEN])

  closeTabPane(SCREEN)

  expect(panelTabs()).toEqual([])
})

it('ON: a tab that leaves the tree a render after its Close still hides the panel', () => {
  vi.useFakeTimers()
  setCloseSidePanelWithLastTab(true)
  sidePanel([A])
  // A Browser tab's preview closes first; its pane leaves when the tile unmounts.
  registerPaneCloser(A, () => setTimeout(() => dropTab(A), 50))

  closeTabPane(A)
  expect(panelTabs()).toEqual([OVERVIEW_PANE_ID, A])

  vi.advanceTimersByTime(50)

  expect(panelTabs()).toEqual([])
})

it('ON: stops watching once the settle window passes', () => {
  vi.useFakeTimers()
  setCloseSidePanelWithLastTab(true)
  sidePanel([A])
  // A Close that does not take the tab away (a guarded Close): nothing to react to.
  registerPaneCloser(A, () => undefined)

  closeTabPane(A)
  vi.advanceTimersByTime(2000)

  // Later, unrelated removals are not a tab close.
  dropTab(A)

  expect(panelTabs()).toEqual([OVERVIEW_PANE_ID])
})

it('ON: leaves a zone the user tiled on their own, the narrow sheets and classic alone', () => {
  setCloseSidePanelWithLastTab(true)
  registerPanes(A)
  $layoutTree.set(
    split('row', [
      group(['workspace'], { id: 'grp-main' }),
      group([A], { id: 'grp-tiled' }),
      group([OVERVIEW_PANE_ID, 'files'], { active: OVERVIEW_PANE_ID, id: 'grp-side' })
    ])
  )
  registerPaneCloser(A, () => dropTab(A))

  closeTabPane(A)
  expect(panelTabs()).toEqual([OVERVIEW_PANE_ID])

  for (const mode of ['narrow', 'classic']) {
    unregister.forEach(stop => stop())
    unregister = []
    $shellChoice.set(mode !== 'classic')
    $narrowViewport.set(mode === 'narrow')
    sidePanel([B])

    closeTabPane(B)

    expect(tabContribution.has(B)).toBe(false)
    // Nothing hid Overview: those layouts keep their own behaviour.
    expect($hiddenTreePanes.get().has(OVERVIEW_PANE_ID)).toBe(false)
  }
})
