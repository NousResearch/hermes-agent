import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { $layoutEditMode } from '../../edit-mode'
import { rememberActivePane } from '../../workspace-scope'
import { group, split } from '../model'
import {
  $hiddenTreePanes,
  $layoutTree,
  declareDefaultTree,
  displayedPaneInGroup,
  markCollapsePane,
  noteActiveTreeGroup,
  registerPaneCloser,
  setTreeGroupMinimized
} from '../store'

import { TreeGroup } from './tree-group'

// Ground truth for "right-clicking logs doesn't even show Close, and ⌘W
// doesn't close it". Renders the REAL zone renderer and opens the REAL
// context menu.

beforeAll(() => {
  stubResizeObserver()
  stubMenuDomApis()
  // jsdom lacks CSS.escape, which tab-strip-scroll uses in a layout effect.
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
})

const disposers: (() => void)[] = []

beforeEach(async () => {
  window.localStorage.clear()

  // Per-test isolation: earlier cases dismiss / hide / minimize panes, and all
  // three live in module state that survives into the next test.
  const { $dismissedPanes, $hiddenTreePanes } = await import('../store')
  $layoutTree.set(null)
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())

  for (const [id, data] of [
    ['workspace', { placement: 'main', uncloseable: true }],
    ['terminal', { placement: 'bottom' }],
    ['logs', { placement: 'bottom' }]
  ] as const) {
    disposers.push(registry.register({ area: 'panes', data, id, render: () => null, title: id }))
  }

  markCollapsePane('terminal')
  markCollapsePane('logs')
  registerPaneCloser('terminal', () => undefined)
  registerPaneCloser('logs', () => undefined)
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
})

/** Radix opens a ContextMenu on contextmenu after a pointerdown positions it. */
function openContextMenu(target: HTMLElement) {
  fireEvent.pointerDown(target, { button: 2, pointerType: 'mouse' })
  fireEvent.contextMenu(target, { button: 2 })
}

const zoneAt = (index: number) => {
  const node = $layoutTree.get()!

  return (node.type === 'split' ? node.children[index] : node) as never
}

const tabEl = (paneId: string) => document.querySelector<HTMLElement>(`[data-tree-tab="${paneId}"]`)

describe('right-clicking a tool panel tab', () => {
  it('offers Close when logs is STACKED with the terminal', async () => {
    declareDefaultTree(
      split('column', [
        group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        group(['terminal', 'logs'], { active: 'logs', id: 'grp-tools' })
      ])
    )
    render(<TreeGroup node={zoneAt(1)} parentAxis="column" />)

    openContextMenu(tabEl('logs')!)

    expect(await screen.findByRole('menuitem', { name: /^close$/i })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /hide tabs/i })).toBeTruthy()
  })

  it('offers Close when logs is ALONE in its zone', async () => {
    declareDefaultTree(
      split('column', [
        group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        group(['logs'], { active: 'logs', id: 'grp-logs' })
      ])
    )
    render(<TreeGroup node={zoneAt(1)} parentAxis="column" />)

    const tab = tabEl('logs')
    expect(tab).toBeTruthy()

    openContextMenu(tab!)

    expect(await screen.findByRole('menuitem', { name: /^close$/i })).toBeTruthy()
    // The last pane's strip never hides, so the row would do nothing (#171479).
    expect(screen.queryByRole('menuitem', { name: /hide tabs/i })).toBeNull()
  })

  it('offers Close while the zone is MINIMIZED to its rail', async () => {
    declareDefaultTree(
      split('column', [
        group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        group(['terminal', 'logs'], { active: 'logs', id: 'grp-tools' })
      ])
    )
    setTreeGroupMinimized('grp-tools', true)
    render(<TreeGroup node={zoneAt(1)} parentAxis="column" />)

    openContextMenu(tabEl('logs')!)

    expect(await screen.findByRole('menuitem', { name: /^close$/i })).toBeTruthy()
  })
})

describe('zone menu shortcut', () => {
  it('shows the tab-strip chord in the menu', async () => {
    declareDefaultTree(
      split('column', [
        group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        group(['terminal', 'logs'], { active: 'logs', id: 'grp-tools' })
      ])
    )
    render(<TreeGroup node={zoneAt(1)} parentAxis="column" />)

    openContextMenu(tabEl('logs')!)

    // jsdom is not a Mac, so the default `mod+alt+t` renders as Ctrl+Alt+T.
    const item = await screen.findByRole('menuitem', { name: /(?:show|hide) tabs/i })

    expect(item.textContent).toContain('Ctrl+Alt+T')
  })
})

describe('⌘W over a focused tool panel', () => {
  it('closes the logs tab and the toggle brings it back', async () => {
    const { closeActiveTab } = await import('@/app/chat/close-tab')
    const { allPaneIds } = await import('../model')
    const { revealTreePane, setPaneCollapsed } = await import('../store')

    declareDefaultTree(
      split('column', [
        group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        group(['terminal', 'logs'], { active: 'logs', id: 'grp-tools' })
      ])
    )

    // Production wiring (bindPaneCollapse): a store drives visibility, its
    // closer collapses, its opener reveals.
    let open = true
    registerPaneCloser('logs', () => {
      open = false
      setPaneCollapsed('logs', true)
    })

    // The user clicked into the tools zone — ⌘W must act on ITS active tab.
    noteActiveTreeGroup('grp-tools')

    closeActiveTab()

    // The tab left the strip, and the toggle knows the pane is off.
    expect(allPaneIds($layoutTree.get()!)).not.toContain('logs')
    expect(open).toBe(false)

    // Toggling it back on re-adopts the pane (revealTreePane un-dismisses).
    open = true
    revealTreePane('logs')

    expect(allPaneIds($layoutTree.get()!)).toContain('logs')
  })

  it('leaves the uncloseable workspace zone to the chat rung', async () => {
    const { allPaneIds } = await import('../model')
    const { closeFocusedTreeTab } = await import('../close-focused-tab')

    declareDefaultTree(
      split('column', [
        group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        group(['logs'], { active: 'logs', id: 'grp-logs' })
      ])
    )

    noteActiveTreeGroup('grp-main')

    // Pointer/focus on main: must decline, not reach across and close the logs
    // pane the user isn't looking at.
    expect(closeFocusedTreeTab()).toBe(false)
    expect(allPaneIds($layoutTree.get()!)).toContain('logs')
  })
})

// #169656: the chat a zone shows in place of a closed tool is the one the next layout pick keeps.
it('layout editing, which reveals closed tools, does not make the zone forget its chat tab', () => {
  const tile = 'session-tile:laptop'
  disposers.push(
    registry.register({ area: 'panes', data: { placement: 'main' }, id: tile, render: () => null, title: 'Laptop' })
  )
  setInterfaceMode('advanced')
  const node = group(['workspace', tile, 'logs'], { active: 'logs', id: 'grp-main' })
  $hiddenTreePanes.set(new Set(['logs']))
  $layoutTree.set(node)
  rememberActivePane('sessions', tile)
  render(<TreeGroup node={node} parentAxis="column" />)

  act(() => $layoutEditMode.set(true))
  act(() => $layoutEditMode.set(false))

  expect(displayedPaneInGroup(node)).toBe(tile)
})
