// @vitest-environment jsdom
import { readFileSync } from 'node:fs'

import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { WorkspaceTabMenu } from '@/app/chat/session-tile'
import { registry } from '@/contrib/registry'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { allPaneIds, group, split } from '../model'
import { $dismissedPanes, $hiddenTreePanes, $layoutTree } from '../store'

import { TreeGroup } from './tree-group'

const { document } = window
const STRIP = 115
let reports: { fire: (shown: number, full: number) => void; tab: Element }[] = []
const disposers: (() => void)[] = []

// jsdom has no layout: the browser's own report of how much of a tab shows is the input here.
class TestIntersectionObserver {
  constructor(private callback: (entries: unknown[]) => void) {}

  private seen: Element[] = []

  observe(tab: Element) {
    this.seen.push(tab)
    reports.push({
      fire: (shown, full) =>
        this.callback([
          { boundingClientRect: { width: full }, intersectionRect: { width: shown }, rootBounds: { width: STRIP } }
        ]),
      tab
    })
  }

  disconnect() {
    reports = reports.filter(report => !this.seen.includes(report.tab))
  }
}

class TestResizeObserver {
  disconnect() {}
  observe() {}
  unobserve() {}
}

beforeEach(() => {
  reports = []
  vi.stubGlobal('IntersectionObserver', TestIntersectionObserver)
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  window.localStorage.clear()
  $shellChoice.set(true)
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())

  // The real rule for a tab the strip cuts off.
  const css = readFileSync('src/app/redesign/portal-shell.css', 'utf8')
  const start = css.indexOf(
    ":root[data-shell='portal'] [data-zone-tabstrip] [role='tab'][data-clipped] [data-slot='pane-tab-close']"
  )
  const style = document.createElement('style')
  style.textContent = start < 0 ? '' : css.slice(start, css.indexOf('}', start) + 1)
  document.head.append(style)
  document.documentElement.dataset.shell = 'portal'

  disposers.push(
    () => style.remove(),
    ...['files', 'review'].map(id =>
      registry.register({ area: 'panes', data: { placement: 'right' }, id, render: () => null, title: id })
    )
  )
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  delete document.documentElement.dataset.shell
  $layoutTree.set(null)
  $shellChoice.set(null)
  $selectedStoredSessionId.set(null)
  vi.unstubAllGlobals()
})

function mountZone(node: ReturnType<typeof group>) {
  $layoutTree.set(split('row', [group(['sessions']), node]))

  render(
    <MemoryRouter>
      <TreeGroup node={node} parentAxis="row" />
    </MemoryRouter>
  )
}

const tabOf = (id: string) => document.querySelector(`[data-tree-tab="${id}"]`)!

const closeButton = (id: string) =>
  getComputedStyle(tabOf(id).querySelector('[data-slot="pane-tab-close"]')!).visibility

/** The browser reports how much of the tab now in the document shows. */
const show = (id: string, shown: number, full: number) =>
  act(() => reports.find(report => report.tab === tabOf(id))?.fire(shown, full))

it('offers a tab’s close button only while the strip shows the whole tab', () => {
  mountZone(group(['files', 'review'], { active: 'files', id: 'side' }))

  show('review', 27, 101)
  expect(closeButton('review')).toBe('hidden')

  // Scrolled into view, and a tab wider than the strip that fills it: as shown as it can be.
  show('review', 101, 101)
  expect(closeButton('review')).toBe('visible')
  show('review', STRIP, 192)
  expect(closeButton('review')).toBe('visible')

  // Middle click still closes a cut-off tab.
  show('review', 27, 101)
  fireEvent.pointerDown(tabOf('review'), { button: 1 })
  fireEvent.pointerUp(tabOf('review'), { button: 1 })
  expect(allPaneIds($layoutTree.get()!)).not.toContain('review')
})

it('keeps the rule for a chat’s tab after its first message replaces the tab’s element', () => {
  disposers.push(
    registry.register({
      area: 'panes',
      data: { placement: 'main', tabWrap: (tab: React.ReactElement) => <WorkspaceTabMenu>{tab}</WorkspaceTabMenu> },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    })
  )
  mountZone(group(['workspace', 'files'], { active: 'files', id: 'main' }))
  const draft = tabOf('workspace')

  act(() => $selectedStoredSessionId.set('first-chat'))
  expect(draft.isConnected).toBe(false)
  expect(reports.some(report => report.tab === draft)).toBe(false)

  show('workspace', 20, 127)
  expect(closeButton('workspace')).toBe('hidden')
  show('workspace', 127, 127)
  expect(closeButton('workspace')).toBe('visible')
})

it('keeps the close button of a tab pressed while cut off hidden until the pointer leaves', () => {
  vi.useFakeTimers()

  try {
    mountZone(group(['files', 'review'], { active: 'files', id: 'side' }))
    show('review', 27, 101)
    fireEvent.pointerDown(tabOf('review'), { button: 0 })
    show('review', 101, 101)
    expect(closeButton('review')).toBe('hidden')

    // The pointer leaves between the presses of a double-click, and is back for the second one.
    fireEvent(tabOf('review'), new PointerEvent('pointerleave'))
    act(() => void vi.advanceTimersByTime(300))
    fireEvent(tabOf('review'), new PointerEvent('pointerenter'))
    act(() => void vi.advanceTimersByTime(1000))
    expect(closeButton('review')).toBe('hidden')

    fireEvent(tabOf('review'), new PointerEvent('pointerleave'))
    act(() => void vi.advanceTimersByTime(500))
    expect(closeButton('review')).toBe('visible')
  } finally {
    vi.useRealTimers()
  }
})
