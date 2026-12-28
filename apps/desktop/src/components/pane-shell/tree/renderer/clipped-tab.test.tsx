// @vitest-environment jsdom
import { readFileSync } from 'node:fs'

import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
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

  observe(tab: Element) {
    reports.push({
      fire: (shown, full) =>
        this.callback([
          { boundingClientRect: { width: full }, intersectionRect: { width: shown }, rootBounds: { width: STRIP } }
        ]),
      tab
    })
  }

  disconnect() {}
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
  vi.unstubAllGlobals()
})

it('offers a tab’s close button only while the strip shows the whole tab', () => {
  $layoutTree.set(split('row', [group(['workspace']), group(['files', 'review'], { active: 'files', id: 'side' })]))
  const root = $layoutTree.get()!
  const zone = (root.type === 'split' ? root.children[1] : root) as never

  render(
    <MemoryRouter>
      <TreeGroup node={zone} parentAxis="row" />
    </MemoryRouter>
  )

  const review = document.querySelector('[data-tree-tab="review"]')!
  const closeButton = () => getComputedStyle(review.querySelector('[data-slot="pane-tab-close"]')!).visibility
  const show = (shown: number, full: number) =>
    act(() =>
      reports
        .filter(report => report.tab === review)
        .at(-1)
        ?.fire(shown, full)
    )

  show(27, 101)
  expect(closeButton()).toBe('hidden')

  // Scrolled into view, and a tab wider than the strip that fills it: as shown as it can be.
  show(101, 101)
  expect(closeButton()).toBe('visible')
  show(STRIP, 192)
  expect(closeButton()).toBe('visible')

  // Middle click still closes a cut-off tab.
  show(27, 101)
  fireEvent.pointerDown(review, { button: 1 })
  fireEvent.pointerUp(review, { button: 1 })
  expect(allPaneIds($layoutTree.get()!)).not.toContain('review')
})
