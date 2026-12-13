import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'
import { setTabStripDefault } from '@/store/tabstrip-prefs'

import { group } from '../model'
import { $layoutTree } from '../store'

import { TreeGroup } from './tree-group'

// The portal stylesheet sizes chat tabs uniformly (11rem) on the main chat strip. That rule must
// hang off a marker that belongs to the STRIP, not to the active pane: `data-zone-pane` follows
// the active pane id, so keying width off it made every tab resize whenever a session tab was
// selected (#166873). jsdom has no layout, so the contract is observed at the marker.

class TestResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

beforeAll(() => {
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.setPointerCapture ??= () => undefined
  Element.prototype.releasePointerCapture ??= () => undefined
  HTMLElement.prototype.scrollIntoView ??= () => undefined
})

const disposers: (() => void)[] = []

const MAIN = ['workspace', 'session-tile:a', 'session-tile:b']

beforeEach(() => {
  window.localStorage.clear()
  $shellChoice.set(true)
  setTabStripDefault('always')

  for (const id of MAIN) {
    disposers.push(
      registry.register({
        area: 'panes',
        data: id === 'workspace' ? { placement: 'main', uncloseable: true } : { placement: 'main' },
        id,
        render: () => null,
        title: id
      })
    )
  }

  disposers.push(registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'files' }))
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  $shellChoice.set(null)
  setTabStripDefault('auto')
  $layoutTree.set(null)
})

const zone = (panes: string[], id: string, active = panes[0]) => (
  <MemoryRouter>
    <TreeGroup node={group(panes, { active, id })} parentAxis="row" />
  </MemoryRouter>
)

const strip = () => document.querySelector('[data-zone-tabstrip]')

describe('uniform chat-tab width follows the strip, not the active pane', () => {
  it('keeps the main chat strip marked while the active pane changes', () => {
    $layoutTree.set(group(MAIN, { active: 'workspace', id: 'grp-main' }))
    const { rerender } = render(zone(MAIN, 'grp-main'))

    for (const paneId of ['session-tile:a', 'session-tile:b', 'workspace']) {
      rerender(zone(MAIN, 'grp-main', paneId))

      expect(document.querySelector('[data-tree-group]')?.getAttribute('data-zone-pane')).toBe(paneId)
      expect(strip()?.hasAttribute('data-workspace-tabs')).toBe(true)
    }
  })

  it('does not mark a side-pane strip', () => {
    $layoutTree.set(group(['files'], { id: 'grp-side' }))
    render(zone(['files'], 'grp-side'))

    expect(strip()?.hasAttribute('data-workspace-tabs')).toBe(false)
  })
})
