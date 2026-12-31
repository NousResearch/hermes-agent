import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { group } from '../model'
import { $layoutTree } from '../store'

import { TreeGroup } from './tree-group'

let dispose: (() => void) | undefined

afterEach(() => {
  cleanup()
  dispose?.()
  $layoutTree.set(null)
  $shellChoice.set(null)
  vi.unstubAllGlobals()
})

/** A strip of `ids`, and how many times each tab has drawn since the last read. */
function mountStrip(ids: string[]) {
  $shellChoice.set(false)
  stubMenuDomApis()
  stubResizeObserver()
  let drawn: string[] = []

  const register = (id: string, title = id) =>
    registry.register({
      area: 'panes',
      // Called once by each draw of the tab it wraps.
      data: { placement: 'main', tabWrap: (tab: React.ReactElement) => (drawn.push(id), tab) },
      id,
      render: () => null,
      title
    })

  const disposers = ids.map(id => register(id))
  dispose = () => disposers.forEach(off => off())

  const strip = (active: string) => {
    const node = group(ids, { active, id: 'zone', tabStrip: 'always' })

    $layoutTree.set(node)

    return (
      <MemoryRouter>
        <TreeGroup node={node} />
      </MemoryRouter>
    )
  }

  const view = render(strip(ids[0]!))

  return {
    drawnSince: (change: () => void) => {
      drawn = []
      act(change)

      return [...new Set(drawn)].sort()
    },
    retitle: (id: string, title: string) => disposers.push(register(id, title)),
    show: (active: string) => view.rerender(strip(active))
  }
}

it('draws only the tab that was left and the tab that was entered on a switch', () => {
  const { drawnSince, retitle, show } = mountStrip(['a', 'b', 'c', 'd', 'e'])

  expect(drawnSince(() => show('b'))).toEqual(['a', 'b'])
  expect(screen.getByRole('tab', { name: 'b' }).getAttribute('aria-selected')).toBe('true')
  expect(screen.getByRole('tab', { name: 'a' }).getAttribute('aria-selected')).toBe('false')

  // A tab's own change still reaches it, and it alone.
  expect(drawnSince(() => retitle('d', 'Renamed'))).toEqual(['d'])
  expect(screen.getByRole('tab', { name: 'Renamed' })).toBeTruthy()
})

it('acts on the strip as it is now from a tab that has not drawn since', () => {
  const { show } = mountStrip(['a', 'b', 'c', 'd'])

  show('b')
  // `d` last drew while `a` was active; its Arrow-key move still walks the current strip.
  const last = screen.getByRole('tab', { name: 'd' })
  last.focus()
  fireEvent.keyDown(last, { key: 'ArrowLeft' })
  expect(globalThis.document.activeElement).toBe(screen.getByRole('tab', { name: 'c' }))
})
