// @vitest-environment jsdom
import { readFileSync } from 'node:fs'

import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'

import { group } from '../model'
import { $layoutTree } from '../store'

import { TreeGroup } from './tree-group'

const { document } = window
const CHATS = ['workspace', 'session-tile:a', 'session-tile:b']
const disposers: (() => void)[] = []

class TestResizeObserver {
  disconnect() {}
  observe() {}
  unobserve() {}
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  window.localStorage.clear()
  $shellChoice.set(true)
  document.documentElement.dataset.shell = 'portal'

  // The real rule for a chat tab's width: the one block of the sheet that starts tabs at 11rem.
  const css = readFileSync('src/app/redesign/portal-shell.css', 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
  const rule = css.match(/[^{}]+\{[^{}]*flex: 0 1 11rem;[^{}]*\}/)
  const style = document.createElement('style')
  // jsdom resolves the physical property.
  style.textContent = rule![0].replace('min-inline-size', 'min-width')
  document.head.append(style)

  disposers.push(
    () => style.remove(),
    ...[...CHATS, 'files'].map(id =>
      registry.register({
        area: 'panes',
        data: { placement: id === 'files' ? 'right' : 'main' },
        id,
        render: () => null,
        title: id
      })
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

/** The least width each tab of a zone gets with `active` in front. */
function widths(panes: string[], active: string) {
  const node = group(panes, { active, id: 'zone' })
  $layoutTree.set(node)

  const { unmount } = render(
    <MemoryRouter>
      <TreeGroup node={node} parentAxis="row" />
    </MemoryRouter>
  )

  const floors = [...document.querySelectorAll('[data-tree-tab]')].map(tab => getComputedStyle(tab).minWidth)
  unmount()

  return floors
}

it('gives every chat tab the same width whichever tab is in front', () => {
  for (const active of CHATS) {
    expect(widths(CHATS, active), active).toEqual(['10rem', '10rem', '10rem'])
  }
})

it('leaves a strip without the main chat sized by its titles', () => {
  expect(widths(['session-tile:a', 'files'], 'session-tile:a')).not.toContain('10rem')
})
