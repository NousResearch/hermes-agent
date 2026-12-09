import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { group, split } from '../model'
import { $collapsedTreeSides, $dismissedPanes, $hiddenTreePanes, $layoutTree, setTreeSideCollapsed } from '../store'

import { LayoutTreeRoot } from '.'

// Folding or revealing a side column must re-lay-out the tree, never re-render the panes living in
// it. Before the memo boundary at tree-node.tsx, every side toggle re-rendered the chat transcript
// and the session list — the freeze reported when opening the sidebar from its icon.

const renders = new Map<string, number>()
let disposers: (() => void)[] = []

function probe(id: string, body: string) {
  function Probe() {
    renders.set(id, (renders.get(id) ?? 0) + 1)

    return <p>{body}</p>
  }

  return Probe
}

function mount() {
  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        <LayoutTreeRoot />
      </I18nProvider>
    </MemoryRouter>
  )
}

const sidebarTrack = () => screen.queryByText('Sidebar row')?.closest('[data-tree-group]')?.parentElement

beforeEach(() => {
  stubResizeObserver()
  stubMenuDomApis()
  renders.clear()
  $hiddenTreePanes.set(new Set())
  $dismissedPanes.set(new Set())
  $collapsedTreeSides.set(new Set())
  disposers = [
    registry.register({
      area: 'panes',
      data: { placement: 'left', width: '320px' },
      id: 'sessions',
      render: probe('sessions', 'Sidebar row'),
      title: 'Sessions'
    }),
    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: probe('workspace', 'Stage'),
      title: 'Workspace'
    })
  ]
  $layoutTree.set(split('row', [group(['sessions'], { id: 'side' }), group(['workspace'], { id: 'main' })]))
})

afterEach(() => {
  cleanup()
  disposers.forEach(dispose => dispose())
  $layoutTree.set(null)
  $collapsedTreeSides.set(new Set())
})

it('folds and reveals a side without re-rendering the panes inside it', () => {
  mount()
  const before = new Map(renders)

  act(() => setTreeSideCollapsed('left', true))
  expect(sidebarTrack()?.style.display).toBe('none')
  expect(renders.get('sessions')).toBe(before.get('sessions'))
  expect(renders.get('workspace')).toBe(before.get('workspace'))

  act(() => setTreeSideCollapsed('left', false))
  expect(sidebarTrack()?.style.display).not.toBe('none')
  expect(renders.get('sessions')).toBe(before.get('sessions'))
  expect(renders.get('workspace')).toBe(before.get('workspace'))
})
