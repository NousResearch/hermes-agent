import { useStore } from '@nanostores/react'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { stubResizeObserver } from '@/test/jsdom'

import { group, split } from '../model'
import { $hiddenTreePanes, $layoutTree, activateTreePane } from '../store'

import { TreeNode } from './tree-node'

const renders: Record<string, number> = {}
const disposers: (() => void)[] = []

/** Counts every render of a pane body — the fan-out the tree memo prevents. */
function Counted({ id }: { id: string }) {
  renders[id] = (renders[id] ?? 0) + 1

  return <span data-pane={id}>{id}</span>
}

function Layout() {
  const tree = useStore($layoutTree)

  return tree ? <TreeNode node={tree} root /> : null
}

beforeAll(() => {
  stubResizeObserver()
  // jsdom lacks CSS.escape, which the tab strip uses in a layout effect.
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
})

beforeEach(() => {
  window.localStorage.clear()
  $hiddenTreePanes.set(new Set())

  for (const id of ['a1', 'a2', 'b1', 'b2']) {
    disposers.push(
      registry.register({
        area: 'panes',
        data: {},
        id,
        render: () => <Counted id={id} />,
        title: id
      })
    )
  }

  const tree = split(
    'row',
    [group(['a1', 'a2'], { id: 'zone-a' }), group(['b1', 'b2'], { id: 'zone-b' })],
    [0.5, 0.5],
    'root'
  )

  act(() => $layoutTree.set(tree))
})

afterEach(() => {
  cleanup()
  $layoutTree.set(null)
  $hiddenTreePanes.set(new Set())
  disposers.splice(0).forEach(dispose => dispose())
  for (const id of Object.keys(renders)) {
    delete renders[id]
  }
})

describe('layout tree memo', () => {
  it('does not re-render an untouched sibling zone when another zone switches tab', () => {
    render(
      <MemoryRouter>
        <Layout />
      </MemoryRouter>
    )

    expect(renders.a1).toBeGreaterThan(0)

    for (const id of Object.keys(renders)) {
      delete renders[id]
    }

    act(() => activateTreePane('zone-b', 'b2'))

    // The tab switch cloned zone-b and every ancestor split, but left zone-a's
    // node identity intact — memo stops the recursion there.
    expect(renders.a1 ?? 0).toBe(0)
    expect(renders.a2 ?? 0).toBe(0)
    expect(renders.b2).toBeGreaterThan(0)
  })
})
