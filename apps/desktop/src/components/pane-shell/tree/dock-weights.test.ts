// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { SplitNode } from './model'

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

afterEach(() => vi.resetModules())

/** Two chats side by side, 1:1, then a Browser docked on the first. */
async function dockBesideTwoChats() {
  const tree = await import('./store')
  const model = await import('./model')
  const { registry } = await import('@/contrib/registry')
  const pane = (id: string, data: Record<string, unknown>) =>
    registry.register({ area: 'panes', data, id, render: () => null, title: id })

  pane('workspace', { placement: 'main', uncloseable: true })
  pane('chat-2', { placement: 'main' })
  tree.declareDefaultTree(model.split('row', [model.group(['workspace']), model.group(['chat-2'])], [1, 1]))
  tree.watchContributedPanes()
  pane('browser', { dock: { pane: 'workspace', pos: 'right' }, placement: 'main' })

  const row = () => tree.$layoutTree.get() as SplitNode
  expect(row().children).toHaveLength(3)

  return { row, tree }
}

it('closing a docked pane puts the divider between two chats back', async () => {
  const { row, tree } = await dockBesideTwoChats()

  tree.removeTreePane('browser')

  expect(row().children).toHaveLength(2)
  expect(row().weights[0]).toBeCloseTo(row().weights[1])
})

it('keeps a divider the user dragged while the pane was open', async () => {
  const { row, tree } = await dockBesideTwoChats()

  tree.setTreeSplitWeights(row().id, [3, 1, 1])
  tree.removeTreePane('browser')

  expect(row().weights[0]).toBeGreaterThan(row().weights[1])
})
