// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { SplitNode } from './model'

beforeEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  vi.resetModules()
})

afterEach(() => vi.resetModules())

/** Two chats side by side, then a Browser docked on the first. */
async function dockBesideTwoChats(chats = [1, 1]) {
  const tree = await import('./store')
  const model = await import('./model')
  const { registry } = await import('@/contrib/registry')
  const pane = (id: string, data: Record<string, unknown>) =>
    registry.register({ area: 'panes', data, id, render: () => null, title: id })

  pane('workspace', { placement: 'main', uncloseable: true })
  pane('chat-2', { placement: 'main' })
  tree.declareDefaultTree(model.split('row', [model.group(['workspace']), model.group(['chat-2'])], chats))
  tree.watchContributedPanes()
  pane('browser', { dock: { pane: 'workspace', pos: 'right' }, placement: 'main' })

  const row = () => tree.$layoutTree.get() as SplitNode
  expect(row().children).toHaveLength(3)

  return { model, pane, row, tree }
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

const even = (row: () => SplitNode) => Math.abs(row().weights[0] - row().weights[1]) < 1e-9

it.each([
  ['the first tab first', ['browser', 'browser-2']],
  ['the last tab first', ['browser-2', 'browser']]
])('puts the divider back when %s closes', async (_name, order) => {
  const { pane, row, tree } = await dockBesideTwoChats()
  pane('browser-2', { dock: { pane: 'browser', pos: 'center' }, placement: 'main' })
  expect(row().children).toHaveLength(3)

  order.forEach(id => tree.removeTreePane(id))

  expect(row().children).toHaveLength(2)
  expect(even(row)).toBe(true)
})

it('gives no width to the wrong chat after the layout was flipped', async () => {
  const { model, row, tree } = await dockBesideTwoChats([2, 1])
  expect(row().weights).toEqual([1, 1, 1])

  tree.$layoutTree.set(model.mirrorTreeHorizontal(tree.$layoutTree.get()!))
  tree.removeTreePane('browser')

  expect(even(row)).toBe(true)
})
