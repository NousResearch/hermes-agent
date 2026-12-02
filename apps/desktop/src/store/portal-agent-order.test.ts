import { beforeEach, expect, it, vi } from 'vitest'

// The store is imported dynamically because persistence is only observable by
// re-evaluating the module (and its localStorage read) inside one test.
beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

it('persists machine order and each machine’s agent order across reloads', async () => {
  let order = await import('./portal-agent-order')

  order.persistMachineOrder(['local', 'remote'], ['remote', 'local'])
  order.persistAgentOrder('remote', ['agent-a', 'agent-b'], ['agent-b', 'agent-a'])

  vi.resetModules()
  order = await import('./portal-agent-order')

  expect(order.$portalMachineOrder.get()).toEqual(['remote', 'local'])
  expect(order.$portalAgentOrderByMachine.get()).toEqual({ remote: ['agent-b', 'agent-a'] })
})

it('moves machines and agents one slot with bounds checks', async () => {
  const order = await import('./portal-agent-order')
  const machines = ['a', 'b', 'c']

  expect(order.moveMachineOrder(machines, 'b', -1)).toEqual(['b', 'a', 'c'])
  expect(order.moveMachineOrder(machines, 'b', 1)).toEqual(['a', 'c', 'b'])
  expect(order.moveMachineOrder(machines, 'a', -1)).toBe(machines)
  expect(order.moveMachineOrder(machines, 'c', 1)).toBe(machines)
  expect(order.moveMachineOrder(machines, 'missing', 1)).toBe(machines)

  const agents = ['x', 'y', 'z']

  expect(order.moveAgentOrder('local', agents, 'z', -1)).toEqual(['x', 'z', 'y'])
  expect(order.moveAgentOrder('local', agents, 'x', -1)).toBe(agents)
  expect(order.moveAgentOrder('local', agents, 'z', 1)).toBe(agents)
})

it('reorders machines and agents onto a dropped target', async () => {
  const order = await import('./portal-agent-order')

  expect(order.reorderMachineList(['a', 'b', 'c'], 'a', 'c')).toEqual(['b', 'c', 'a'])
  expect(order.reorderMachineList(['a', 'b', 'c'], 'c', 'a')).toEqual(['c', 'a', 'b'])
  expect(order.reorderMachineList(['a', 'b'], 'b', 'b')).toEqual(['a', 'b'])
  expect(order.reorderMachineList(['a', 'b'], 'a', 'missing')).toEqual(['a', 'b'])

  expect(order.reorderAgentList('local', ['x', 'y', 'z'], 'y', 'z')).toEqual(['x', 'z', 'y'])
  expect(order.reorderAgentList('local', ['x', 'y'], 'x', 'x')).toEqual(['x', 'y'])
})

it('keeps filtered-out entries in their stored slots while a visible subset moves', async () => {
  const order = await import('./portal-agent-order')

  order.$portalMachineOrder.set(['a', 'hidden', 'b'])
  order.persistMachineOrder(['a', 'b'], ['b', 'a'])
  expect(order.$portalMachineOrder.get()).toEqual(['b', 'hidden', 'a'])

  order.$portalAgentOrderByMachine.set({ local: ['x', 'hidden', 'y'] })
  order.persistAgentOrder('local', ['x', 'y'], ['y', 'x'])
  expect(order.$portalAgentOrderByMachine.get()).toEqual({ local: ['y', 'hidden', 'x'] })
})

it('sorts custom-ordered entries first and alphabetises new/unordered ones after them', async () => {
  const order = await import('./portal-agent-order')

  const machines = ['zeta', 'alpha', 'custom']
  machines.sort((a, b) => order.compareMachineOrder(['custom'], a, b, a, b))
  expect(machines).toEqual(['custom', 'alpha', 'zeta'])

  const agents = ['mango', 'apple', 'pinned']
  agents.sort((a, b) => order.compareAgentOrder(['pinned'], a, b, a, b))
  expect(agents).toEqual(['pinned', 'apple', 'mango'])

  // No stored order at all: pure alphabetical fallback by the display label.
  expect(order.compareAgentOrder(undefined, 'b', 'a', 'Beta', 'Alpha')).toBeGreaterThan(0)
})

it('keys the untagged local pool as the local machine', async () => {
  const order = await import('./portal-agent-order')

  expect(order.machineOrderKey(null)).toBe('local')
  expect(order.machineOrderKey('')).toBe('local')
  expect(order.machineOrderKey('remote-1')).toBe('remote-1')
})
