// @vitest-environment jsdom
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

it('keeps an untouched list alphabetic and a stored hand order on manual until the user picks', async () => {
  const order = await import('./portal-agent-order')

  expect(order.effectiveAgentOrderMode(null, {})).toBe('alphabetic')
  expect(order.effectiveAgentOrderMode(null, { local: [] })).toBe('alphabetic')
  expect(order.effectiveAgentOrderMode(null, { local: ['research'] })).toBe('manual')
  expect(order.effectiveAgentOrderMode('alphabetic', { local: ['research'] })).toBe('alphabetic')
  expect(order.effectiveAgentOrderMode('recency', {})).toBe('recency')
})

it('sorts alphabetic by label and recency by activity, ignoring a stored hand order', async () => {
  const order = await import('./portal-agent-order')

  // Manual would put the stored key first. Alphabetic does not.
  expect(order.compareAgentsByMode('manual', ['z'], 'a', 'z', 'Alpha', 'Zed')).toBeGreaterThan(0)
  expect(order.compareAgentsByMode('alphabetic', ['z'], 'a', 'z', 'Alpha', 'Zed')).toBeLessThan(0)

  // Newer activity first, even when the stored hand order names the older row.
  expect(order.compareAgentsByMode('recency', ['a'], 'a', 'z', 'Alpha', 'Zed', 10, 100)).toBeGreaterThan(0)
  // A missing clock sorts last. Equal clocks break on the label.
  expect(order.compareAgentsByMode('recency', undefined, 'a', 'z', 'Alpha', 'Zed', 5, 0)).toBeLessThan(0)
  expect(order.compareAgentsByMode('recency', undefined, 'a', 'z', 'Alpha', 'Zed', 0, 0)).toBeLessThan(0)
})

it('a drag writes the on-screen order and switches to manual together', async () => {
  const order = await import('./portal-agent-order')

  order.$portalAgentOrderMode.set('recency')
  const same = ['a', 'b']
  order.commitAgentReorder('local', same, same)
  expect(order.$portalAgentOrderMode.get()).toBe('recency')
  expect(order.$portalAgentOrderByMachine.get().local).toBeUndefined()

  order.commitAgentReorder('local', same, ['b', 'a'])
  expect(order.$portalAgentOrderMode.get()).toBe('manual')
  expect(order.$portalAgentOrderByMachine.get().local).toEqual(['b', 'a'])
})

it('persists the agent-order mode and drops a value it does not know', async () => {
  window.localStorage.setItem('hermes.desktop.portalSidebar.agentOrderMode.global.v1', 'recency')
  let order = await import('./portal-agent-order')

  expect(order.$portalAgentOrderMode.get()).toBe('recency')
  order.$portalAgentOrderMode.set('alphabetic')

  vi.resetModules()
  order = await import('./portal-agent-order')
  expect(order.$portalAgentOrderMode.get()).toBe('alphabetic')

  window.localStorage.setItem('hermes.desktop.portalSidebar.agentOrderMode.global.v1', 'main')
  vi.resetModules()
  order = await import('./portal-agent-order')
  expect(order.$portalAgentOrderMode.get()).toBeNull()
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

it('persists each agent’s project order across reloads and follows a rekey or drop', async () => {
  let order = await import('./portal-agent-order')

  order.persistProjectOrder('agent-a', ['p1', 'p2'], ['p2', 'p1'])

  vi.resetModules()
  order = await import('./portal-agent-order')

  expect(order.$portalProjectOrderByAgent.get()).toEqual({ 'agent-a': ['p2', 'p1'] })

  order.rekeyPortalProjectOrder('agent-a', 'agent-b')
  expect(order.$portalProjectOrderByAgent.get()).toEqual({ 'agent-b': ['p2', 'p1'] })

  order.dropPortalProjectOrder('agent-b')
  expect(order.$portalProjectOrderByAgent.get()).toEqual({})
})

it('moves and reorders projects with the same splice rules as agents', async () => {
  const order = await import('./portal-agent-order')
  const projects = ['p1', 'p2', 'p3']

  expect(order.moveProjectOrder('local', projects, 'p2', -1)).toEqual(['p2', 'p1', 'p3'])
  expect(order.moveProjectOrder('local', projects, 'p2', 1)).toEqual(['p1', 'p3', 'p2'])
  expect(order.moveProjectOrder('local', projects, 'p1', -1)).toBe(projects)
  expect(order.moveProjectOrder('local', projects, 'p3', 1)).toBe(projects)

  expect(order.reorderProjectList('local', projects, 'p1', 'p3')).toEqual(['p2', 'p3', 'p1'])
  expect(order.reorderProjectList('local', projects, 'p3', 'p1')).toEqual(['p3', 'p1', 'p2'])
  expect(order.reorderProjectList('local', projects, 'p2', 'p2')).toBe(projects)
})

it('keeps backend order until projects are custom-ordered, then ignores stale ids', async () => {
  const order = await import('./portal-agent-order')
  const projects = [{ id: 'p1' }, { id: 'p2' }, { id: 'p3' }]

  // No stored order: the backend's input order is untouched.
  expect(order.sortPortalProjects(projects, undefined).map(project => project.id)).toEqual(['p1', 'p2', 'p3'])
  expect(order.sortPortalProjects(projects, []).map(project => project.id)).toEqual(['p1', 'p2', 'p3'])

  // A stored order leads; projects without a slot keep their input order after it,
  // and ids for deleted projects are simply ignored.
  expect(order.sortPortalProjects(projects, ['deleted', 'p3']).map(project => project.id)).toEqual(['p3', 'p1', 'p2'])
  expect(order.sortPortalProjects(projects, ['p3', 'p1', 'p2']).map(project => project.id)).toEqual(['p3', 'p1', 'p2'])
})

it('keeps filtered-out projects in their stored slots while a visible subset moves', async () => {
  const order = await import('./portal-agent-order')

  order.$portalProjectOrderByAgent.set({ local: ['p1', 'hidden', 'p2'] })
  order.persistProjectOrder('local', ['p1', 'p2'], ['p2', 'p1'])
  expect(order.$portalProjectOrderByAgent.get()).toEqual({ local: ['p2', 'hidden', 'p1'] })
})
