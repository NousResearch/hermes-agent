import { expect, test } from 'vitest'

import { desktopMachineRegistry, normalizeRegistry } from './connection-registry'

test('Light omits the managed machine without rewriting the shared registry or restoring a local selection', () => {
  const registry = normalizeRegistry({
    primary: 'home',
    launchMode: 'last-used',
    lastUsed: 'local',
    connections: [
      { id: 'home', kind: 'remote', label: 'Home', url: 'https://home.example.com' },
      { id: 'work', kind: 'ssh', label: 'Work', host: 'work.example.com' }
    ]
  })

  const light = desktopMachineRegistry(registry, true)
  expect(light.connections.map(c => c.id)).toEqual(['home', 'work'])
  expect(light.lastUsed).toBe('home')
  expect(desktopMachineRegistry({ ...registry, lastUsed: 'work' }, true).lastUsed).toBe('work')
  expect(desktopMachineRegistry(registry, false)).toBe(registry)
  expect(registry.connections.map(c => c.id)).toEqual(['local', 'home', 'work'])
  expect(registry.lastUsed).toBe('local')
})

test('Light never promotes a saved secondary machine to primary during setup', () => {
  const registry = normalizeRegistry({
    connections: [{ id: 'work', kind: 'ssh', label: 'Work', host: 'work.example.com' }]
  })

  expect(desktopMachineRegistry(registry, true)).toBe(registry)
})
