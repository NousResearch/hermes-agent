// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'

const released: string[] = []
const keepRoute = vi.fn((connectionId: string, _profile: string) => () => released.push(connectionId))
const openGatewayForAgent = vi.fn(async (_connectionId: string, _profile: string, _options: unknown) => undefined)
const disposeSecondariesForConnection = vi.fn()
// The gateways whose kept default-profile route is open.
const live = new Set<string>()

vi.mock('@/store/gateway', () => ({
  disposeSecondariesForConnection,
  gatewayRouteState: (connectionId: string, profile: string) => ({
    key: `${connectionId}:${profile}`,
    open: profile === 'default' && live.has(connectionId)
  }),
  openGatewayForAgent
}))
vi.mock('@/store/gateway-kept-routes', () => ({ keepRoute }))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')
const { $primaryGatewayRoute } = await import('@/store/gateway-primary-route')
const { $fleetRoster } = await import('@/store/fleet-roster')
const { startPersistentGateways } = await import('./gateway-persistence')

const registry = (ids: string[]): DesktopConnectionsRegistry => ({
  connections: ids.map(id => ({
    id,
    kind: id === 'local' ? 'local' : 'remote',
    label: id,
    tokenPreview: null,
    tokenSet: false
  })),
  primary: 'local',
  secureTokenStorage: true,
  version: 2
})

let stop: () => void = () => undefined

function installProbe(bootstrapNeeded: boolean) {
  const probeLocalBackend = vi.fn(async () => ({ bootstrapNeeded }))

  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { probeLocalBackend }

  return probeLocalBackend
}

beforeEach(() => {
  vi.useFakeTimers()
  released.length = 0
  live.clear()
  keepRoute.mockClear()
  openGatewayForAgent.mockClear()
  disposeSecondariesForConnection.mockClear()
  $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
  $connectionsRegistry.set(registry(['local', 'homelab', 'vps']))
  $fleetRoster.set(null)
})

afterEach(() => {
  stop()
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

it('keeps every registered gateway the primary socket does not serve connected, and lets a removed one go', () => {
  stop = startPersistentGateways()

  expect(keepRoute.mock.calls).toEqual([
    ['homelab', 'default'],
    ['vps', 'default']
  ])
  expect(openGatewayForAgent.mock.calls).toEqual([
    ['homelab', 'default', { automaticReconnect: true }],
    ['vps', 'default', { automaticReconnect: true }]
  ])

  // A dropped socket is redialed on the next tick; a live one is left alone.
  live.add('homelab')
  openGatewayForAgent.mockClear()
  vi.advanceTimersByTime(30_000)
  expect(openGatewayForAgent.mock.calls).toEqual([['vps', 'default', { automaticReconnect: true }]])

  $connectionsRegistry.set(registry(['local', 'homelab']))
  expect(released).toEqual(['vps'])
  expect(keepRoute).toHaveBeenCalledTimes(2)
})

it('keeps no socket for a tool-only SSH machine, and closes one dialed before that was known', () => {
  const hass = (agentToolsOnly: boolean): DesktopConnectionsRegistry => ({
    ...registry(['local']),
    connections: [
      ...registry(['local']).connections,
      { agentExec: true, agentToolsOnly, id: 'hass', kind: 'ssh', label: 'hass', tokenPreview: null, tokenSet: false }
    ]
  })

  $connectionsRegistry.set(hass(false))
  stop = startPersistentGateways()
  expect(openGatewayForAgent).toHaveBeenCalledTimes(1)

  $connectionsRegistry.set(hass(true))
  vi.advanceTimersByTime(60_000)

  expect(released).toEqual(['hass'])
  expect(disposeSecondariesForConnection.mock.calls).toEqual([['hass']])
  expect(openGatewayForAgent).toHaveBeenCalledTimes(1)
})

it.each([null, 'homelab'])('never warms This device behind a remote primary (%s)', async connectionId => {
  $primaryGatewayRoute.set({ connectionId, mode: 'remote' })
  const probe = installProbe(false)
  const oldRegistry = $connectionsRegistry.get()!
  $connectionsRegistry.set({ ...oldRegistry, primary: 'homelab' })
  stop = startPersistentGateways()

  await vi.advanceTimersByTimeAsync(60_000)
  $connectionsRegistry.set({ ...oldRegistry, primary: 'vps' })
  $primaryGatewayRoute.set({ connectionId: 'vps', mode: 'remote' })
  await vi.advanceTimersByTimeAsync(60_000)

  expect(probe).not.toHaveBeenCalled()
  expect(keepRoute.mock.calls).not.toContainEqual(['local', 'default'])
  expect(dialedRoutes()).not.toContainEqual(['local', 'default'])
  expect(dialedRoutes()).toContainEqual(['vps', 'default'])
  expect(dialedRoutes()).toContainEqual(['homelab', 'default'])
})

it('redials a dropped kept route even while a named profile on the same gateway stays open', () => {
  live.add('homelab')
  live.add('vps')
  stop = startPersistentGateways()
  expect(openGatewayForAgent).not.toHaveBeenCalled()

  // Only a named profile's socket on homelab stays open: the kept route itself dropped.
  live.delete('homelab')
  vi.advanceTimersByTime(30_000)

  expect(dialedRoutes()).toEqual([['homelab', 'default']])
})

/** (connection, profile) per dial, whatever options the keeper passes. */
function dialedRoutes(): unknown[][] {
  return openGatewayForAgent.mock.calls.map(call => call.slice(0, 2))
}

it("dials nothing while no primary route is published, so the primary's own gateway never gets a second socket", () => {
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  stop = startPersistentGateways()
  vi.advanceTimersByTime(30_000)
  expect(openGatewayForAgent).not.toHaveBeenCalled()

  $primaryGatewayRoute.set({ connectionId: 'homelab', mode: 'remote' })
  expect(dialedRoutes()).toEqual([['vps', 'default']])

  // A primary teardown clears the route until the next primary publishes.
  openGatewayForAgent.mockClear()
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  vi.advanceTimersByTime(30_000)
  expect(openGatewayForAgent).not.toHaveBeenCalled()
})

it('never keeps a synced Hermes Cloud machine the roster defers (asleep), and keeps it once the roster finds it awake', () => {
  const cloud = (id: string) => ({
    id,
    kind: 'cloud' as const,
    label: id,
    cloudAccountId: 'acct',
    cloudMachineId: `m-${id}`,
    tokenPreview: null,
    tokenSet: false
  })
  $connectionsRegistry.set({
    ...registry(['local']),
    connections: [...registry(['local']).connections, cloud('night-owl'), cloud('studio')]
  })
  stop = startPersistentGateways()
  // No roster yet: neither machine is known awake, so neither is dialed.
  expect(openGatewayForAgent).not.toHaveBeenCalled()

  const source = (connectionId: string, error?: string) => ({
    connectionId,
    label: connectionId,
    kind: 'cloud' as const,
    reachable: true,
    ...(error ? { error } : {})
  })
  $fleetRoster.set({ agents: [], sources: [source('night-owl', 'connect-on-demand'), source('studio')] })
  expect(openGatewayForAgent.mock.calls).toEqual([['studio', 'default', { automaticReconnect: true }]])

  openGatewayForAgent.mockClear()
  vi.advanceTimersByTime(30_000)
  expect(openGatewayForAgent.mock.calls).toEqual([['studio', 'default', { automaticReconnect: true }]])

  // Studio falls asleep: its kept route is released and it is no longer redialed.
  $fleetRoster.set({
    agents: [],
    sources: [source('night-owl', 'connect-on-demand'), source('studio', 'connect-on-demand')]
  })
  expect(released).toEqual(['studio'])
  openGatewayForAgent.mockClear()
  vi.advanceTimersByTime(30_000)
  expect(openGatewayForAgent).not.toHaveBeenCalled()
})
