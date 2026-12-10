// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'

// The user turned "Connect This device at startup" off in an earlier run.
localStorage.setItem('hermes.desktop.localDeviceOnDemand.v1', 'true')

const keepRoute = vi.fn((_connectionId: string, _profile: string) => () => undefined)
const openGatewayForAgent = vi.fn(async (_connectionId: string, _profile: string) => undefined)

vi.mock('@/store/gateway', () => ({
  gatewayRouteState: (connectionId: string, profile: string) => ({ key: `${connectionId}:${profile}`, open: false }),
  openGatewayForAgent
}))
vi.mock('@/store/gateway-kept-routes', () => ({ keepRoute }))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')
const { $primaryGatewayRoute } = await import('@/store/gateway-primary-route')
const { startPersistentGateways } = await import('./gateway-persistence')

const registry: DesktopConnectionsRegistry = {
  connections: ['local', 'homelab', 'vps'].map(id => ({
    id,
    kind: id === 'local' ? 'local' : 'remote',
    label: id,
    tokenPreview: null,
    tokenSet: false
  })),
  primary: 'homelab',
  secureTokenStorage: true,
  version: 2
}

let stop: () => void = () => undefined

const dialed = () => openGatewayForAgent.mock.calls.map(([connectionId]) => connectionId)

beforeEach(() => {
  vi.useFakeTimers()
  openGatewayForAgent.mockClear()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    probeLocalBackend: async () => ({ bootstrapNeeded: false })
  }
  $connectionsRegistry.set(registry)
})

afterEach(() => {
  stop()
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

it('a This device set to connect on demand is never dialed while another machine is Primary, and is once it is Primary', async () => {
  $primaryGatewayRoute.set({ connectionId: 'homelab', mode: 'remote' })
  stop = startPersistentGateways()
  await vi.advanceTimersByTimeAsync(90_000)

  expect(dialed()).toContain('vps')
  expect(dialed()).not.toContain('local')

  // Make primary on This device: the window's own socket still serves the remote until a relaunch.
  $connectionsRegistry.set({ ...registry, primary: 'local' })
  await vi.advanceTimersByTimeAsync(0)

  expect(dialed()).toContain('local')
})

it('turning startup back on keeps This device connected again, without a relaunch', async () => {
  const { setLocalDeviceOnDemand } = await import('@/store/local-device-on-demand')

  try {
    $primaryGatewayRoute.set({ connectionId: 'homelab', mode: 'remote' })
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(0)
    expect(dialed()).not.toContain('local')

    setLocalDeviceOnDemand(false)
    await vi.advanceTimersByTimeAsync(0)

    expect(dialed()).toContain('local')
  } finally {
    // The stored choice the other test starts from.
    setLocalDeviceOnDemand(true)
  }
})
