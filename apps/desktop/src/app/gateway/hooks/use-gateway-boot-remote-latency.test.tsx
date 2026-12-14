import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

// Round trips a remote gateway costs Desktop: the REST reads that fill the
// sidebar and settings must not queue behind the WebSocket handshake.
vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

const HANDSHAKE_MS = 400
const originalWebSocket = globalThis.WebSocket

const remote = {
  authMode: 'token' as const,
  baseUrl: 'https://vps.example.com',
  connectionId: 'vps',
  mode: 'remote' as const,
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

function closeGateways() {
  takeGatewaySurvivor()?.gateway.close()
  closeSecondaryGateways()
}

beforeEach(() => {
  closeGateways()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $gatewayState.set('idle')
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.pingMode = 'pong'
  FakeWebSocket.instances = []
  FakeWebSocket.openDelayMs = HANDSHAKE_MS
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  const off = () => () => undefined
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
    getConnection: vi.fn(async () => remote),
    getGatewayWsUrl: vi.fn(async () => remote.wsUrl),
    getBootProgress: async () => ({ running: true, phase: 'init', progress: 0 }),
    onBootProgress: off,
    onBackendExit: off,
    onConnectionApplied: off,
    onPowerResume: off,
    onWindowStateChanged: off,
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
    profile: { get: async () => ({ profile: 'default' }), getDefault: async () => null }
  }
  $desktopBoot.set({
    error: null,
    fakeMode: false,
    message: '',
    phase: 'init',
    progress: 0,
    running: true,
    timestamp: Date.now(),
    visible: true
  })
})

afterEach(() => {
  cleanup()
  closeGateways()
  $connection.set(null)
  FakeWebSocket.openDelayMs = 0
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

function bootHarness() {
  const calls = { config: [] as boolean[], sessions: [] as boolean[] }
  const socketOpen = () => FakeWebSocket.instances.some(ws => ws.readyState === FakeWebSocket.OPEN)

  function Harness() {
    useGatewayBoot({
      beforeConnectionSwitch: () => undefined,
      handleGatewayEvent: () => undefined,
      handleServerRequest: () => false,
      onConnectionReady: () => undefined,
      onGatewayReady: () => undefined,
      refreshHermesConfig: async () => void calls.config.push(socketOpen()),
      refreshSessions: async () => void calls.sessions.push(socketOpen())
    })

    return null
  }

  render(<Harness />)

  return calls
}

it('boot starts the config and session-list reads during the WebSocket handshake, not after it', async () => {
  const calls = bootHarness()

  // Drain every await short of the handshake itself.
  await act(async () => {
    await vi.advanceTimersByTimeAsync(HANDSHAKE_MS - 1)
  })

  // Both REST reads are already in flight while the socket is still dialing.
  expect(calls).toEqual({ config: [false], sessions: [false] })
  expect($desktopBoot.get().running).toBe(true)

  await act(async () => {
    await vi.advanceTimersByTimeAsync(1)
  })

  expect($gatewayState.get()).toBe('open')
  expect($desktopBoot.get().running).toBe(false)
  // Still exactly one read each: nothing is refetched after the dial lands.
  expect(calls).toEqual({ config: [false], sessions: [false] })
})
