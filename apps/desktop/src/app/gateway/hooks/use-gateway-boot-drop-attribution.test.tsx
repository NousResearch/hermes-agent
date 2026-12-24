import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $desktopBoot } from '@/store/boot'
import { noteBackendDrop, noteBackendReady } from '@/store/desktop-metrics'
import { closeSecondaryGateways } from '@/store/gateway'
import { endGatewaySwitch } from '@/store/gateway-switch'
import { clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

// The friction record itself is unit-tested in desktop-metrics-backend-drop.test.ts;
// here we pin what the boot hook tells it about each primary drop and redial.
vi.mock(import('@/store/desktop-metrics'), async importOriginal => ({
  ...(await importOriginal()),
  noteBackendDrop: vi.fn(),
  noteBackendReady: vi.fn()
}))

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

const primaryConn = {
  authMode: 'token' as const,
  baseUrl: 'https://vps.example.com',
  connectionId: 'primary-vps',
  mode: 'remote' as const,
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

function fakeDesktop() {
  return {
    getConnection: vi.fn(async () => primaryConn),
    getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? primaryConn.wsUrl),
    getBootProgress: vi.fn(async () => ({
      error: null as null | string,
      fakeMode: false,
      message: '',
      phase: 'init',
      progress: 0,
      retryable: false,
      running: true,
      timestamp: Date.now()
    })),
    onBootProgress: vi.fn(() => () => undefined),
    onBackendExit: vi.fn(() => () => undefined),
    onConnectionApplied: vi.fn(() => () => undefined),
    onPowerResume: vi.fn(() => () => undefined),
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
    onWindowStateChanged: vi.fn(() => () => undefined),
    profile: { get: vi.fn(async () => ({ profile: 'default' })) }
  }
}

function Harness() {
  useGatewayBoot({
    beforeConnectionSwitch: () => undefined,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig: async () => undefined,
    refreshSessions: async () => undefined
  })

  return null
}

const originalWebSocket = globalThis.WebSocket

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

function closeSurvivor() {
  try {
    takeGatewaySurvivor()?.gateway.close()
  } catch {
    // ignore
  }
}

beforeEach(() => {
  closeSurvivor()
  closeSecondaryGateways()
  clearAllSessionStates()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $profiles.set([])
  vi.useFakeTimers()
  vi.mocked(noteBackendDrop).mockClear()
  vi.mocked(noteBackendReady).mockClear()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  FakeWebSocket.readyPayload = { heartbeat: true, replay_epoch: 'epoch-a' }
  clearNotifications()
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = fakeDesktop()
  $gatewayState.set('idle')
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
  closeSurvivor()
  closeSecondaryGateways()
  clearAllSessionStates()
  $connection.set(null)
  endGatewaySwitch()
  FakeWebSocket.readyPayload = {}
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

describe('useGatewayBoot backend-drop attribution', () => {
  it("a heartbeat failure is recorded as Desktop's own timeout, with the epoch the socket was on", async () => {
    render(<Harness />)
    await advance(0)
    expect($gatewayState.get()).toBe('open')

    // A half-open socket: the backend stops answering, the client's heartbeat closes it.
    FakeWebSocket.pingMode = 'silent'
    await advance(60_000)

    expect(FakeWebSocket.instances[0].readyState).toBe(FakeWebSocket.CLOSED)
    expect(vi.mocked(noteBackendDrop).mock.calls).toEqual([['timeout', 'epoch-a']])

    // The redial's socket is a fresh generation: its own later server-side drop is not a liveness close.
    FakeWebSocket.pingMode = 'pong'
    await advance(30_000)
    expect($gatewayState.get()).toBe('open')
    act(() => FakeWebSocket.instances.at(-1)?.drop())
    await advance(0)

    expect(vi.mocked(noteBackendDrop).mock.calls).toEqual([
      ['timeout', 'epoch-a'],
      [null, 'epoch-a']
    ])
  })

  it('a server-side drop passes the pre-drop epoch, and the redial ready names the new process', async () => {
    render(<Harness />)
    await advance(0)
    expect($gatewayState.get()).toBe('open')
    expect(vi.mocked(noteBackendReady).mock.calls).toEqual([['epoch-a']])

    // The gateway restarts: the link dies, and the redial reaches a new process.
    FakeWebSocket.readyPayload = { heartbeat: true, replay_epoch: 'epoch-b' }
    act(() => FakeWebSocket.instances[0].drop())
    await advance(30_000)

    expect($gatewayState.get()).toBe('open')
    expect(vi.mocked(noteBackendDrop).mock.calls).toEqual([[null, 'epoch-a']])
    expect(vi.mocked(noteBackendReady).mock.calls.at(-1)).toEqual(['epoch-b'])
  })
})
