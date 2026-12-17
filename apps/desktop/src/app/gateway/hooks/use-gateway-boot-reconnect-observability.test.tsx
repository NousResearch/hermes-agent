import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { beginGatewaySwitch, endGatewaySwitch } from '@/store/gateway-switch'
import { clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $gatewayState, setActiveSessionId } from '@/store/session'
import { $sessionTiles, clearAllSessionStates } from '@/store/session-states'

import { deferred } from '../../../test/deferred'
import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

const primaryConn = {
  authMode: 'token' as 'oauth' | 'token',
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

async function flushAsync() {
  await act(async () => {
    for (let i = 0; i < 6; i += 1) {
      await vi.advanceTimersByTimeAsync(0)
    }
  })
}

describe('manual reconnect observability before boot completes or during a switch (#164424)', () => {
  const originalWebSocket = globalThis.WebSocket
  const originalDesktop = window.hermesDesktop

  beforeEach(() => {
    vi.useFakeTimers()
    FakeWebSocket.instances = []
    FakeWebSocket.mode = 'open'
    FakeWebSocket.pingMode = 'pong'
    globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = fakeDesktop()
    clearNotifications()
    clearAllSessionStates()
    $sessionTiles.set([])
    $profiles.set([])
    $activeGatewayProfile.set('default')
    $connection.set(null)
    $gatewayState.set('idle')
    setActiveSessionId(null)
    $desktopBoot.set({
      error: null,
      fakeMode: false,
      message: '',
      phase: 'renderer.init',
      progress: 0,
      running: true,
      timestamp: 0,
      visible: true
    })
  })

  afterEach(() => {
    cleanup()
    closeSecondaryGateways()
    takeGatewaySurvivor()
    endGatewaySwitch()
    clearNotifications()
    clearAllSessionStates()
    globalThis.WebSocket = originalWebSocket
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = originalDesktop
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('manual reconnect after a failed boot clears latched bootstrap state and retries boot to completion', async () => {
    const resetBootstrap = vi.fn(async () => ({ ok: true }))
    let calls = 0

    const desktop = {
      ...fakeDesktop(),
      getConnection: vi.fn(async () => {
        calls += 1

        if (calls === 1) {
          throw new Error('hermes gateway ensure timed out')
        }

        return { ...primaryConn, mode: 'local' as const }
      }),
      resetBootstrap
    }

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()

    expect($desktopBoot.get().error).toContain('hermes gateway ensure timed out')
    expect($gatewayState.get()).not.toBe('open')

    // restart-followthrough stays a quiet no-op before boot completes.
    await act(async () => {
      await expect(reconnectGateway({ source: 'restart-followthrough' })).resolves.toBeUndefined()
    })
    expect(resetBootstrap).not.toHaveBeenCalled()
    expect(calls).toBe(1)

    // Manual Reconnect clears the latched failure and re-runs boot instead of no-oping.
    await act(async () => {
      await reconnectGateway()
    })
    await flushAsync()

    expect(resetBootstrap).toHaveBeenCalledOnce()
    expect(calls).toBe(2)
    expect($desktopBoot.get().phase).toBe('renderer.ready')
    expect($desktopBoot.get().error).toBeNull()
    expect($gatewayState.get()).toBe('open')
  })

  it('manual reconnect while boot is stalled re-triggers boot without tearing down a valid in-flight bootstrap', async () => {
    const resetBootstrap = vi.fn(async () => ({ ok: true }))
    const stalled = deferred<typeof primaryConn>()
    let calls = 0

    const desktop = {
      ...fakeDesktop(),
      getConnection: vi.fn(() => {
        calls += 1

        return calls === 1 ? stalled.promise : Promise.resolve({ ...primaryConn, mode: 'local' as const })
      }),
      resetBootstrap
    }

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()
    expect($desktopBoot.get().running).toBe(true)
    expect($gatewayState.get()).not.toBe('open')

    await act(async () => {
      await reconnectGateway()
    })
    await flushAsync()

    expect(resetBootstrap).not.toHaveBeenCalled()
    expect(calls).toBe(2)
    expect($desktopBoot.get().phase).toBe('renderer.ready')
    expect($gatewayState.get()).toBe('open')
  })

  it('manual reconnect while a gateway switch is in flight rejects with an actionable message instead of no-oping', async () => {
    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    const token = beginGatewaySwitch()

    try {
      await expect(reconnectGateway()).rejects.toThrow(/switch is already in progress/i)
      await expect(reconnectGateway({ source: 'restart-followthrough' })).resolves.toBeUndefined()
    } finally {
      endGatewaySwitch(token)
    }
  })

  it('manual reconnect during an in-flight background reconnect awaits the active attempt instead of returning immediately', async () => {
    const desktop = fakeDesktop()
    const revalidated = deferred<{ ok: boolean; rebuilt: boolean }>()

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    desktop.revalidateConnection.mockReturnValueOnce(revalidated.promise)
    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })
    expect(desktop.revalidateConnection).toHaveBeenCalledOnce()

    let manualSettled = false
    let manualPromise!: Promise<void>

    act(() => {
      manualPromise = reconnectGateway().then(() => {
        manualSettled = true
      })
    })
    await flushAsync()

    // Still pending while the in-flight reconnect attempt has not finished.
    expect(manualSettled).toBe(false)

    await act(async () => {
      revalidated.resolve({ ok: true, rebuilt: false })
      await vi.advanceTimersByTimeAsync(0)
      await manualPromise
    })

    expect(manualSettled).toBe(true)
    expect($gatewayState.get()).toBe('open')
  })

  it('manual reconnect reports a failed background dial it joins', async () => {
    const desktop = fakeDesktop()
    const revalidated = deferred<{ ok: boolean; rebuilt: boolean }>()

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    desktop.revalidateConnection.mockReturnValueOnce(revalidated.promise)
    desktop.getConnection.mockRejectedValueOnce(new Error('backend unreachable'))
    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })

    let manualPromise!: Promise<void>
    act(() => {
      manualPromise = reconnectGateway()
    })
    const failure = expect(manualPromise).rejects.toThrow(/gateway is not connected/i)

    await act(async () => {
      revalidated.resolve({ ok: true, rebuilt: false })
      await vi.advanceTimersByTimeAsync(0)
      await failure
    })
  })
})
