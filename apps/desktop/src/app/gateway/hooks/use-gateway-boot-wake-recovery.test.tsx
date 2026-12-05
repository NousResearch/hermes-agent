import { isGatewayReauthRequired } from '@hermes/shared'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { LIVENESS_PROBE_TIMEOUT_MS, LIVENESS_REPROBE_DELAY_MS } from '@/lib/gateway-liveness-policy'
import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways, ensureGatewayForAgent } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { endGatewaySwitch } from '@/store/gateway-switch'
import { clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $gatewayState, setActiveSessionId } from '@/store/session'
import { $sessionTiles, $workingSessionIds, clearAllSessionStates, publishSessionState } from '@/store/session-states'

import { deferred } from '../../../test/deferred'
import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'
import { useGatewayRequest } from './use-gateway-request'

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

let connectionApplied: null | (() => void) = null

const primaryConn = {
  authMode: 'token' as 'oauth' | 'token',
  baseUrl: 'https://vps.example.com',
  connectionId: 'primary-vps',
  mode: 'remote' as const,
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

const secondaryConn = {
  authMode: 'token' as const,
  baseUrl: 'https://coder.example.com',
  connectionId: 'coder-remote',
  mode: 'remote' as const,
  profile: 'coder',
  token: 'c',
  wsUrl: 'wss://coder.example.com/api/ws?token=c'
}

class RecordingWebSocket extends FakeWebSocket {
  static pingFramesSent = 0

  override send(data: string) {
    try {
      const frame = JSON.parse(data) as { method?: string }

      if (frame.method === 'gateway.ping' || frame.method === 'ping') {
        RecordingWebSocket.pingFramesSent += 1
      }
    } catch {
      // ignore non-JSON frames
    }

    super.send(data)
  }
}

function fakeDesktop() {
  return {
    getConnection: vi.fn(async () => primaryConn),
    getConnectionFor: vi.fn(async () => secondaryConn),
    getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? primaryConn.wsUrl),
    getGatewayWsUrlFor: vi.fn(async () => secondaryConn.wsUrl),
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
    onConnectionApplied: vi.fn((callback: () => void) => {
      connectionApplied = callback

      return () => {
        connectionApplied = null
      }
    }),
    onPowerResume: vi.fn(() => () => undefined),
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
    onWindowStateChanged: vi.fn(() => () => undefined),
    profile: { get: vi.fn(async () => ({ profile: 'default' })) }
  }
}

function Harness({
  refreshHermesConfig = async () => undefined,
  refreshSessions = async () => undefined
}: {
  refreshHermesConfig?: (force?: boolean, shouldPublish?: () => boolean) => Promise<void>
  refreshSessions?: (shouldPublish?: () => boolean) => Promise<void>
} = {}) {
  useGatewayBoot({
    beforeConnectionSwitch: () => undefined,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig,
    refreshSessions
  })

  return null
}

const originalWebSocket = globalThis.WebSocket
const originalVisibilityDescriptor = Object.getOwnPropertyDescriptor(globalThis.document, 'visibilityState')

function setDocumentVisibility(state: 'hidden' | 'visible') {
  Object.defineProperty(globalThis.document, 'visibilityState', {
    configurable: true,
    value: state
  })
}

function dispatchPairedTabWake() {
  setDocumentVisibility('visible')
  globalThis.document.dispatchEvent(new Event('visibilitychange'))
  window.dispatchEvent(new Event('focus'))
}

async function flushAsync() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

beforeEach(() => {
  const leftover = takeGatewaySurvivor()

  if (leftover) {
    try {
      leftover.gateway.close()
    } catch {
      // ignore
    }
  }

  closeSecondaryGateways()
  clearAllSessionStates()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $profiles.set([])
  $sessionTiles.set([])
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  RecordingWebSocket.pingFramesSent = 0
  connectionApplied = null
  clearNotifications()
  setDocumentVisibility('visible')
  ;(globalThis as { WebSocket: unknown }).WebSocket = RecordingWebSocket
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

  const survivor = takeGatewaySurvivor()

  if (survivor) {
    try {
      survivor.gateway.close()
    } catch {
      // ignore
    }
  }

  closeSecondaryGateways()
  clearAllSessionStates()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $profiles.set([])
  $sessionTiles.set([])
  setActiveSessionId(null)
  endGatewaySwitch()
  vi.restoreAllMocks()
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop

  if (originalVisibilityDescriptor) {
    Object.defineProperty(globalThis.document, 'visibilityState', originalVisibilityDescriptor)
  } else {
    delete (globalThis.document as unknown as Record<string, unknown>).visibilityState
  }
})

describe('useGatewayBoot tab-wake recovery', () => {
  it('coalesces paired visibilitychange + focus events into one gateway.ping across the 3s reprobe delay', async () => {
    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    act(() => {
      publishSessionState('rt-active-turn', {
        ...createClientSessionState(null),
        busy: true,
        storedSessionId: 's-active-turn'
      })
    })
    expect($workingSessionIds.get()).toContain('s-active-turn')

    FakeWebSocket.pingMode = 'silent'
    const originalSocket = FakeWebSocket.instances[0]

    act(() => dispatchPairedTabWake())
    await flushAsync()
    expect(RecordingWebSocket.pingFramesSent).toBe(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(LIVENESS_PROBE_TIMEOUT_MS + 100)
    })

    expect(originalSocket.readyState).toBe(FakeWebSocket.OPEN)
    expect(FakeWebSocket.instances).toHaveLength(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_000)
      dispatchPairedTabWake()
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(RecordingWebSocket.pingFramesSent).toBe(1)
    expect(originalSocket.readyState).toBe(FakeWebSocket.OPEN)

    FakeWebSocket.pingMode = 'pong'
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LIVENESS_REPROBE_DELAY_MS)
    })

    expect(RecordingWebSocket.pingFramesSent).toBe(2)
    expect(originalSocket.readyState).toBe(FakeWebSocket.OPEN)
    expect(FakeWebSocket.instances).toHaveLength(1)
  })

  it('closes and rebuilds an active-turn socket only after the spaced second probe also times out', async () => {
    render(<Harness />)
    await flushAsync()

    act(() => {
      publishSessionState('rt-dead-turn', {
        ...createClientSessionState(null),
        busy: true,
        storedSessionId: 's-dead-turn'
      })
    })

    FakeWebSocket.pingMode = 'silent'
    const originalSocket = FakeWebSocket.instances[0]

    act(() => dispatchPairedTabWake())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LIVENESS_PROBE_TIMEOUT_MS + 100)
    })

    expect(originalSocket.readyState).toBe(FakeWebSocket.OPEN)
    expect(RecordingWebSocket.pingFramesSent).toBe(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(LIVENESS_REPROBE_DELAY_MS + LIVENESS_PROBE_TIMEOUT_MS)
    })

    expect(RecordingWebSocket.pingFramesSent).toBe(2)
    expect(originalSocket.readyState).toBe(FakeWebSocket.CLOSED)

    FakeWebSocket.pingMode = 'pong'
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })

    expect(FakeWebSocket.instances.length).toBeGreaterThan(1)
    expect($gatewayState.get()).toBe('open')
  })

  it('fences a stale probe verdict so it cannot close a replacement socket or poison its failure streak', async () => {
    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    const stalePing = deferred<unknown>()
    const originalRequest = HermesGateway.prototype.request
    let pingCalls = 0

    vi.spyOn(HermesGateway.prototype, 'request').mockImplementation(function (
      this: HermesGateway,
      method: string,
      params?: Record<string, unknown>,
      timeoutMs?: number
    ) {
      if (method === 'gateway.ping') {
        pingCalls += 1

        if (pingCalls === 1) {
          return stalePing.promise
        }
      }

      return originalRequest.call(this, method, params, timeoutMs)
    })

    act(() => window.dispatchEvent(new Event('focus')))
    await flushAsync()
    expect(pingCalls).toBe(1)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })

    expect(FakeWebSocket.instances).toHaveLength(2)
    const replacementSocket = FakeWebSocket.instances[1]
    expect(replacementSocket.readyState).toBe(FakeWebSocket.OPEN)
    expect($gatewayState.get()).toBe('open')

    await act(async () => {
      stalePing.reject(new Error('Request gateway.ping timed out'))
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(replacementSocket.readyState).toBe(FakeWebSocket.OPEN)
    expect($gatewayState.get()).toBe('open')
    expect(FakeWebSocket.instances).toHaveLength(2)
  })

  it('retains one foreground wake nudge during reconnecting and runs it promptly on failure bypassing backoff', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const oauthConn = { ...primaryConn, authMode: 'oauth' as const }
    const desktop = fakeDesktop()
    const attempt1Mint = deferred<string>()
    let mintCalls = 0

    desktop.getConnection.mockResolvedValue(oauthConn)
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      if (mintCalls === 1) {
        return Promise.resolve(oauthConn.wsUrl)
      }

      if (mintCalls === 2) {
        return attempt1Mint.promise
      }

      return Promise.resolve(oauthConn.wsUrl)
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')
    expect(mintCalls).toBe(1)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(2)

    act(() => dispatchPairedTabWake())
    await flushAsync()
    expect(mintCalls).toBe(2)
    expect(FakeWebSocket.instances).toHaveLength(1)

    await act(async () => {
      attempt1Mint.reject(new Error('transient background failure'))
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(mintCalls).toBe(3)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect($gatewayState.get()).toBe('open')
  })

  it('drops a retained wake nudge when the in-flight reconnect succeeds or its route changes', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const desktop = fakeDesktop()
    const attempt1Mint = deferred<string>()
    let mintCalls = 0

    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      if (mintCalls === 1) {
        return Promise.resolve(primaryConn.wsUrl)
      }

      if (mintCalls === 2) {
        return attempt1Mint.promise
      }

      return Promise.resolve(primaryConn.wsUrl)
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(2)

    act(() => dispatchPairedTabWake())
    await flushAsync()

    await act(async () => {
      attempt1Mint.resolve(primaryConn.wsUrl)
      await vi.advanceTimersByTimeAsync(0)
    })
    expect($gatewayState.get()).toBe('open')
    expect(mintCalls).toBe(2)

    const oldRouteConn = {
      ...primaryConn,
      authMode: 'oauth' as const,
      registryScoped: true
    }

    const newRouteConn = {
      ...secondaryConn,
      authMode: 'oauth' as const,
      profile: 'default',
      registryScoped: true
    }

    const heldOldMint = deferred<string>()
    let applied = false
    let oldMints = 0

    const desktop2 = {
      ...fakeDesktop(),
      getConnection: vi.fn(async () => (applied ? newRouteConn : oldRouteConn)),
      getConnectionFor: vi.fn(async ({ connectionId }: { connectionId: string; profile: string }) =>
        connectionId === newRouteConn.connectionId ? newRouteConn : oldRouteConn
      ),
      getGatewayWsUrlFor: vi.fn(({ connectionId }: { connectionId: string; profile: string }) => {
        if (connectionId === newRouteConn.connectionId) {
          return Promise.resolve(newRouteConn.wsUrl)
        }

        oldMints += 1

        return oldMints === 1 ? Promise.resolve(oldRouteConn.wsUrl) : heldOldMint.promise
      })
    }

    cleanup()
    const survivor = takeGatewaySurvivor()
    survivor?.gateway.close()
    FakeWebSocket.instances = []
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop2

    render(<Harness />)
    await flushAsync()
    expect(FakeWebSocket.instances[0].url).toBe(oldRouteConn.wsUrl)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(oldMints).toBe(2)

    act(() => dispatchPairedTabWake())
    await flushAsync()

    applied = true
    act(() => connectionApplied?.())
    await flushAsync()
    expect(FakeWebSocket.instances.at(-1)?.url).toBe(newRouteConn.wsUrl)

    const newRouteMintsBeforeDrop = desktop2.getGatewayWsUrlFor.mock.calls.filter(
      ([args]) => args.connectionId === newRouteConn.connectionId
    ).length

    act(() => FakeWebSocket.instances.at(-1)!.drop())

    await act(async () => {
      heldOldMint.reject(new Error('old route failed'))
      await vi.advanceTimersByTimeAsync(0)
    })

    const newRouteMintsAtZeroMs = desktop2.getGatewayWsUrlFor.mock.calls.filter(
      ([args]) => args.connectionId === newRouteConn.connectionId
    ).length

    expect(newRouteMintsAtZeroMs).toBe(newRouteMintsBeforeDrop)
  })

  it('drops a retained wake nudge on primary reauth failure', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const desktop = fakeDesktop()
    const attempt1Mint = deferred<string>()
    let mintCalls = 0

    desktop.getConnection.mockResolvedValue({ ...primaryConn, authMode: 'oauth' })
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      return mintCalls === 1 ? Promise.resolve(primaryConn.wsUrl) : attempt1Mint.promise
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(2)

    act(() => dispatchPairedTabWake())
    await flushAsync()

    await act(async () => {
      attempt1Mint.reject(Object.assign(new Error('Sign in again'), { needsOauthLogin: true }))
      await vi.advanceTimersByTimeAsync(0)
    })

    expect($desktopBoot.get().error).toContain('session has expired')
    expect(mintCalls).toBe(2)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })
    expect(mintCalls).toBe(2)
  })

  it('runs post-reconnect refreshHermesConfig and refreshSessions in parallel with independent error isolation', async () => {
    const heldConfigRefresh = deferred<void>()
    let configCalls = 0
    let sessionCalls = 0

    const refreshHermesConfig = vi.fn(async () => {
      configCalls += 1

      if (configCalls === 2) {
        await heldConfigRefresh.promise
      }
    })

    const refreshSessions = vi.fn(async () => {
      sessionCalls += 1

      if (sessionCalls === 2) {
        throw new Error('transient sessions refresh error')
      }
    })

    render(<Harness refreshHermesConfig={refreshHermesConfig} refreshSessions={refreshSessions} />)
    await flushAsync()
    expect(configCalls).toBe(1)
    expect(sessionCalls).toBe(1)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })

    expect($gatewayState.get()).toBe('open')
    expect(configCalls).toBe(2)
    expect(sessionCalls).toBe(2)

    await act(async () => {
      heldConfigRefresh.reject(new Error('transient config refresh error'))
      await vi.advanceTimersByTimeAsync(0)
    })

    expect($gatewayState.get()).toBe('open')
    expect($desktopBoot.get().error).toBeNull()
  })

  it('does not poison a replacement socket failure streak when a stale probe rejects while a turn is active', async () => {
    render(<Harness />)
    await flushAsync()

    const stalePing = deferred<unknown>()
    const originalRequest = HermesGateway.prototype.request
    let pingCalls = 0

    vi.spyOn(HermesGateway.prototype, 'request').mockImplementation(function (
      this: HermesGateway,
      method: string,
      params?: Record<string, unknown>,
      timeoutMs?: number
    ) {
      if (method === 'gateway.ping') {
        pingCalls += 1

        if (pingCalls === 1) {
          return stalePing.promise
        }
      }

      return originalRequest.call(this, method, params, timeoutMs)
    })

    act(() => window.dispatchEvent(new Event('focus')))
    await flushAsync()
    expect(pingCalls).toBe(1)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })

    const replacementSocket = FakeWebSocket.instances[1]
    expect(replacementSocket.readyState).toBe(FakeWebSocket.OPEN)

    act(() => {
      publishSessionState('rt-replacement-turn', {
        ...createClientSessionState(null),
        busy: true,
        storedSessionId: 's-replacement-turn'
      })
    })

    await act(async () => {
      stalePing.reject(new Error('Request gateway.ping timed out'))
      await vi.advanceTimersByTimeAsync(0)
    })

    FakeWebSocket.pingMode = 'silent'
    act(() => window.dispatchEvent(new Event('focus')))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LIVENESS_PROBE_TIMEOUT_MS + 100)
    })

    expect(replacementSocket.readyState).toBe(FakeWebSocket.OPEN)
  })

  it('fences a stale probe verdict across a route change (softSwitch) and on restart-followthrough', async () => {
    const newRouteConn = { ...secondaryConn, profile: 'default' }
    let switched = false
    const desktop = fakeDesktop()
    desktop.getConnection.mockImplementation(async () => (switched ? newRouteConn : primaryConn))
    desktop.getGatewayWsUrl.mockImplementation(async () => (switched ? newRouteConn.wsUrl : primaryConn.wsUrl))
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()
    expect(FakeWebSocket.instances[0].url).toBe(primaryConn.wsUrl)

    const stalePing = deferred<unknown>()
    const originalRequest = HermesGateway.prototype.request
    let pingCalls = 0

    vi.spyOn(HermesGateway.prototype, 'request').mockImplementation(function (
      this: HermesGateway,
      method: string,
      params?: Record<string, unknown>,
      timeoutMs?: number
    ) {
      if (method === 'gateway.ping') {
        pingCalls += 1

        if (pingCalls === 1) {
          return stalePing.promise
        }
      }

      return originalRequest.call(this, method, params, timeoutMs)
    })

    let restartRecovery!: Promise<void>
    act(() => {
      restartRecovery = reconnectGateway({ source: 'restart-followthrough' })
    })
    await flushAsync()
    expect(pingCalls).toBe(1)

    switched = true
    act(() => connectionApplied?.())
    await flushAsync()
    await flushAsync()

    const switchedSocket = FakeWebSocket.instances.at(-1)!
    expect(switchedSocket.url).toBe(newRouteConn.wsUrl)
    expect(switchedSocket.readyState).toBe(FakeWebSocket.OPEN)

    await act(async () => {
      stalePing.reject(new Error('old route ping timed out'))
      await vi.advanceTimersByTimeAsync(0)
      await restartRecovery
    })

    expect(switchedSocket.readyState).toBe(FakeWebSocket.OPEN)
    expect(FakeWebSocket.instances.at(-1)).toBe(switchedSocket)
  })

  it('runs at most one prompt retry for multiple wake events during reconnecting and falls back to backoff', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const oauthConn = { ...primaryConn, authMode: 'oauth' as const }
    const desktop = fakeDesktop()
    const attempt1Mint = deferred<string>()
    const attempt2Mint = deferred<string>()
    let mintCalls = 0

    desktop.getConnection.mockResolvedValue(oauthConn)
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      if (mintCalls === 1) {
        return Promise.resolve(oauthConn.wsUrl)
      }

      if (mintCalls === 2) {
        return attempt1Mint.promise
      }

      if (mintCalls === 3) {
        return attempt2Mint.promise
      }

      return Promise.resolve(oauthConn.wsUrl)
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(2)

    act(() => {
      dispatchPairedTabWake()
      dispatchPairedTabWake()
    })
    await flushAsync()
    expect(mintCalls).toBe(2)

    await act(async () => {
      attempt1Mint.reject(new Error('attempt 1 failed'))
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(mintCalls).toBe(3)

    await act(async () => {
      attempt2Mint.reject(new Error('attempt 2 failed'))
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(mintCalls).toBe(3)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(4)
    expect($gatewayState.get()).toBe('open')
  })

  it('does not double-dial when paired visibilitychange + focus fire while disconnected and idle', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const oauthConn = { ...primaryConn, authMode: 'oauth' as const }
    const desktop = fakeDesktop()
    const wakeAttemptMint = deferred<string>()
    let mintCalls = 0

    desktop.getConnection.mockResolvedValue(oauthConn)
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      if (mintCalls === 1) {
        return Promise.resolve(oauthConn.wsUrl)
      }

      if (mintCalls === 2) {
        return wakeAttemptMint.promise
      }

      return Promise.resolve(oauthConn.wsUrl)
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()

    act(() => FakeWebSocket.instances[0].drop())
    expect(mintCalls).toBe(1)

    act(() => dispatchPairedTabWake())
    await flushAsync()
    expect(mintCalls).toBe(2)

    await act(async () => {
      wakeAttemptMint.reject(new Error('still offline'))
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(mintCalls).toBe(2)
    expect($gatewayState.get()).not.toBe('open')
  })

  it('keeps manual reconnect refreshes inside the active-route guard when the user switched routes', async () => {
    const desktop = fakeDesktop()
    const revalidated = deferred<{ ok: boolean; rebuilt: boolean }>()
    let configCalls = 0
    let sessionCalls = 0

    const refreshHermesConfig = vi.fn(async () => {
      configCalls += 1
    })

    const refreshSessions = vi.fn(async () => {
      sessionCalls += 1
    })

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness refreshHermesConfig={refreshHermesConfig} refreshSessions={refreshSessions} />)
    await flushAsync()
    expect(configCalls).toBe(1)
    expect(sessionCalls).toBe(1)

    desktop.revalidateConnection.mockReturnValueOnce(revalidated.promise)

    let manualReconnect!: Promise<void>
    let openingSecondary!: Promise<boolean>
    await act(async () => {
      manualReconnect = reconnectGateway()
      await vi.advanceTimersByTimeAsync(0)
      openingSecondary = ensureGatewayForAgent('coder-remote', 'coder')
      await vi.advanceTimersByTimeAsync(0)
      await openingSecondary
      revalidated.resolve({ ok: true, rebuilt: false })
      await vi.advanceTimersByTimeAsync(0)
      await manualReconnect
    })

    expect(configCalls).toBe(1)
    expect(sessionCalls).toBe(1)
  })

  it('coalesces concurrent useGatewayRequest recoveries and paired tab wakes behind one primary ticket mint', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const oauthConn = { ...primaryConn, authMode: 'oauth' as const }
    const desktop = fakeDesktop()
    const attempt1Mint = deferred<string>()
    const heldConfigRefresh = deferred<void>()
    let mintCalls = 0
    let configCalls = 0
    let sessionCalls = 0

    desktop.getConnection.mockResolvedValue(oauthConn)
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      if (mintCalls === 1) {
        return Promise.resolve(oauthConn.wsUrl)
      }

      if (mintCalls === 2) {
        return attempt1Mint.promise
      }

      return Promise.resolve(oauthConn.wsUrl)
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    const refreshHermesConfig = vi.fn(async () => {
      configCalls += 1

      if (configCalls === 2) {
        await heldConfigRefresh.promise
      }
    })

    const refreshSessions = vi.fn(async () => {
      sessionCalls += 1
    })

    let requestA!: ReturnType<typeof useGatewayRequest>['requestGateway']
    let requestB!: ReturnType<typeof useGatewayRequest>['requestGateway']

    function RequesterA() {
      requestA = useGatewayRequest().requestGateway

      return null
    }

    function RequesterB() {
      requestB = useGatewayRequest().requestGateway

      return null
    }

    render(
      <>
        <Harness refreshHermesConfig={refreshHermesConfig} refreshSessions={refreshSessions} />
        <RequesterA />
        <RequesterB />
      </>
    )
    await flushAsync()
    expect($gatewayState.get()).toBe('open')
    expect(mintCalls).toBe(1)

    const originalRequest = HermesGateway.prototype.request
    const inFlightA = deferred<unknown>()
    const inFlightB = deferred<unknown>()

    vi.spyOn(HermesGateway.prototype, 'request').mockImplementation(function (
      this: HermesGateway,
      method: string,
      params?: Record<string, unknown>,
      timeoutMs?: number
    ) {
      if (method === 'session.active_list') {
        return inFlightA.promise
      }

      if (method === 'pet.info') {
        return inFlightB.promise
      }

      return originalRequest.call(this, method, params, timeoutMs)
    })

    const callA = requestA('session.active_list').catch(err => err)
    const callB = requestB('pet.info').catch(err => err)

    act(() => {
      FakeWebSocket.instances[0].drop()
      inFlightA.reject(new Error('Hermes gateway connection closed'))
      inFlightB.reject(new Error('Hermes gateway connection closed'))
    })
    await flushAsync()

    expect(mintCalls).toBe(2)

    act(() => dispatchPairedTabWake())
    await flushAsync()
    expect(mintCalls).toBe(2)
    expect(FakeWebSocket.instances).toHaveLength(1)

    await act(async () => {
      attempt1Mint.reject(new Error('simulated background wake failure'))
      await vi.advanceTimersByTimeAsync(0)
    })

    await expect(callA).resolves.toBeInstanceOf(Error)
    await expect(callB).resolves.toBeInstanceOf(Error)
    expect(mintCalls).toBe(3)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect($gatewayState.get()).toBe('open')
    expect(configCalls).toBe(2)
    expect(sessionCalls).toBe(2)

    await act(async () => {
      heldConfigRefresh.resolve()
      await vi.advanceTimersByTimeAsync(0)
    })
  })

  it('joins an active boot reconnect from multiple useGatewayRequest callers without blocking on post-reconnect refreshes', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const oauthConn = { ...primaryConn, authMode: 'oauth' as const }
    const desktop = fakeDesktop()
    const attempt1Mint = deferred<string>()
    const heldConfigRefresh = deferred<void>()
    let mintCalls = 0
    let configCalls = 0

    desktop.getConnection.mockResolvedValue(oauthConn)
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      if (mintCalls === 1) {
        return Promise.resolve(oauthConn.wsUrl)
      }

      if (mintCalls === 2) {
        return attempt1Mint.promise
      }

      return Promise.resolve(oauthConn.wsUrl)
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    const refreshHermesConfig = vi.fn(async () => {
      configCalls += 1

      if (configCalls === 2) {
        await heldConfigRefresh.promise
      }
    })

    let requestA!: ReturnType<typeof useGatewayRequest>['requestGateway']
    let requestB!: ReturnType<typeof useGatewayRequest>['requestGateway']

    function RequesterA() {
      requestA = useGatewayRequest().requestGateway

      return null
    }

    function RequesterB() {
      requestB = useGatewayRequest().requestGateway

      return null
    }

    render(
      <>
        <Harness refreshHermesConfig={refreshHermesConfig} />
        <RequesterA />
        <RequesterB />
      </>
    )
    await flushAsync()
    expect(mintCalls).toBe(1)

    const originalRequest = HermesGateway.prototype.request

    vi.spyOn(HermesGateway.prototype, 'request').mockImplementation(function (
      this: HermesGateway,
      method: string,
      params?: Record<string, unknown>,
      timeoutMs?: number
    ) {
      if ((method === 'session.active_list' || method === 'pet.info') && this.connectionState === 'open') {
        return Promise.resolve({ ok: method })
      }

      return originalRequest.call(this, method, params, timeoutMs)
    })

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(2)

    const callA = requestA('session.active_list')
    const callB = requestB('pet.info')
    await flushAsync()
    expect(mintCalls).toBe(2)

    await act(async () => {
      attempt1Mint.resolve(oauthConn.wsUrl)
      await vi.advanceTimersByTimeAsync(0)
    })

    await expect(callA).resolves.toEqual({ ok: 'session.active_list' })
    await expect(callB).resolves.toEqual({ ok: 'pet.info' })
    expect(mintCalls).toBe(2)
    expect(configCalls).toBe(2)

    await act(async () => {
      heldConfigRefresh.resolve()
      await vi.advanceTimersByTimeAsync(0)
    })
  })

  it('surfaces primary reauth failure to joined useGatewayRequest callers without minting again', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)

    const oauthConn = { ...primaryConn, authMode: 'oauth' as const }
    const desktop = fakeDesktop()
    const attempt1Mint = deferred<string>()
    let mintCalls = 0

    desktop.getConnection.mockResolvedValue(oauthConn)
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      return mintCalls === 1 ? Promise.resolve(oauthConn.wsUrl) : attempt1Mint.promise
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    let requestA!: ReturnType<typeof useGatewayRequest>['requestGateway']

    function RequesterA() {
      requestA = useGatewayRequest().requestGateway

      return null
    }

    render(
      <>
        <Harness />
        <RequesterA />
      </>
    )
    await flushAsync()
    expect(mintCalls).toBe(1)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(2)

    const callA = requestA('session.active_list').catch(err => err)
    await flushAsync()
    expect(mintCalls).toBe(2)

    const reauthErr = Object.assign(new Error('Sign in again'), { needsOauthLogin: true })

    await act(async () => {
      attempt1Mint.reject(reauthErr)
      await vi.advanceTimersByTimeAsync(0)
    })

    const firstError = await callA
    expect(isGatewayReauthRequired(firstError)).toBe(true)
    expect((firstError as Error).message).toContain('session has expired')
    expect(mintCalls).toBe(2)

    const callAfterReauth = requestA('session.active_list').catch(err => err)
    await flushAsync()
    const secondError = await callAfterReauth
    expect(isGatewayReauthRequired(secondError)).toBe(true)
    expect((secondError as Error).message).toContain('session has expired')
    expect(mintCalls).toBe(2)
  })
})
