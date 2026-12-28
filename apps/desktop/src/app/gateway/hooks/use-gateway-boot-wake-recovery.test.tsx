import { LIVENESS_PROBE_TIMEOUT_MS, LIVENESS_REPROBE_DELAY_MS } from '@hermes/shared'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $desktopBoot } from '@/store/boot'
import { activeGateway, closeSecondaryGateways, ensureGatewayForAgent, ensureGatewayForProfile } from '@/store/gateway'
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

// These sockets die while the gateway itself is fine: it answers a fresh connection.
vi.mock(import('@/api/fresh-gateway-answer'), () => ({ freshGatewayAnswer: async () => true }))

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
    revalidateConnection: vi.fn(async (_options?: { force?: boolean }) => ({ ok: true, rebuilt: false })),
    gatewayConnected: vi.fn(),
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

  it('keeps the socket of an idle window and its pending request when a busy gateway answers late (#175102)', async () => {
    render(<Harness />)
    await flushAsync()
    const socket = FakeWebSocket.instances[0]
    const settled = vi.fn()

    // The branch's own resume is still being answered, and no turn is running.
    void activeGateway()!.request('session.resume', {}, 60_000).then(settled, settled)
    FakeWebSocket.pingMode = 'silent'
    act(() => dispatchPairedTabWake())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LIVENESS_PROBE_TIMEOUT_MS + 100)
    })
    FakeWebSocket.pingMode = 'pong'
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LIVENESS_REPROBE_DELAY_MS + LIVENESS_PROBE_TIMEOUT_MS)
    })

    expect(socket.readyState).toBe(FakeWebSocket.OPEN)
    expect(settled).not.toHaveBeenCalled()
    expect(FakeWebSocket.instances).toHaveLength(1)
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

  // A Cloud machine as the primary whose pass this Nous login is refused (Desktop main's structured
  // IPC rejection): one prompt, and no automatic redial at all (backoff, focus, tab wake) until the
  // user's own open, which tries exactly once.
  it("parks a Cloud primary's refused Nous login until the user's own open", async () => {
    vi.spyOn(Math, 'random').mockReturnValue(1)
    const { cloudSignInIpcSentinel, unwrapCloudSignInIpc } = await import('@hermes/shared')
    const { $notifications } = await import('@/store/notifications')
    const { listenForCloudSignIn } = await import('@/lib/cloud-signin')
    const stopListening = listenForCloudSignIn(() => undefined)

    const refusal = () => {
      try {
        unwrapCloudSignInIpc(
          cloudSignInIpcSentinel({ connectionId: 'primary-vps', detail: 'x', reason: 'insufficient_scope' })
        )
      } catch (error) {
        return error
      }
    }

    const desktop = fakeDesktop()
    let mintCalls = 0

    desktop.getConnection.mockResolvedValue({ ...primaryConn, authMode: 'oauth' })
    desktop.getGatewayWsUrl.mockImplementation(() => {
      mintCalls += 1

      return mintCalls === 1 ? Promise.resolve(primaryConn.wsUrl) : Promise.reject(refusal())
    })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(mintCalls).toBe(2)

    for (let round = 0; round < 3; round += 1) {
      act(() => dispatchPairedTabWake())
      await act(async () => {
        await vi.advanceTimersByTimeAsync(15_000)
      })
    }

    expect(mintCalls).toBe(2)
    expect($notifications.get().filter(n => n.id === 'cloud-signin:primary-vps')).toHaveLength(1)

    await act(async () => {
      void reconnectGateway().catch(() => undefined)
      await vi.advanceTimersByTimeAsync(350)
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })
    expect(mintCalls).toBe(3)
    stopListening()
  })

  // A Cloud machine as the primary, asleep or still cold-starting at app start: it is available, so
  // the start never fails or blocks on it ("Hermes couldn't start", the connecting overlay) and
  // never redials it by itself; the user's own reconnect is the wake.
  it('renders the shell for a Cloud primary that cannot be reached at app start', async () => {
    const { $connectionsRegistry } = await import('@/store/connection-registry-state')
    $connectionsRegistry.set({
      connections: [
        { cloudAccountId: 'a', cloudMachineId: 'm', id: 'primary-vps', kind: 'remote', label: 'Night owl' }
      ],
      primary: 'primary-vps'
    } as never)
    const desktop = fakeDesktop()
    desktop.getConnection.mockRejectedValue(
      new Error('Could not reach the remote Hermes gateway while refreshing its WebSocket ticket. Try reconnecting.')
    )
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000)
    })

    expect($desktopBoot.get().error).toBeNull()
    expect($desktopBoot.get().running).toBe(false)
    expect(desktop.getConnection).toHaveBeenCalledTimes(1)
    expect(desktop.gatewayConnected).not.toHaveBeenCalled()

    desktop.getConnection.mockResolvedValue({ ...primaryConn, authMode: 'oauth' })
    await act(async () => {
      void reconnectGateway().catch(() => undefined)
      await vi.advanceTimersByTimeAsync(1_000)
    })
    expect($gatewayState.get()).toBe('open')
    expect(desktop.gatewayConnected).toHaveBeenCalled()
    $connectionsRegistry.set(null)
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

  it('drops a queued forced retry for the outgoing primary once a switch applies', async () => {
    const switchedConn = { ...secondaryConn, profile: 'default' }
    let switched = false
    const desktop = fakeDesktop()
    desktop.getConnection.mockImplementation(async () => (switched ? switchedConn : primaryConn))
    desktop.getGatewayWsUrl.mockImplementation(async () => (switched ? switchedConn.wsUrl : primaryConn.wsUrl))
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    // The outgoing primary's reconnect is stuck on its connection lookup.
    const lookup = deferred<typeof primaryConn>()
    desktop.getConnection.mockReturnValueOnce(lookup.promise)

    let interrupted!: Promise<void>
    act(() => {
      interrupted = reconnectGateway()
    })
    await flushAsync()

    let queued!: Promise<void>
    act(() => {
      queued = reconnectGateway({ forceRevalidate: true })
    })
    await flushAsync()

    // Settings → Gateway commits a new primary machine. The client object is
    // reused across that switch, so only the primary generation separates them.
    switched = true
    act(() => connectionApplied?.())
    await flushAsync()
    await flushAsync()

    const switchedSocket = FakeWebSocket.instances.at(-1)!
    expect(switchedSocket.url).toBe(switchedConn.wsUrl)
    expect(switchedSocket.readyState).toBe(FakeWebSocket.OPEN)
    const forcedRevalidations = desktop.revalidateConnection.mock.calls.filter(([options]) => options?.force).length

    await act(async () => {
      lookup.resolve(primaryConn)
      await vi.advanceTimersByTimeAsync(0)
      await interrupted
      await queued
    })

    expect(desktop.revalidateConnection.mock.calls.filter(([options]) => options?.force).length).toBe(forcedRevalidations)
    expect(switchedSocket.readyState).toBe(FakeWebSocket.OPEN)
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

  it('redials when the secondary is re-picked during forced recovery', async () => {
    const desktop = fakeDesktop()
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()

    await act(async () => {
      const selected = ensureGatewayForAgent(secondaryConn.connectionId, secondaryConn.profile)
      await vi.advanceTimersByTimeAsync(0)
      expect(await selected).toBe(true)
    })
    const coderSocket = FakeWebSocket.instances.at(-1)!
    expect(coderSocket.url).toBe(secondaryConn.wsUrl)
    expect(coderSocket.readyState).toBe(FakeWebSocket.OPEN)

    const revalidated = deferred<{ ok: boolean; rebuilt: boolean }>()
    desktop.revalidateConnection.mockReturnValueOnce(revalidated.promise)

    let reconnect!: Promise<void>
    await act(async () => {
      reconnect = reconnectGateway({ forceRevalidate: true })
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(desktop.revalidateConnection).toHaveBeenCalledTimes(1)

    // Re-picking the route already serving bumps the activation epoch but moves
    // no socket: it is still the route to redial once the revalidation lands.
    await act(async () => {
      const reselected = ensureGatewayForAgent(secondaryConn.connectionId, secondaryConn.profile)
      await vi.advanceTimersByTimeAsync(0)
      expect(await reselected).toBe(true)
    })

    await act(async () => {
      revalidated.resolve({ ok: true, rebuilt: true })
      await vi.advanceTimersByTimeAsync(0)
      await reconnect
    })

    expect(coderSocket.readyState).toBe(FakeWebSocket.CLOSED)
    const redialed = FakeWebSocket.instances.at(-1)!
    expect(redialed).not.toBe(coderSocket)
    expect(redialed.url).toBe(secondaryConn.wsUrl)
    expect(redialed.readyState).toBe(FakeWebSocket.OPEN)
  })

  it.each([false, true])('isolates a returned secondary from its old recovery (retry: %s)', async retry => {
    const desktop = fakeDesktop()
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()

    const coderSockets = () => FakeWebSocket.instances.filter(socket => socket.url === secondaryConn.wsUrl)
    const selectCoder = async () => {
      await act(async () => {
        const selected = ensureGatewayForAgent(secondaryConn.connectionId, secondaryConn.profile)
        await vi.advanceTimersByTimeAsync(0)
        expect(await selected).toBe(true)
      })
    }

    await selectCoder()
    expect(coderSockets()).toHaveLength(1)

    const revalidated = deferred<{ ok: boolean; rebuilt: boolean }>()
    desktop.revalidateConnection.mockReturnValueOnce(revalidated.promise)

    let interrupted!: Promise<void>
    await act(async () => {
      interrupted = reconnectGateway({ forceRevalidate: true })
      await vi.advanceTimersByTimeAsync(0)
    })

    // Leaving the secondary cancels the recovery it started, even though its
    // client is retained and comes back unchanged.
    await act(async () => {
      await ensureGatewayForProfile('default')
      await vi.advanceTimersByTimeAsync(0)
    })
    await selectCoder()

    let retried: Promise<void> = Promise.resolve()
    if (retry) {
      await act(async () => {
        retried = reconnectGateway({ forceRevalidate: true })
        await vi.advanceTimersByTimeAsync(0)
      })
    }

    await act(async () => {
      revalidated.resolve({ ok: true, rebuilt: true })
      await vi.advanceTimersByTimeAsync(0)
      await interrupted
      await retried
    })

    expect(coderSockets()).toHaveLength(retry ? 2 : 1)
    expect(coderSockets().at(-1)?.readyState).toBe(FakeWebSocket.OPEN)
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

  it.each(['queued', 'revalidating'] as const)('keeps a %s auth retry off the newly selected socket', async stage => {
    const desktop = fakeDesktop()
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()

    const select = async (id: string, profile: string) => {
      const selected = ensureGatewayForAgent(id, profile)
      await vi.advanceTimersByTimeAsync(0)
      expect(await selected).toBe(true)
    }
    const primary = FakeWebSocket.instances[0]
    const held = deferred<{ ok: boolean; rebuilt: boolean }>()
    await act(async () => {
      if (stage === 'revalidating') {
        await select(secondaryConn.connectionId, secondaryConn.profile)
      }

      desktop.revalidateConnection.mockReturnValueOnce(held.promise)
      const first = reconnectGateway(stage === 'queued' ? undefined : { forceRevalidate: true })
      await vi.advanceTimersByTimeAsync(0)
      const queued = stage === 'queued' ? reconnectGateway({ forceRevalidate: true }) : first
      // Switch machines while the first recovery is still waiting on revalidation.
      await (stage === 'queued'
        ? select(secondaryConn.connectionId, secondaryConn.profile)
        : select(primaryConn.connectionId, primaryConn.profile))
      const foreground = stage === 'queued' ? FakeWebSocket.instances.at(-1)! : primary
      expect(foreground.readyState).toBe(FakeWebSocket.OPEN)
      held.resolve({ ok: true, rebuilt: true })
      await vi.advanceTimersByTimeAsync(10)
      await Promise.all([first, queued])
      expect(foreground.readyState).toBe(FakeWebSocket.OPEN)
    })
  })

  it('joins an in-flight reconnect instead of resolving while revalidation is still pending', async () => {
    const desktop = fakeDesktop()
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    const held = deferred<{ ok: boolean; rebuilt: boolean }>()
    desktop.revalidateConnection.mockReturnValueOnce(held.promise)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(desktop.revalidateConnection).toHaveBeenCalledTimes(1)

    let completed = false
    let joined!: Promise<void>
    await act(async () => {
      joined = reconnectGateway().then(() => {
        completed = true
      })
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(completed).toBe(false)
    expect($gatewayState.get()).not.toBe('open')

    await act(async () => {
      held.resolve({ ok: true, rebuilt: false })
      await vi.advanceTimersByTimeAsync(0)
      await joined
    })
    expect(completed).toBe(true)
    expect($gatewayState.get()).toBe('open')
  })

  it('never closes a newly activated socket when the previous route’s forced revalidation lands late', async () => {
    const scoutConn = {
      ...secondaryConn,
      connectionId: 'scout-remote',
      profile: 'scout',
      wsUrl: 'wss://scout.example.com/api/ws?token=s'
    }
    const scoutWsUrl = deferred<string>()
    const desktop = fakeDesktop()
    desktop.getConnectionFor.mockImplementation(async (request?: { profile?: string }) =>
      request?.profile === 'scout' ? scoutConn : secondaryConn
    )
    desktop.getGatewayWsUrlFor.mockImplementation(async (request?: { profile?: string }) =>
      request?.profile === 'scout' ? scoutWsUrl.promise : secondaryConn.wsUrl
    )
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

    render(<Harness />)
    await flushAsync()

    await act(async () => {
      const selected = ensureGatewayForAgent(secondaryConn.connectionId, secondaryConn.profile)
      await vi.advanceTimersByTimeAsync(0)
      expect(await selected).toBe(true)
    })
    const coderSocket = FakeWebSocket.instances.at(-1)!
    expect(coderSocket.url).toBe(secondaryConn.wsUrl)
    expect(coderSocket.readyState).toBe(FakeWebSocket.OPEN)

    // Picking the scout agent moves the activation epoch NOW; the active socket
    // only follows when that dial finishes.
    let switching!: Promise<boolean>
    await act(async () => {
      switching = ensureGatewayForAgent(scoutConn.connectionId, scoutConn.profile)
      await vi.advanceTimersByTimeAsync(0)
    })

    const revalidated = deferred<{ ok: boolean; rebuilt: boolean }>()
    desktop.revalidateConnection.mockReturnValue(revalidated.promise)
    let reconnect!: Promise<void>
    await act(async () => {
      reconnect = reconnectGateway({ forceRevalidate: true }).catch(() => undefined)
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(desktop.revalidateConnection).toHaveBeenCalled()

    // The switch lands while the previous route's revalidation is still pending.
    await act(async () => {
      scoutWsUrl.resolve(scoutConn.wsUrl)
      await vi.advanceTimersByTimeAsync(0)
      await switching
    })
    const scoutSocket = FakeWebSocket.instances.at(-1)!
    expect(scoutSocket.url).toBe(scoutConn.wsUrl)
    expect(scoutSocket.readyState).toBe(FakeWebSocket.OPEN)

    await act(async () => {
      revalidated.resolve({ ok: true, rebuilt: true })
      await vi.advanceTimersByTimeAsync(0)
      await reconnect
    })

    expect(scoutSocket.readyState).toBe(FakeWebSocket.OPEN)
  })

  it('recovers a token-rotated remote descriptor on cron auth recovery and stops before cron refresh when sign-in is required', async () => {
    const { recoverCronAuth, refreshCronJobs } = await import('@/app/cron/cron-actions')
    const { isAuthRejection } = await import('@/lib/auth-rejection')

    let cached = { ...primaryConn }
    let rotated = false
    let resets = 0
    const desktop = {
      ...fakeDesktop(),
      api: async (req: { path: string }) => {
        if (req.path === '/api/status') {
          return { ok: true }
        }

        if (rotated && cached.token === primaryConn.token) {
          throw Object.assign(new Error('401: {"detail":"Unauthorized"}'), { statusCode: 401 })
        }

        return [{ id: 'daily' }]
      },
      getConnection: vi.fn(async () => cached)
    }
    desktop.revalidateConnection.mockImplementation(async (opts?: { force?: boolean }) => {
      if (opts?.force) {
        resets += 1
        cached = {
          ...cached,
          token: 'replacement',
          wsUrl: 'wss://vps.example.com/api/ws?token=replacement'
        }

        return { ok: true, rebuilt: true }
      }

      // Non-forced revalidation probes public /api/status, which stays 200 after token rotation.
      await desktop.api({ path: '/api/status' })

      return { ok: true, rebuilt: false }
    })

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()

    rotated = true
    const before = await refreshCronJobs('default')
    expect(isAuthRejection(before.refreshError)).toBe(true)

    // Plain reconnect without force keeps the stale token when /api/status stays 200;
    // recoverCronAuth() requests forced revalidation so the rotated descriptor is reset.
    let ready = false
    await act(async () => {
      const recovery = recoverCronAuth()
      await vi.advanceTimersByTimeAsync(0)
      ready = await recovery
    })
    expect(ready).toBe(true)
    expect(resets).toBe(1)
    expect(desktop.revalidateConnection).toHaveBeenLastCalledWith({
      connectionId: primaryConn.connectionId,
      force: true,
      primary: true
    })

    const after = await refreshCronJobs('default')
    expect(after.refreshError).toBeNull()
    expect(after.jobs).toEqual([{ id: 'daily' }])

    // When an OAuth remote requires interactive sign-in, recoverCronAuth surfaces sign-in and returns false.
    cached = { ...cached, authMode: 'oauth' }
    desktop.getGatewayWsUrl.mockRejectedValueOnce(
      Object.assign(new Error('Sign in again'), { needsOauthLogin: true })
    )
    let oauthReady = true
    await act(async () => {
      const recovery = recoverCronAuth()
      await vi.advanceTimersByTimeAsync(0)
      oauthReady = await recovery
    })
    expect(oauthReady).toBe(false)
    expect($desktopBoot.get().error).toContain('session has expired')
  })
})
