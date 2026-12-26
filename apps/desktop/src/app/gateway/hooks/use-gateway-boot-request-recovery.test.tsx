import { GatewayReauthRequiredError, isGatewayReauthRequired } from '@hermes/shared'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/hermes'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import { $desktopBoot, $webappSignedOut } from '@/store/boot'
import { $gateway, closeSecondaryGateways, setPrimaryGateway } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { endGatewaySwitch } from '@/store/gateway-switch'
import { clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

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

const oauthConn = {
  authMode: 'oauth' as const,
  baseUrl: 'https://vps.example.com',
  connectionId: 'primary-vps',
  mode: 'remote' as const,
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

const originalWebSocket = globalThis.WebSocket
const originalVisibilityDescriptor = Object.getOwnPropertyDescriptor(globalThis.document, 'visibilityState')

function dispatchPairedTabWake() {
  Object.defineProperty(globalThis.document, 'visibilityState', {
    configurable: true,
    value: 'visible'
  })
  globalThis.document.dispatchEvent(new Event('visibilitychange'))
  window.dispatchEvent(new Event('focus'))
}

async function flushAsync() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

interface MountFixtureOptions {
  onMint?: (callNumber: number) => Promise<string>
  refreshHermesConfig?: (force?: boolean, shouldPublish?: () => boolean) => Promise<void>
  refreshSessions?: (shouldPublish?: () => boolean) => Promise<void>
}

function mountBootWithRequesters(options: MountFixtureOptions = {}) {
  let mintCalls = 0

  let onConnectionAppliedCallback: (() => void) | null = null

  const desktop = {
    getConnection: vi.fn(async () => oauthConn),
    getGatewayWsUrl: vi.fn(() => {
      mintCalls += 1

      return options.onMint ? options.onMint(mintCalls) : Promise.resolve(oauthConn.wsUrl)
    }),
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
      onConnectionAppliedCallback = callback

      return () => {
        onConnectionAppliedCallback = null
      }
    }),
    onPowerResume: vi.fn(() => () => undefined),
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
    onWindowStateChanged: vi.fn(() => () => undefined),
    profile: { get: vi.fn(async () => ({ profile: 'default' })) }
  }

  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

  let requestA!: ReturnType<typeof useGatewayRequest>['requestGateway']
  let requestB!: ReturnType<typeof useGatewayRequest>['requestGateway']

  function BootHarness() {
    useGatewayBoot({
      beforeConnectionSwitch: () => undefined,
      handleGatewayEvent: () => undefined,
      handleServerRequest: () => false,
      onConnectionReady: () => undefined,
      onGatewayReady: () => undefined,
      refreshHermesConfig: options.refreshHermesConfig ?? (async () => undefined),
      refreshSessions: options.refreshSessions ?? (async () => undefined)
    })

    return null
  }

  function Requester({ onReady }: { onReady: (fn: ReturnType<typeof useGatewayRequest>['requestGateway']) => void }) {
    onReady(useGatewayRequest().requestGateway)

    return null
  }

  render(
    <>
      <BootHarness />
      <Requester
        onReady={fn => {
          requestA = fn
        }}
      />
      <Requester
        onReady={fn => {
          requestB = fn
        }}
      />
    </>
  )

  return {
    desktop,
    emitConnectionApplied: () => onConnectionAppliedCallback?.(),
    getMintCalls: () => mintCalls,
    requestA: (...args: Parameters<typeof requestA>) => requestA(...args),
    requestB: (...args: Parameters<typeof requestB>) => requestB(...args)
  }
}

function resetGatewayFixtureState() {
  const survivor = takeGatewaySurvivor()

  if (survivor) {
    try {
      survivor.gateway.close()
    } catch {
      // ignore
    }
  }

  closeSecondaryGateways()
  setPrimaryGateway(null)
  $gateway.set(null)
  endGatewaySwitch()
  clearNotifications()
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(Math, 'random').mockReturnValue(1)
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket
  resetGatewayFixtureState()
  $activeGatewayProfile.set('default')
  $profiles.set([])
  $connection.set(null)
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
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

afterEach(() => {
  cleanup()
  resetGatewayFixtureState()
  globalThis.WebSocket = originalWebSocket

  if (originalVisibilityDescriptor) {
    Object.defineProperty(globalThis.document, 'visibilityState', originalVisibilityDescriptor)
  } else {
    delete (globalThis.document as { visibilityState?: string }).visibilityState
  }

  delete (window as { hermesDesktop?: unknown }).hermesDesktop
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('useGatewayBoot primary request recovery', () => {
  it('blocks focus after sign-out but lets explicit Reconnect dial a fresh login', async () => {
    let login = 'primary'
    const fixture = mountBootWithRequesters({ onMint: async () => `${oauthConn.wsUrl}&desktop_login=${login}` })
    let end!: (id: string) => void
    Object.assign(window.hermesDesktop, {
      onRemoteLogout: (callback: typeof end) => {
        end = callback
      }
    })
    await flushAsync()
    expect($gatewayState.get()).toBe('open')
    await act(async () => {
      end('primary')
      await vi.advanceTimersByTimeAsync(5000)
      dispatchPairedTabWake()
      await vi.advanceTimersByTimeAsync(5000)
    })
    expect($gatewayState.get()).toBe('closed')
    expect(fixture.getMintCalls()).toBe(1)
    login = 'fresh'
    await act(async () => {
      const reconnected = reconnectGateway()
      await vi.advanceTimersByTimeAsync(0)
      await reconnected
    })
    expect(fixture.getMintCalls()).toBe(2)
    expect($gatewayState.get()).toBe('open')
  })

  it('coalesces concurrent useGatewayRequest recoveries and paired tab wakes behind one primary ticket mint', async () => {
    const attempt1Mint = deferred<string>()
    const heldConfigRefresh = deferred<void>()
    let configCalls = 0
    let sessionCalls = 0

    const fixture = mountBootWithRequesters({
      onMint: callNumber => (callNumber === 2 ? attempt1Mint.promise : Promise.resolve(oauthConn.wsUrl)),
      refreshHermesConfig: async () => {
        configCalls += 1

        if (configCalls === 2) {
          await heldConfigRefresh.promise
        }
      },
      refreshSessions: async () => {
        sessionCalls += 1
      }
    })

    await flushAsync()
    expect($gatewayState.get()).toBe('open')
    expect(fixture.getMintCalls()).toBe(1)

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

    const callA = fixture.requestA('session.active_list').catch(err => err)
    const callB = fixture.requestB('pet.info').catch(err => err)

    act(() => {
      FakeWebSocket.instances[0].drop()
      inFlightA.reject(new Error('Hermes gateway connection closed'))
      inFlightB.reject(new Error('Hermes gateway connection closed'))
    })
    await flushAsync()

    expect(fixture.getMintCalls()).toBe(2)

    act(() => dispatchPairedTabWake())
    await flushAsync()
    expect(fixture.getMintCalls()).toBe(2)
    expect(FakeWebSocket.instances).toHaveLength(1)

    await act(async () => {
      attempt1Mint.reject(new Error('simulated background wake failure'))
      await vi.advanceTimersByTimeAsync(0)
    })

    await expect(callA).resolves.toBeInstanceOf(Error)
    await expect(callB).resolves.toBeInstanceOf(Error)
    expect(fixture.getMintCalls()).toBe(3)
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
    const attempt1Mint = deferred<string>()
    const heldConfigRefresh = deferred<void>()
    let configCalls = 0

    const fixture = mountBootWithRequesters({
      onMint: callNumber => (callNumber === 2 ? attempt1Mint.promise : Promise.resolve(oauthConn.wsUrl)),
      refreshHermesConfig: async () => {
        configCalls += 1

        if (configCalls === 2) {
          await heldConfigRefresh.promise
        }
      }
    })

    await flushAsync()
    expect(fixture.getMintCalls()).toBe(1)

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
    expect(fixture.getMintCalls()).toBe(2)

    const callA = fixture.requestA('session.active_list')
    const callB = fixture.requestB('pet.info')
    await flushAsync()
    expect(fixture.getMintCalls()).toBe(2)

    await act(async () => {
      attempt1Mint.resolve(oauthConn.wsUrl)
      await vi.advanceTimersByTimeAsync(0)
    })

    await expect(callA).resolves.toEqual({ ok: 'session.active_list' })
    await expect(callB).resolves.toEqual({ ok: 'pet.info' })
    expect(fixture.getMintCalls()).toBe(2)
    expect(configCalls).toBe(2)

    await act(async () => {
      heldConfigRefresh.resolve()
      await vi.advanceTimersByTimeAsync(0)
    })
  })

  it('surfaces primary reauth failure to joined useGatewayRequest callers without minting again', async () => {
    const attempt1Mint = deferred<string>()

    const fixture = mountBootWithRequesters({
      onMint: callNumber => (callNumber === 1 ? Promise.resolve(oauthConn.wsUrl) : attempt1Mint.promise)
    })

    await flushAsync()
    expect(fixture.getMintCalls()).toBe(1)

    act(() => FakeWebSocket.instances[0].drop())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(350)
    })
    expect(fixture.getMintCalls()).toBe(2)

    const callA = fixture.requestA('session.active_list').catch(err => err)
    await flushAsync()
    expect(fixture.getMintCalls()).toBe(2)

    const reauthErr = Object.assign(new Error('Sign in again'), { needsOauthLogin: true })

    await act(async () => {
      attempt1Mint.reject(reauthErr)
      await vi.advanceTimersByTimeAsync(0)
    })

    const firstError = await callA
    expect(isGatewayReauthRequired(firstError)).toBe(true)
    expect((firstError as Error).message).toContain('session has expired')
    expect(fixture.getMintCalls()).toBe(2)

    const callAfterReauth = fixture.requestA('session.active_list').catch(err => err)
    await flushAsync()
    const secondError = await callAfterReauth
    expect(isGatewayReauthRequired(secondError)).toBe(true)
    expect((secondError as Error).message).toContain('session has expired')
    expect(fixture.getMintCalls()).toBe(2)
  })

  it('recovers through one shared dial when the socket drops again while post-reconnect refreshes are still pending and fences stale refresh publication', async () => {
    const heldReconnectRefresh = deferred<void>()
    let configCalls = 0
    const configPublishPredicates: Array<(() => boolean) | undefined> = []
    const sessionPublishPredicates: Array<(() => boolean) | undefined> = []

    const fixture = mountBootWithRequesters({
      refreshHermesConfig: async (_force, shouldPublish) => {
        configCalls += 1
        configPublishPredicates.push(shouldPublish)

        if (configCalls === 2) {
          await heldReconnectRefresh.promise
        }
      },
      refreshSessions: async shouldPublish => {
        sessionPublishPredicates.push(shouldPublish)
      }
    })

    await flushAsync()
    expect(fixture.getMintCalls()).toBe(1)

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

    expect(fixture.getMintCalls()).toBe(2)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect(configCalls).toBe(2)
    expect(configPublishPredicates[1]?.()).toBe(true)
    expect(sessionPublishPredicates).toHaveLength(2)
    expect(sessionPublishPredicates[1]).toBeUndefined()

    act(() => FakeWebSocket.instances[1].drop())

    const callA = fixture.requestA('session.active_list')
    const callB = fixture.requestB('pet.info')
    await flushAsync()

    await expect(callA).resolves.toEqual({ ok: 'session.active_list' })
    await expect(callB).resolves.toEqual({ ok: 'pet.info' })
    expect(fixture.getMintCalls()).toBe(3)
    expect(FakeWebSocket.instances).toHaveLength(3)
    expect($gatewayState.get()).toBe('open')
    expect(configCalls).toBe(3)
    expect(configPublishPredicates[1]?.()).toBe(false)
    expect(configPublishPredicates[2]?.()).toBe(true)
    expect(sessionPublishPredicates).toHaveLength(3)
    expect(sessionPublishPredicates[2]).toBeUndefined()

    await act(async () => {
      heldReconnectRefresh.resolve()
      await vi.advanceTimersByTimeAsync(0)
    })
  })

  it('skips competing dials before the initial boot socket connects, then allows shared recovery during post-connect startup refreshes', async () => {
    const initialBootMint = deferred<string>()
    const heldStartupRefresh = deferred<void>()
    let configCalls = 0

    const fixture = mountBootWithRequesters({
      onMint: callNumber => (callNumber === 1 ? initialBootMint.promise : Promise.resolve(oauthConn.wsUrl)),
      refreshHermesConfig: async () => {
        configCalls += 1

        if (configCalls === 1) {
          await heldStartupRefresh.promise
        }
      }
    })

    await flushAsync()
    expect(fixture.getMintCalls()).toBe(1)

    const preConnectCall = fixture.requestA('session.active_list').catch(err => err)
    await flushAsync()
    await expect(preConnectCall).resolves.toBeInstanceOf(Error)
    expect(fixture.getMintCalls()).toBe(1)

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

    initialBootMint.resolve(oauthConn.wsUrl)
    await flushAsync()
    await flushAsync()

    expect(FakeWebSocket.instances).toHaveLength(1)
    expect(configCalls).toBe(1)
    expect($desktopBoot.get().running).toBe(true)

    act(() => FakeWebSocket.instances[0].drop())

    const callA = fixture.requestA('session.active_list')
    const callB = fixture.requestB('pet.info')
    await flushAsync()

    await expect(callA).resolves.toEqual({ ok: 'session.active_list' })
    await expect(callB).resolves.toEqual({ ok: 'pet.info' })
    expect(fixture.getMintCalls()).toBe(2)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect($gatewayState.get()).toBe('open')

    await act(async () => {
      heldStartupRefresh.resolve()
      await vi.advanceTimersByTimeAsync(0)
    })
  })

  it('surfaces a saved primary reauth error instead of dismissing the boot overlay when startup refreshes finish', async () => {
    const heldStartupRefresh = deferred<void>()
    let configCalls = 0
    const reauthErr = new GatewayReauthRequiredError(WEBAPP_LAUNCH_REQUIRED)

    const fixture = mountBootWithRequesters({
      onMint: callNumber => (callNumber === 1 ? Promise.resolve(oauthConn.wsUrl) : Promise.reject(reauthErr)),
      refreshHermesConfig: async () => {
        configCalls += 1

        if (configCalls === 1) {
          await heldStartupRefresh.promise
        }
      }
    })

    await flushAsync()
    expect(FakeWebSocket.instances).toHaveLength(1)
    expect(configCalls).toBe(1)
    expect($desktopBoot.get().running).toBe(true)

    const observedPhases: string[] = []
    const offBoot = $desktopBoot.listen(next => {
      observedPhases.push(next.phase)
    })

    try {
      act(() => FakeWebSocket.instances[0].drop())

      const failedRequest = fixture.requestA('session.active_list').catch(err => err)
      await flushAsync()
      await expect(failedRequest).resolves.toBe(reauthErr)
      expect(fixture.getMintCalls()).toBe(2)

      await act(async () => {
        heldStartupRefresh.resolve()
        await vi.advanceTimersByTimeAsync(0)
      })

      expect($desktopBoot.get().visible).toBe(true)
      expect($desktopBoot.get().phase).toBe('renderer.error')
      expect($desktopBoot.get().error).toBe(WEBAPP_LAUNCH_REQUIRED)
      expect($webappSignedOut.get()).toBe(true)
      expect(observedPhases).not.toContain('renderer.ready')
    } finally {
      offBoot()
    }
  })

  it('discards a stale-route reauth error that settles after a soft switch opened a newer gateway', async () => {
    const staleMintA = deferred<string>()
    const heldRefreshB = deferred<void>()
    const gatewayBWsUrl = 'wss://gateway-b.example.com/api/ws?token=b'
    let configCalls = 0

    const fixture = mountBootWithRequesters({
      onMint: callNumber => {
        if (callNumber === 2) {
          return staleMintA.promise
        }

        return Promise.resolve(callNumber === 3 ? gatewayBWsUrl : oauthConn.wsUrl)
      },
      refreshHermesConfig: async () => {
        configCalls += 1

        if (configCalls === 2) {
          await heldRefreshB.promise
        }
      }
    })

    await flushAsync()
    expect(FakeWebSocket.instances).toHaveLength(1)
    expect($desktopBoot.get().visible).toBe(false)

    act(() => FakeWebSocket.instances[0].drop())

    const failedRequestA = fixture.requestA('session.active_list').catch(err => err)
    await flushAsync()
    expect(fixture.getMintCalls()).toBe(2)

    fixture.desktop.getConnection.mockResolvedValue({
      ...oauthConn,
      baseUrl: 'https://gateway-b.example.com',
      connectionId: 'gateway-b',
      wsUrl: gatewayBWsUrl
    })

    act(() => fixture.emitConnectionApplied())
    await flushAsync()
    await flushAsync()

    await expect(failedRequestA).resolves.toBeInstanceOf(Error)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect(FakeWebSocket.instances[1].url).toBe(gatewayBWsUrl)
    expect($gatewayState.get()).toBe('open')
    expect(configCalls).toBe(2)

    await act(async () => {
      staleMintA.reject(new GatewayReauthRequiredError(WEBAPP_LAUNCH_REQUIRED))
      await vi.advanceTimersByTimeAsync(0)
    })

    await act(async () => {
      heldRefreshB.resolve()
      await vi.advanceTimersByTimeAsync(0)
    })

    expect($desktopBoot.get().visible).toBe(false)
    expect($desktopBoot.get().phase).toBe('renderer.ready')
    expect($desktopBoot.get().error).toBeNull()
    expect($webappSignedOut.get()).toBe(false)
  })
})
