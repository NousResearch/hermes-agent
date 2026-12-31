// @vitest-environment jsdom
import type { GatewayWsUrlResult } from '@hermes/shared'
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const gatewayMocks = vi.hoisted(() => ({
  instances: [] as Array<{
    connect: ReturnType<typeof vi.fn>
    connectionState: string
    request: ReturnType<typeof vi.fn>
    wsUrl: string
  }>
}))

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof HermesModule>()

  class FakeHermesGateway {
    connectionState = 'closed'
    wsUrl = ''
    request = vi.fn()
    connect = vi.fn(async (wsUrl: string) => {
      this.wsUrl = wsUrl
      this.connectionState = 'open'

      for (const handler of this.stateHandlers) {
        handler('open')
      }
    })
    close = vi.fn(() => {
      this.connectionState = 'closed'

      for (const handler of this.stateHandlers) {
        handler('closed')
      }
    })
    onEvent = vi.fn(() => () => undefined)
    onState = vi.fn((handler: (state: string) => void) => {
      this.stateHandlers.add(handler)
      handler(this.connectionState)

      return () => this.stateHandlers.delete(handler)
    })
    private stateHandlers = new Set<(state: string) => void>()

    constructor() {
      gatewayMocks.instances.push(this)
    }
  }

  return { ...actual, HermesGateway: FakeHermesGateway }
})

// A secondary's reopen does `await import('@/store/session-states')` (store/gateway.ts). Load that
// graph at collection so the first reconnect test is not charged its cold transform, which times it
// out on a loaded runner.
import '@/store/session-states'

import { USER_STOP } from '@/api/pending-stops'
import type * as HermesModule from '@/hermes'
import type { HermesGateway } from '@/hermes'
import {
  backendTransitionFor,
  beginBackendTransition,
  endBackendTransition,
  resetBackendTransitionsForTests
} from '@/store/backend-transition'
import {
  $activeGatewayRoute,
  $gateway,
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForAgent,
  setPrimaryGateway
} from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $profileRemoteOverrides } from '@/store/profile-remote-override'
import { $connection, $gatewayState } from '@/store/session'

import { READS_SENT_AGAIN, useGatewayRequest } from './use-gateway-request'

interface TestGateway {
  connect: ReturnType<typeof vi.fn>
  connectionState: string
  request: ReturnType<typeof vi.fn>
  wsUrl?: string
}

const fakeGateway = { connectionState: 'open' } as unknown as HermesGateway

const remoteConnection = {
  authMode: 'oauth' as const,
  baseUrl: 'https://ssh.example.test',
  connectionId: 'ssh-source',
  mode: 'remote' as const,
  profile: 'research',
  remoteIdentity: 'ssh.example.test',
  remoteKind: 'ssh' as const,
  token: 'remote-token',
  wsUrl: 'wss://ssh.example.test/api/ws?ticket=stale'
}

function installRemoteDesktop() {
  let mintCount = 0

  const getConnection = vi.fn(async (profile?: null | string) => ({
    authMode: 'token' as const,
    baseUrl: 'http://127.0.0.1:5151',
    mode: 'local' as const,
    profile: profile ?? 'default',
    token: 'local-token',
    wsUrl: 'ws://127.0.0.1:5151/api/ws?token=local'
  }))

  const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
    ...remoteConnection,
    connectionId,
    profile
  }))

  const getGatewayWsUrl = vi.fn(async () => ({
    ok: true as const,
    wsUrl: 'ws://127.0.0.1:5151/api/ws?token=fresh-local'
  }))

  const getGatewayWsUrlFor = vi.fn(
    async ({ connectionId, profile }: { connectionId: string; profile: string }): Promise<GatewayWsUrlResult> => {
      mintCount += 1

      return {
        ok: true as const,
        wsUrl: `wss://${connectionId}.example.test/api/ws?profile=${profile}&ticket=fresh-${mintCount}`
      }
    }
  )

  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { getConnection, getConnectionFor, getGatewayWsUrl, getGatewayWsUrlFor }
  })

  return { getConnection, getConnectionFor, getGatewayWsUrl, getGatewayWsUrlFor }
}

function installPrimaryDesktop(authMode: 'oauth' | 'token') {
  const getConnection = vi.fn(async (profile?: null | string) => ({
    authMode,
    baseUrl: authMode === 'oauth' ? 'https://gateway.example.test' : 'http://127.0.0.1:5151',
    mode: authMode === 'oauth' ? ('remote' as const) : ('local' as const),
    profile: profile ?? 'default',
    token: 'primary-token',
    wsUrl: authMode === 'oauth' ? 'wss://gateway.example.test/api/ws?ticket=stale' : 'ws://127.0.0.1:5151/api/ws'
  }))

  const getGatewayWsUrl = vi.fn(async (profile?: null | string) => ({
    ok: true as const,
    wsUrl:
      authMode === 'oauth'
        ? `wss://gateway.example.test/api/ws?profile=${profile ?? 'default'}&ticket=fresh`
        : 'ws://127.0.0.1:5151/api/ws?token=fresh'
  }))

  const getConnectionFor = vi.fn()
  const getGatewayWsUrlFor = vi.fn()

  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { getConnection, getConnectionFor, getGatewayWsUrl, getGatewayWsUrlFor }
  })

  return { getConnection, getConnectionFor, getGatewayWsUrl, getGatewayWsUrlFor }
}

function makePrimaryGateway(): TestGateway {
  return {
    connect: vi.fn(async () => undefined),
    connectionState: 'open',
    request: vi.fn()
  }
}

async function activateRemoteGateway() {
  const desktop = installRemoteDesktop()
  const primary = makePrimaryGateway()

  setPrimaryGateway(primary as unknown as HermesGateway, 'default')
  $gateway.set(primary as unknown as HermesGateway)
  await ensureGatewayForAgent('ssh-source', 'research')

  const gateway = $gateway.get() as unknown as TestGateway

  expect(gateway).not.toBe(primary)
  expect($activeGatewayProfile.get()).toBe('research')

  return { desktop, gateway }
}

async function expectSecondaryRecoveryFailure(
  gateway: TestGateway,
  request: ReturnType<typeof useGatewayRequest>['requestGateway']
) {
  const transportError = new Error('connection closed')
  gateway.request.mockRejectedValueOnce(transportError)
  gateway.connectionState = 'closed'

  vi.useFakeTimers()

  const retry = request('session.resume').then(
    () => undefined,
    error => error
  )

  await act(async () => {
    await Promise.resolve()
    await Promise.resolve()
    await vi.advanceTimersByTimeAsync(8_000)
  })

  await expect(retry).resolves.toBe(transportError)
  expect(gateway.request).toHaveBeenCalledTimes(1)
  expect(gateway.connect).toHaveBeenCalledTimes(1)
}

beforeEach(() => {
  gatewayMocks.instances.length = 0
  closeSecondaryGateways()
  setPrimaryGateway(null)
  $gateway.set(null)
  $connection.set(null)
  $gatewayState.set('idle')
  $activeGatewayProfile.set('default')
  configureGatewayRegistry({
    onActiveRouteChanged: profile => $activeGatewayProfile.set(profile),
    onEvent: vi.fn()
  })
})

afterEach(() => {
  vi.useRealTimers()
  resetBackendTransitionsForTests()
  $profileRemoteOverrides.set({})
  closeSecondaryGateways()
  setPrimaryGateway(null)
  $gateway.set(null)
  $connection.set(null)
  $gatewayState.set('idle')
  $activeGatewayProfile.set('default')
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('useGatewayRequest', () => {
  it('exposes the live gateway on the first render, before effects run', () => {
    $gateway.set(fakeGateway)

    const { result } = renderHook(() => useGatewayRequest())

    expect(result.current.gateway).toBe(fakeGateway)
  })

  it('tracks the gateway when the active socket changes', () => {
    const { result } = renderHook(() => useGatewayRequest())

    expect(result.current.gateway).toBeNull()

    act(() => $gateway.set(fakeGateway))

    expect(result.current.gateway).toBe(fakeGateway)
  })

  it('recovers when the gateway ref is stale but the active gateway is still open', async () => {
    const primary = makePrimaryGateway()
    primary.request.mockRejectedValueOnce(new Error('connection closed')).mockResolvedValueOnce({ recovered: true })

    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('open')

    const { result } = renderHook(() => useGatewayRequest())
    result.current.gatewayRef.current = null

    await act(async () => {
      await expect(result.current.requestGateway('session.resume')).resolves.toEqual({ recovered: true })
    })

    expect(primary.request).toHaveBeenCalledTimes(2)
  })

  // The client keys a Stop's captured run by its params object, so a copy would re-read the generation.
  it("re-sends a person's Stop cut off by a dropped socket with the identical params object", async () => {
    const primary = makePrimaryGateway()
    primary.request.mockRejectedValueOnce(new Error('connection closed')).mockResolvedValueOnce({ ok: true })

    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('open')

    const { result } = renderHook(() => useGatewayRequest())
    result.current.gatewayRef.current = null

    await act(async () => {
      await result.current.requestGateway('session.interrupt', { session_id: 's1', [USER_STOP]: true })
    })

    expect(primary.request).toHaveBeenCalledTimes(2)
    expect(primary.request.mock.calls[1][1]).toBe(primary.request.mock.calls[0][1])
  })

  it('reconnects when gateway state is stale-open but the registered socket is closed', async () => {
    const desktop = installPrimaryDesktop('oauth')
    const primary = makePrimaryGateway()
    primary.connectionState = 'closed'
    primary.request.mockRejectedValueOnce(new Error('connection closed')).mockResolvedValueOnce({ recovered: true })

    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('open')

    const { result } = renderHook(() => useGatewayRequest())
    result.current.gatewayRef.current = null

    await act(async () => {
      await expect(result.current.requestGateway('session.resume')).resolves.toEqual({ recovered: true })
    })

    expect(desktop.getConnection).toHaveBeenCalledWith()
    expect(primary.connect).toHaveBeenCalledTimes(1)
    expect(primary.request).toHaveBeenCalledTimes(2)
  })

  it.each([
    { error: new Error('connection closed'), label: 'closed message' },
    { error: new Error('ECONNRESET'), label: 'reset message' },
    { error: Object.assign(new Error('socket failed'), { code: 'ECONNRESET' }), label: 'error code' },
    { error: Object.assign(new Error('socket failed'), { cause: { code: 'ECONNRESET' } }), label: 'cause code' }
  ])('recovers the registered remote source after a $label failure', async ({ error }) => {
    const { desktop, gateway } = await activateRemoteGateway()
    gateway.request.mockResolvedValueOnce({ turn: 1 }).mockRejectedValueOnce(error).mockResolvedValueOnce({ turn: 2 })

    const { result } = renderHook(() => useGatewayRequest())

    await act(async () => {
      await expect(result.current.requestGateway('prompt.submit', { text: 'first' })).resolves.toEqual({ turn: 1 })
    })
    gateway.connectionState = 'closed'
    await act(async () => {
      await expect(result.current.requestGateway('prompt.submit', { text: 'second' })).resolves.toEqual({ turn: 2 })
    })

    expect(desktop.getConnectionFor).toHaveBeenCalledTimes(2)
    expect(desktop.getConnectionFor).toHaveBeenCalledWith({ connectionId: 'ssh-source', profile: 'research' })
    expect(desktop.getGatewayWsUrlFor).toHaveBeenCalledTimes(2)
    expect(desktop.getGatewayWsUrlFor).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'ssh-source', profile: 'research' })
    )
    expect(desktop.getConnection).not.toHaveBeenCalled()
    expect(desktop.getGatewayWsUrl).not.toHaveBeenCalled()
    expect(gateway.connect).toHaveBeenLastCalledWith(expect.stringContaining('ticket=fresh-2'))
  })

  it('does not replay a delayed local failure onto a same-named profile on another source', async () => {
    installRemoteDesktop()
    const primary = makePrimaryGateway()
    const failure = new Error('connection closed')
    let rejectRequest!: (error: Error) => void
    primary.request.mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          rejectRequest = reject
        })
    )
    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('open')
    const { result } = renderHook(() => useGatewayRequest())

    const pending = result.current
      .requestGateway('prompt.submit', { session_id: 'local-only', text: 'private' })
      .catch(error => error)

    await act(async () => {
      await ensureGatewayForAgent('home', 'default')
    })
    const destination = $gateway.get() as unknown as TestGateway
    destination.request.mockResolvedValue({ sent: true })
    await act(async () => {
      rejectRequest(failure)
    })

    expect(await pending).toBe(failure)
    expect(primary.request).toHaveBeenCalledTimes(1)
    expect(destination.request).not.toHaveBeenCalled()
  })

  it('does not replay when the source changes while recovery is pending', async () => {
    const desktop = installRemoteDesktop()
    const primary = makePrimaryGateway()
    const failure = new Error('connection closed')
    primary.connectionState = 'closed'
    primary.request.mockRejectedValueOnce(failure).mockResolvedValue({ sent: true })
    let finishRecovery!: () => void
    primary.connect.mockImplementationOnce(
      () =>
        new Promise<void>(resolve => {
          finishRecovery = resolve
        })
    )
    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('closed')
    const { result } = renderHook(() => useGatewayRequest())
    const pending = result.current.requestGateway('prompt.submit', { text: 'local-only' }).catch(error => error)
    await vi.waitFor(() => expect(primary.connect).toHaveBeenCalledTimes(1))
    await act(async () => {
      await ensureGatewayForAgent('home', 'default')
    })
    const destination = $gateway.get() as unknown as TestGateway
    await act(async () => {
      finishRecovery()
    })

    expect(await pending).toBe(failure)
    expect(primary.request).toHaveBeenCalledTimes(1)
    expect(destination.request).not.toHaveBeenCalled()
    expect(desktop.getConnection).toHaveBeenCalledTimes(1)
  })

  it.each(['resolves', 'rejects'] as const)(
    'keeps the newer foreground descriptor when a stale primary recovery lookup %s',
    async outcome => {
      const desktop = installRemoteDesktop()
      const primary = makePrimaryGateway()
      const failure = new Error('connection closed')
      primary.connectionState = 'closed'
      primary.request.mockRejectedValueOnce(failure)
      let settleLookup!: () => void
      const localConnection = await desktop.getConnection()
      desktop.getConnection.mockClear()
      desktop.getConnection.mockImplementationOnce(
        () =>
          new Promise((resolve, reject) => {
            settleLookup = () =>
              outcome === 'resolves' ? resolve(localConnection) : reject(new Error('local backend unavailable'))
          })
      )
      setPrimaryGateway(primary as unknown as HermesGateway, 'default')
      $gateway.set(primary as unknown as HermesGateway)
      $gatewayState.set('closed')
      const { result } = renderHook(() => useGatewayRequest())
      const pending = result.current.requestGateway('prompt.submit', { text: 'local-only' }).catch(error => error)
      await vi.waitFor(() => expect(desktop.getConnection).toHaveBeenCalledTimes(1))
      await act(async () => {
        await ensureGatewayForAgent('home', 'default')
      })
      const foreground = { ...localConnection, baseUrl: 'https://home.example.test', connectionId: 'home' }
      $connection.set(foreground as never)
      await act(async () => {
        settleLookup()
      })

      expect(await pending).toBe(failure)
      expect($connection.get()).toBe(foreground)
      expect(result.current.connectionRef.current).toBeNull()
      expect(primary.connect).not.toHaveBeenCalled()
    }
  )

  it('does not dial the primary when the foreground moves while its ticket is minted', async () => {
    const desktop = installRemoteDesktop()
    const primary = makePrimaryGateway()
    const failure = new Error('connection closed')
    primary.connectionState = 'closed'
    primary.request.mockRejectedValueOnce(failure)
    let releaseMint!: () => void
    desktop.getGatewayWsUrl.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          releaseMint = () => resolve({ ok: true as const, wsUrl: 'ws://127.0.0.1:5151/api/ws?token=fresh-local' })
        })
    )
    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('closed')
    const { result } = renderHook(() => useGatewayRequest())
    const pending = result.current.requestGateway('prompt.submit', { text: 'local-only' }).catch(error => error)
    await vi.waitFor(() => expect(desktop.getGatewayWsUrl).toHaveBeenCalledTimes(1))
    await act(async () => {
      await ensureGatewayForAgent('home', 'default')
    })
    await act(async () => {
      releaseMint()
    })

    expect(await pending).toBe(failure)
    expect(primary.connect).not.toHaveBeenCalled()
  })

  it('does not reconnect for a non-transport request failure', async () => {
    const { desktop, gateway } = await activateRemoteGateway()
    const failure = Object.assign(new Error('request rejected'), { code: 'EVALIDATION' })
    gateway.request.mockRejectedValueOnce(failure)

    const { result } = renderHook(() => useGatewayRequest())

    await expect(result.current.requestGateway('session.resume')).rejects.toBe(failure)
    expect(desktop.getConnectionFor).toHaveBeenCalledTimes(1)
    expect(desktop.getGatewayWsUrlFor).toHaveBeenCalledTimes(1)
    expect(gateway.connect).toHaveBeenCalledTimes(1)
  })

  it('surfaces a real secondary OAuth reauth rejection as the original transport failure', async () => {
    const { desktop, gateway } = await activateRemoteGateway()
    desktop.getGatewayWsUrlFor.mockImplementation(async () => ({
      error: '401 cookie expired',
      needsOauthLogin: true,
      ok: false as const
    }))

    const { result } = renderHook(() => useGatewayRequest())

    await expectSecondaryRecoveryFailure(gateway, result.current.requestGateway)

    expect(desktop.getConnectionFor).toHaveBeenCalledWith({ connectionId: 'ssh-source', profile: 'research' })
    expect(desktop.getGatewayWsUrlFor).toHaveBeenCalled()
    expect(desktop.getConnection).not.toHaveBeenCalled()
    expect(desktop.getGatewayWsUrl).not.toHaveBeenCalled()
  })

  it('surfaces a failed secondary OAuth ticket mint without using the stale ticket or local bridges', async () => {
    const { desktop, gateway } = await activateRemoteGateway()
    desktop.getGatewayWsUrlFor.mockRejectedValue(new Error('ticket mint failed'))

    const { result } = renderHook(() => useGatewayRequest())

    await expectSecondaryRecoveryFailure(gateway, result.current.requestGateway)

    expect(desktop.getConnectionFor).toHaveBeenCalledWith({ connectionId: 'ssh-source', profile: 'research' })
    expect(desktop.getConnection).not.toHaveBeenCalled()
    expect(desktop.getGatewayWsUrl).not.toHaveBeenCalled()
  })

  it('surfaces a missing optional scoped mint bridge without falling back to a stale ticket or local lookup', async () => {
    const { desktop, gateway } = await activateRemoteGateway()
    Reflect.deleteProperty(window.hermesDesktop, 'getGatewayWsUrlFor')

    const { result } = renderHook(() => useGatewayRequest())

    await expectSecondaryRecoveryFailure(gateway, result.current.requestGateway)

    expect(desktop.getConnectionFor).toHaveBeenCalledWith({ connectionId: 'ssh-source', profile: 'research' })
    expect(desktop.getConnection).not.toHaveBeenCalled()
    expect(desktop.getGatewayWsUrl).not.toHaveBeenCalled()
  })

  it.each([
    { authMode: 'oauth' as const, label: 'primary OAuth' },
    { authMode: 'token' as const, label: 'local primary' }
  ])('preserves $label recovery', async ({ authMode }) => {
    const desktop = installPrimaryDesktop(authMode)
    const primary = makePrimaryGateway()
    primary.request.mockRejectedValueOnce(new Error('connection closed')).mockResolvedValueOnce({ recovered: true })

    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('closed')

    const { result } = renderHook(() => useGatewayRequest())

    await act(async () => {
      await expect(result.current.requestGateway('session.resume')).resolves.toEqual({ recovered: true })
    })

    expect(desktop.getConnection).toHaveBeenCalledWith()
    expect(desktop.getGatewayWsUrl).toHaveBeenCalledWith('default')
    expect(desktop.getConnectionFor).not.toHaveBeenCalled()
    expect(desktop.getGatewayWsUrlFor).not.toHaveBeenCalled()
  })

  it.each(['token', 'oauth'] as const)(
    'keeps a registered peer primary on its owner during %s request recovery',
    async authMode => {
      const connection = { ...remoteConnection, authMode, registryScoped: true }

      const desktop = {
        ...installRemoteDesktop(),
        getConnection: vi.fn(async (profile?: string | null) => {
          if (profile !== undefined) {
            throw new Error(`Profile '${profile}' does not exist locally`)
          }

          return connection
        })
      }

      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: desktop })

      const primary = makePrimaryGateway()
      primary.request.mockRejectedValueOnce(new Error('connection closed')).mockResolvedValueOnce({ recovered: true })
      setPrimaryGateway(primary as unknown as HermesGateway, connection.profile)
      $gateway.set(primary as unknown as HermesGateway)
      $activeGatewayProfile.set(connection.profile)
      $gatewayState.set('closed')

      const { result } = renderHook(() => useGatewayRequest())
      await act(async () => {
        await expect(result.current.requestGateway('session.resume')).resolves.toEqual({ recovered: true })
      })

      expect(desktop.getConnection).toHaveBeenCalledWith()
      expect(desktop.getGatewayWsUrlFor).toHaveBeenCalledWith({
        connectionId: connection.connectionId,
        profile: connection.profile
      })
      expect(desktop.getGatewayWsUrl).not.toHaveBeenCalled()
      expect(primary.connect).toHaveBeenCalledWith(expect.stringContaining('wss://ssh-source.example.test/'))
    }
  )

  it('rejects instead of hanging forever when the reconnect getConnection() wedges (#93454)', async () => {
    // Repro: a request lands on a dropped socket, the "not connected" catch
    // kicks off a reconnect, and the IPC round-trip into main
    // (desktop.getConnection) never settles — e.g. a wedged revalidation after
    // a liveness-probe trip. Without an internal timeout on that await,
    // reconnectingRef never clears and requestGateway hangs forever instead of
    // surfacing the original transport error.
    vi.useFakeTimers()

    const dropped = {
      connectionState: 'closed',
      request: vi.fn().mockRejectedValue(new Error('connection closed'))
    } as unknown as HermesGateway

    const getConnection = vi.fn(() => new Promise(() => undefined))

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { getConnection }
    $gateway.set(dropped)

    const { result } = renderHook(() => useGatewayRequest())

    const pending = expect(result.current.requestGateway('some.method')).rejects.toThrow('connection closed')

    // Advance past the internal reconnect-attempt timeout (20s) — the stalled
    // getConnection() await must reject so the reconnect gives up and the
    // original transport error surfaces, instead of requestGateway() never
    // settling.
    await vi.advanceTimersByTimeAsync(20_000)
    await pending
  })

  it('coalesces concurrent primary reconnects across separate useGatewayRequest instances', async () => {
    const desktop = installPrimaryDesktop('oauth')
    let releaseMint!: () => void

    desktop.getGatewayWsUrl.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          releaseMint = () => resolve({ ok: true as const, wsUrl: 'wss://gateway.example.test/api/ws?ticket=shared' })
        })
    )

    const primary = makePrimaryGateway()
    primary.connectionState = 'closed'
    primary.connect.mockImplementation(async () => {
      primary.connectionState = 'open'
    })
    primary.request
      .mockRejectedValueOnce(new Error('connection closed'))
      .mockRejectedValueOnce(new Error('connection closed'))
      .mockResolvedValueOnce({ from: 'first' })
      .mockResolvedValueOnce({ from: 'second' })

    setPrimaryGateway(primary as unknown as HermesGateway, 'default')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('closed')

    const hookA = renderHook(() => useGatewayRequest())
    const hookB = renderHook(() => useGatewayRequest())

    let first!: Promise<unknown>
    let second!: Promise<unknown>

    await act(async () => {
      first = hookA.result.current.requestGateway('session.active_list')
      second = hookB.result.current.requestGateway('pet.info')
      await Promise.resolve()
      await Promise.resolve()
    })

    await vi.waitFor(() => expect(desktop.getGatewayWsUrl).toHaveBeenCalledTimes(1))
    expect(desktop.getConnection).toHaveBeenCalledTimes(1)

    await act(async () => {
      releaseMint()
      await Promise.all([first, second])
    })

    await expect(Promise.all([first, second])).resolves.toEqual([{ from: 'first' }, { from: 'second' }])
    expect(desktop.getConnection).toHaveBeenCalledTimes(1)
    expect(desktop.getGatewayWsUrl).toHaveBeenCalledTimes(1)
    expect(primary.connect).toHaveBeenCalledTimes(1)
  })
})

describe('a planned sandbox restart of a plugin-run profile', () => {
  afterEach(() => $activeGatewayRoute.set('default'))

  // The composer's send: the backend knows a `submission_id` it has already taken.
  const KEYED_SUBMIT = { submission_id: 'sub-1', text: 'try again' }

  function launchedPrimary() {
    const primary = makePrimaryGateway()

    $profileRemoteOverrides.set({
      work: { host: '127.0.0.1:47972', launcher: { plugin: 'openshell' }, url: 'http://127.0.0.1:47972' }
    })
    setPrimaryGateway(primary as unknown as HermesGateway, 'work')
    $activeGatewayRoute.set('work')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('open')

    return primary
  }

  it('holds a request the restart cut off and sends it once the backend is back', async () => {
    const primary = launchedPrimary()
    primary.request
      .mockRejectedValueOnce(new Error('WebSocket heartbeat acknowledgement timed out'))
      .mockResolvedValueOnce({ status: 'started' })
    beginBackendTransition('work', 'restarting', { source: 'launcher' })

    const { result } = renderHook(() => useGatewayRequest())
    let settled: unknown = 'pending'
    const sent = result.current.requestGateway('prompt.submit', KEYED_SUBMIT).then(value => (settled = value))

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(settled).toBe('pending')
    expect(primary.request).toHaveBeenCalledTimes(1)

    await act(async () => {
      endBackendTransition('work', { source: 'launcher' })
      await sent
    })
    expect(settled).toEqual({ status: 'started' })
    expect(primary.request).toHaveBeenCalledTimes(2)
    expect(primary.request).toHaveBeenLastCalledWith('prompt.submit', KEYED_SUBMIT, undefined, undefined)
  })

  it('a restart that does not come back fails the request with its real error', async () => {
    const primary = launchedPrimary()
    const cut = new Error('WebSocket heartbeat acknowledgement timed out')
    primary.request.mockRejectedValueOnce(cut)
    beginBackendTransition('work', 'restarting', { source: 'launcher' })

    const { result } = renderHook(() => useGatewayRequest())
    const sent = result.current.requestGateway('prompt.submit', KEYED_SUBMIT).catch(error => error)

    await act(async () => {
      await Promise.resolve()
      endBackendTransition('work', { ok: false, source: 'launcher' })
    })
    await expect(sent).resolves.toBe(cut)
    expect(primary.request).toHaveBeenCalledTimes(1)
    expect(backendTransitionFor('work')).toBeNull()
  })

  // With no planned transition a heartbeat timeout says the socket went silent, not that the backend
  // is gone: it may already have run the request (a turn, a paid generation), so it is not sent again.
  it.each([
    { label: 'a profile no plugin runs', launched: false },
    { label: 'a plugin-run profile whose launcher reports no restart', launched: true }
  ])('a heartbeat timeout outside a planned transition is not sent again ($label)', async ({ launched }) => {
    const primary = launched ? launchedPrimary() : makePrimaryGateway()
    const silent = new Error('WebSocket heartbeat acknowledgement timed out')
    primary.request.mockRejectedValueOnce(silent).mockResolvedValueOnce({ token: 'a second run' })

    if (!launched) {
      setPrimaryGateway(primary as unknown as HermesGateway, 'default')
      $gateway.set(primary as unknown as HermesGateway)
      $gatewayState.set('open')
    }

    const { result } = renderHook(() => useGatewayRequest())

    await act(async () => {
      await expect(result.current.requestGateway('pet.generate', { prompt: 'a fox' })).rejects.toBe(silent)
    })
    expect(primary.request).toHaveBeenCalledTimes(1)
    expect(primary.connect).not.toHaveBeenCalled()
  })
})

// A request the transport cut off has an unknown
// outcome: the backend that held it may already have run it. `ran` is what each backend was asked to run.
describe('a write the old backend already received, cut off during a planned transition', () => {
  afterEach(() => $activeGatewayRoute.set('default'))

  const HEARTBEAT_CUT = 'WebSocket heartbeat acknowledgement timed out'
  const CLOSED_CUT = 'Hermes gateway connection closed'

  // The primary socket of a plugin-run profile. The first request reaches the backend the profile is
  // on now, which runs it; its answer is lost in the cut. Everything after reaches the backend the
  // profile is on once the transition has ended.
  function twoBackends(cut: string) {
    const ran = { before: [] as string[], after: [] as string[] }
    const primary = makePrimaryGateway()

    primary.request.mockImplementation(async (method: string) => {
      if (ran.before.length === 0) {
        ran.before.push(method)

        throw new Error(cut)
      }

      ran.after.push(method)

      return { ok: true }
    })
    $profileRemoteOverrides.set({
      work: { host: '127.0.0.1:47972', launcher: { plugin: 'some-plugin' }, url: 'http://127.0.0.1:47972' }
    })
    setPrimaryGateway(primary as unknown as HermesGateway, 'work')
    $activeGatewayRoute.set('work')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('open')

    return { primary, ran }
  }

  const UNKEYED_WRITES = [
    { method: 'pet.generate', params: { count: 4, prompt: 'a fox', style: 'auto' } },
    { method: 'prompt.background', params: { session_id: 's1', text: 'summarize the repo' } },
    { method: 'session.steer', params: { session_id: 's1', text: 'use the other branch' } }
  ]

  it.each(UNKEYED_WRITES)(
    'a restart does not run $method a second time after a heartbeat timeout cut it off',
    async ({ method, params }) => {
      const { ran } = twoBackends(HEARTBEAT_CUT)
      beginBackendTransition('work', 'restarting', { source: 'launcher' })

      const { result } = renderHook(() => useGatewayRequest())
      const sent = result.current.requestGateway(method, params).catch(error => error)

      await act(async () => {
        await Promise.resolve()
        await Promise.resolve()
        endBackendTransition('work', { source: 'launcher' })
        await sent
      })

      expect(ran.before).toEqual([method])
      // The person is told the request was cut off; nothing runs it again unasked.
      expect(ran.after).toEqual([])
      await expect(sent).resolves.toBeInstanceOf(Error)
    }
  )

  it.each(UNKEYED_WRITES)(
    'a switch to the plugin backend does not run $method there after the host backend already received it',
    async ({ method, params }) => {
      // The window redials the profile in place (gateway.close()), which rejects what is in flight
      // with the closed-connection error while the switch's own transition is showing.
      const { ran } = twoBackends(CLOSED_CUT)
      beginBackendTransition('work', 'starting', { source: 'switch' })

      const { result } = renderHook(() => useGatewayRequest())
      const sent = result.current.requestGateway(method, params).catch(error => error)

      await act(async () => {
        await Promise.resolve()
        await Promise.resolve()
        endBackendTransition('work', { source: 'switch' })
        await sent
      })

      expect(ran.before).toEqual([method])
      expect(ran.after).toEqual([])
      await expect(sent).resolves.toBeInstanceOf(Error)
    }
  )

  // What the re-send does today, pinned so a fix keeps the parts the restart flow needs.
  it.each([
    { cut: HEARTBEAT_CUT, method: 'session.resume', params: { session_id: 's1' } },
    { cut: CLOSED_CUT, method: 'session.history', params: { session_id: 's1' } },
    { cut: HEARTBEAT_CUT, method: 'prompt.submit', params: { session_id: 's1', submission_id: 'sub-1', text: 'hi' } },
    { cut: CLOSED_CUT, method: 'a2a.forward', params: { input_id: 'in-1', text: 'hi' } }
  ])('a read or a keyed write ($method) cut off by a restart is sent again once', async ({ cut, method, params }) => {
    const { primary, ran } = twoBackends(cut)
    beginBackendTransition('work', 'restarting', { source: 'launcher' })

    const { result } = renderHook(() => useGatewayRequest())
    const sent = result.current.requestGateway(method, params)

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
      endBackendTransition('work', { source: 'launcher' })
      await sent
    })

    expect(ran.after).toEqual([method])
    expect(primary.request).toHaveBeenCalledTimes(2)
    expect(primary.request).toHaveBeenLastCalledWith(method, params, undefined, undefined)
  })

  it('a request cut off twice is sent twice and no more: the second cut reaches the caller', async () => {
    const primary = makePrimaryGateway()
    const second = new Error(HEARTBEAT_CUT)

    primary.request.mockRejectedValueOnce(new Error(HEARTBEAT_CUT)).mockRejectedValueOnce(second)
    $profileRemoteOverrides.set({
      work: { host: '127.0.0.1:47972', launcher: { plugin: 'some-plugin' }, url: 'http://127.0.0.1:47972' }
    })
    setPrimaryGateway(primary as unknown as HermesGateway, 'work')
    $activeGatewayRoute.set('work')
    $gateway.set(primary as unknown as HermesGateway)
    $gatewayState.set('open')
    beginBackendTransition('work', 'restarting', { source: 'launcher' })

    const { result } = renderHook(() => useGatewayRequest())
    const sent = result.current.requestGateway('session.resume', { session_id: 's1' }).catch(error => error)

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
      endBackendTransition('work', { source: 'launcher' })
      await sent
    })

    await expect(sent).resolves.toBe(second)
    expect(primary.request).toHaveBeenCalledTimes(2)
  })

  it.each(['restarting', 'starting'] as const)(
    'a write that never left this computer is sent once the backend is back (%s)',
    async kind => {
      const source = kind === 'restarting' ? 'launcher' : 'switch'
      const primary = makePrimaryGateway()

      // The socket was already down: the request was refused before anything was written to it.
      primary.request
        .mockRejectedValueOnce(new Error('Hermes gateway is not connected'))
        .mockResolvedValueOnce({ ok: true })
      $profileRemoteOverrides.set({
        work: { host: '127.0.0.1:47972', launcher: { plugin: 'some-plugin' }, url: 'http://127.0.0.1:47972' }
      })
      setPrimaryGateway(primary as unknown as HermesGateway, 'work')
      $activeGatewayRoute.set('work')
      $gateway.set(primary as unknown as HermesGateway)
      $gatewayState.set('open')
      beginBackendTransition('work', kind, { source })

      const { result } = renderHook(() => useGatewayRequest())
      const sent = result.current.requestGateway('pet.generate', { prompt: 'a fox' })

      await act(async () => {
        await Promise.resolve()
        await Promise.resolve()
        endBackendTransition('work', { source })
        await sent
      })

      await expect(sent).resolves.toEqual({ ok: true })
      expect(primary.request).toHaveBeenCalledTimes(2)
    }
  )

  it('a write with an empty key is not sent again', async () => {
    const { ran } = twoBackends(CLOSED_CUT)
    beginBackendTransition('work', 'restarting', { source: 'launcher' })

    const { result } = renderHook(() => useGatewayRequest())

    const sent = result.current
      .requestGateway('prompt.submit', { input_id: null, submission_id: '', text: 'hi' })
      .catch(error => error)

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
      endBackendTransition('work', { source: 'launcher' })
      await sent
    })

    expect(ran).toEqual({ after: [], before: ['prompt.submit'] })
  })

  // A method is added to the list only with the claim that running it twice changes nothing, so this
  // expectation changes in the same commit. Every method that is not listed is not sent again.
  it('the reads sent again after a planned transition are these and no others', () => {
    expect([...READS_SENT_AGAIN].sort()).toEqual(['session.history', 'session.resume'])
  })

  it('outside a planned transition a closed socket still sends a write again, as before this feature', async () => {
    const { ran } = twoBackends(CLOSED_CUT)
    $profileRemoteOverrides.set({})

    const { result } = renderHook(() => useGatewayRequest())

    await act(async () => {
      await expect(result.current.requestGateway('pet.generate', { prompt: 'a fox' })).resolves.toEqual({ ok: true })
    })

    expect(ran).toEqual({ before: ['pet.generate'], after: ['pet.generate'] })
  })

  it('a stall-probe drop holds and resends a safe read during a planned transition, and refuses unkeyed writes outside one', async () => {
    const STALL_CUT = 'WebSocket stalled: liveness probe failed (request timed out after 5s: gateway.ping)'
    const { ran } = twoBackends(STALL_CUT)
    beginBackendTransition('work', 'restarting', { source: 'launcher' })

    const { result } = renderHook(() => useGatewayRequest())
    const duringTransition = result.current.requestGateway('session.resume', { session_id: 's1' })

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
      endBackendTransition('work', { source: 'launcher' })
      await duringTransition
    })

    await expect(duringTransition).resolves.toEqual({ ok: true })
    expect(ran).toEqual({ after: ['session.resume'], before: ['session.resume'] })

    const unplanned = twoBackends(STALL_CUT)
    $profileRemoteOverrides.set({})
    const { result: result2 } = renderHook(() => useGatewayRequest())

    await act(async () => {
      await expect(result2.current.requestGateway('pet.generate', { prompt: 'a fox' })).rejects.toThrow(STALL_CUT)
    })

    expect(unplanned.ran).toEqual({ after: [], before: ['pet.generate'] })
  })

  it.each([
    'Hermes gateway connection closed (code 4513: gateway_unavailable: starting)',
    'Hermes gateway connection closed (code 4514: gateway_lost)',
    'Hermes gateway connection closed before protocol readiness (code 4513: gateway_unavailable: dial_failed)'
  ])('still classifies relay close error as a retryable transport error: %s', async relayCut => {
    const { ran } = twoBackends(relayCut)
    $profileRemoteOverrides.set({})

    const { result } = renderHook(() => useGatewayRequest())

    await act(async () => {
      await expect(result.current.requestGateway('session.resume', { session_id: 's1' })).resolves.toEqual({ ok: true })
    })

    expect(ran).toEqual({ before: ['session.resume'], after: ['session.resume'] })
  })
})
