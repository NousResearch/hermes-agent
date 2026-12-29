// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Connection lifecycle for registry-scoped secondary gateways:
//
//  1. Removing a connection must dispose its secondaries — remote/cloud
//     sources have no local process whose death would drop the socket, so
//     without an explicit dispose the WebSocket stays open and streams ghost
//     events until page reload.
//  2. A materially edited connection re-dials so fresh sockets target the
//     NEW endpoint.
//  3. When the Electron main reports the connection no longer exists
//     (`No connection with id`), the reconnect loop fail-stops and evicts
//     the entry instead of retrying forever.

const gatewayMocks = vi.hoisted(() => {
  const instances: {
    close: ReturnType<typeof vi.fn>
    connectionState: string
    dialTarget?: () => null | { connectionId?: null | string }
    emitState: (state: string) => void
    requestHandler?: (request: unknown) => unknown
  }[] = []

  return {
    connect: vi.fn(async (_wsUrl: string): Promise<void> => undefined),
    instances
  }
})

vi.mock('@/hermes', () => ({
  setApiRequestConnection: vi.fn(),
  HermesGateway: class {
    connectionState = 'closed'
    close = vi.fn(() => {
      this.connectionState = 'closed'
    })
    stateListener: ((state: string) => void) | null = null
    emitState = (state: string): void => {
      this.connectionState = state
      this.stateListener?.(state)
    }
    // Mirrors json-rpc-gateway: 'connecting' → 'open' on success, → 'error' on a refused dial.
    connect = async (wsUrl: string): Promise<void> => {
      this.emitState('connecting')

      try {
        await gatewayMocks.connect(wsUrl)
      } catch (error) {
        this.emitState('error')

        throw error
      }

      this.emitState('open')
    }
    onEvent = vi.fn(() => () => {})
    onRequest = (handler: (request: unknown) => unknown) => {
      ;(this as { requestHandler?: unknown }).requestHandler = handler

      return () => {}
    }
    onState = vi.fn((listener: (state: string) => void) => {
      this.stateListener = listener

      return () => {
        this.stateListener = null
      }
    })
    constructor(options?: { dialTarget?: () => unknown }) {
      ;(this as { dialTarget?: unknown }).dialTarget = options?.dialTarget
      gatewayMocks.instances.push(this as never)
    }
  }
}))
vi.mock('@/store/session', () => ({
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))
// A redial lazily imports this; a stub keeps it from waiting on module loading under fake timers.
vi.mock('@/store/session-states', () => ({
  reconcileBusyStatesOnReconnect: vi.fn(),
  resetRouteOwnedTileRuntimeBindings: vi.fn(),
  resetTileRuntimeBindings: vi.fn()
}))

const {
  activeGateway,
  closeSecondaryGateways,
  configureGatewayRegistry,
  dispatchPrimaryServerRequest,
  ensureGatewayForProfile,
  openGatewayForAgent,
  pruneSecondaryGateways,
  retainGatewayForAgent,
  retainGatewayForSessionTurn,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} = await import('./gateway')

function installDesktop(stub: Record<string, unknown>): void {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = stub
}

beforeEach(() => {
  gatewayMocks.connect.mockReset().mockResolvedValue(undefined) // a refused dial must not outlive its test
  configureGatewayRegistry({ onEvent: vi.fn() } as never)
  setPrimaryGateway({ connectionState: 'open' } as never, 'default')
})

afterEach(() => {
  closeSecondaryGateways()
  gatewayMocks.instances.length = 0
  vi.clearAllMocks()
  vi.restoreAllMocks()
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('ensureGatewayForProfile — secondary connect failure surfaces (#81094)', () => {
  it('rethrows the dial failure instead of activating a closed socket', async () => {
    const getConnection = vi.fn(async ({ profile }: { profile: string }) => ({
      authMode: 'token',
      baseUrl: `https://${profile}.invalid`,
      mode: 'local',
      profile,
      token: 'fake-test-token',
      wsUrl: `wss://${profile}.invalid/ws`
    }))

    installDesktop({ getConnection })

    // First activation succeeds so the entry exists.
    await ensureGatewayForProfile('work')

    const live = activeGateway()

    expect(live).toBeTruthy()

    // The socket then dies (backend restart): state flips to closed, so the
    // next activation must re-dial instead of reusing the dead socket.
    ;(live as unknown as { connectionState: string }).connectionState = 'closed'
    gatewayMocks.connect.mockRejectedValue(new Error('backend unreachable'))

    await expect(ensureGatewayForProfile('work')).rejects.toThrow('backend unreachable')

    // The failed switch must NOT fall through to setActive() with a closed
    // socket: the active gateway is still the previously-live one, never the
    // dead entry that just failed to dial.
    const stillActive = activeGateway()

    expect(stillActive).toBe(live)
    expect(gatewayMocks.instances).toHaveLength(1)
  })

  it('releases the activation lease when the first dial is rejected so pruning disposes it', async () => {
    const getConnection = vi.fn(async ({ profile }: { profile: string }) => ({
      authMode: 'token',
      baseUrl: `https://${profile}.invalid`,
      mode: 'local',
      profile,
      token: 'fake-test-token',
      wsUrl: `wss://${profile}.invalid/ws`
    }))

    installDesktop({ getConnection })
    gatewayMocks.connect.mockRejectedValue(new Error('backend unreachable'))

    await expect(ensureGatewayForProfile('work')).rejects.toThrow('backend unreachable')

    pruneSecondaryGateways(new Set())

    expect(gatewayMocks.instances[0].close).toHaveBeenCalledTimes(1)
  })

  it('keeps the reconnect schedule armed so transient failures still self-heal', async () => {
    vi.useFakeTimers()

    let failFirst = true

    const getConnection = vi.fn(async ({ profile }: { profile: string }) => ({
      authMode: 'token',
      baseUrl: `https://${profile}.invalid`,
      mode: 'local',
      profile,
      token: 'fake-test-token',
      wsUrl: `wss://${profile}.invalid/ws`
    }))

    installDesktop({ getConnection })

    gatewayMocks.connect.mockImplementation(async () => {
      if (failFirst) {
        throw new Error('backend unreachable')
      }
    })

    await expect(ensureGatewayForProfile('work')).rejects.toThrow('backend unreachable')

    // The catch kept the reconnect schedule: exactly one backoff timer is armed
    // for the failed entry (transient failures still self-heal).
    expect(vi.getTimerCount()).toBe(1)

    // Backoff fires → reconnect dials again → succeeds → socket opens.
    failFirst = false
    await vi.runAllTimersAsync()
    expect(gatewayMocks.instances[0].connectionState).toBe('open')
  })
})

describe('connection-scoped dial failure identity (#95421)', () => {
  it('logs the route scope while preserving the original dial error', async () => {
    const dialError = new Error('backend unreachable')

    const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      authMode: 'token',
      connectionId,
      profile,
      wsUrl: `wss://${connectionId}.invalid/ws`
    }))

    installDesktop({ getConnectionFor })
    gatewayMocks.connect.mockRejectedValue(dialError)

    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    try {
      await expect(openGatewayForAgent('work', 'default')).rejects.toBe(dialError)
      await expect(openGatewayForAgent('homelab', 'default')).rejects.toBe(dialError)

      const messages = errorSpy.mock.calls.map(args => args.slice(0, -1).join(' '))

      expect(messages).toHaveLength(2)
      expect(new Set(messages).size).toBe(2)
      expect(messages.join(' ')).not.toContain('wss://')

      for (const args of errorSpy.mock.calls) {
        expect(args.at(-1)).toBe(dialError)
      }
    } finally {
      errorSpy.mockRestore()
    }
  })
})

describe('profile switch mid-WS-handshake (#92434 close-candidate pin)', () => {
  // Reported shape: Bot ↔ Default switching killed the socket until an app
  // restart. The activation-epoch guard (applyActive) + open-socket-publish
  // rule mean a switch-back that lands while the outgoing switch's handshake
  // is still pending must win the route, and the late-completing dial must
  // neither steal the foreground nor leave its socket permanently broken.
  it('a switch-back during a pending handshake wins; the late dial neither steals the route nor breaks the socket', async () => {
    const getConnection = vi.fn(async ({ profile }: { profile: string }) => ({
      authMode: 'token',
      baseUrl: `https://${profile}.invalid`,
      mode: 'local',
      profile,
      token: 'fake-test-token',
      wsUrl: `wss://${profile}.invalid/ws`
    }))

    installDesktop({ getConnection })

    let releaseDial: () => void = () => undefined

    gatewayMocks.connect.mockImplementation(
      () =>
        new Promise<void>(resolve => {
          releaseDial = resolve
        })
    )

    // 1. Default → Bot: the secondary's WS handshake starts and stays pending.
    const botActivation = ensureGatewayForProfile('bot')

    await vi.waitFor(() => expect(gatewayMocks.connect).toHaveBeenCalledTimes(1))

    // 2. The user switches back to Default while that handshake is mid-flight.
    await ensureGatewayForProfile('default')

    const primary = activeGateway()

    expect(primary).toBeTruthy()

    // 3. The Bot handshake completes AFTER the switch-back.
    releaseDial()
    await botActivation

    // The stale activation must not steal the foreground route (epoch guard).
    expect(activeGateway()).toBe(primary)

    // 4. No permanent break: switching to Bot again activates the (already
    // open) socket — no app restart, no duplicate socket/serve.
    await ensureGatewayForProfile('bot')

    expect(activeGateway()).toBe(gatewayMocks.instances[0])
    expect(gatewayMocks.instances[0].connectionState).toBe('open')
    expect(gatewayMocks.instances).toHaveLength(1)
  })
})

describe('secondary connection timeout (#93454)', () => {
  it("rejects instead of hanging forever when openSecondary's getConnection() wedges", async () => {
    // Repro: desktop.getConnection is an IPC round-trip into the main process
    // with no timeout of its own. A wedged main-process round-trip (e.g. a
    // stuck revalidation) hangs this await forever, latching
    // entry.connectPromise so every routed action against this secondary
    // (SSH terminal, messaging DELETE, session send, …) never settles either.
    vi.useFakeTimers()

    let callCount = 0

    const getConnection = vi.fn(({ profile }: { profile: string }) => {
      callCount += 1

      // First call is sharedPrimaryRoute's probe — resolves fast, not the
      // shared primary. Every call after (openSecondary's actual dial) wedges.
      if (callCount === 1) {
        return Promise.resolve({ sharedPrimary: false })
      }

      return new Promise(() => undefined)
    })

    installDesktop({ getConnection })

    const pending = expect(ensureGatewayForProfile('work')).rejects.toThrow('Timed out connecting to profile "work"')

    // Advance past the internal reconnect-attempt timeout (20s) — the stalled
    // await must reject instead of hanging forever.
    await vi.advanceTimersByTimeAsync(20_000)
    await pending
  })

  it('fails the switch when the shared-primary route lookup wedges, without dialing a second socket', async () => {
    // A local profile rides the primary's one multiplexing gateway: main
    // answers its route with `sharedPrimary: true`, typically while the
    // primary is still cold-booting. Reading a timed-out lookup as "not
    // shared" dialed a secondary whose own getConnection waited another 20 s
    // and then joined the same in-flight boot — a second WebSocket to the
    // shared process (#120005), or a second 20 s wait the user watched.
    vi.useFakeTimers()

    const getConnection = vi.fn(() => new Promise(() => undefined))

    installDesktop({ getConnection })

    let outcome = 'pending'

    const pending = ensureGatewayForProfile('work').then(
      () => {
        outcome = 'resolved'
      },
      (error: Error) => {
        outcome = error.message
      }
    )

    await vi.advanceTimersByTimeAsync(20_000)
    await pending

    expect(outcome).toBe('Timed out resolving the shared-primary route for profile "work"')
    expect(getConnection).toHaveBeenCalledTimes(1)
    expect(gatewayMocks.instances).toHaveLength(0)
  })

  it('surfaces a rejected shared-primary route lookup instead of retrying it as a secondary dial', async () => {
    const getConnection = vi.fn(async () => {
      throw new Error('Hermes gateway did not start')
    })

    installDesktop({ getConnection })

    await expect(ensureGatewayForProfile('work')).rejects.toThrow('Hermes gateway did not start')
    expect(getConnection).toHaveBeenCalledTimes(1)
    expect(gatewayMocks.instances).toHaveLength(0)
  })

  it('waits out a slow registry bring-up instead of failing the dial at the reconnect budget', async () => {
    // A registry route is not one IPC: it is a backend coming up on ANOTHER
    // machine — ssh connect, the platform/locate/version probes, the remote
    // spawn and its ready sentinel. Cold bring-ups measured 37-64 s against a
    // small VPS, so the reconnect-class budget rejected a dial that was still
    // arriving (~20 s later it landed anyway, and the user read the toast as a
    // failure).
    vi.useFakeTimers()

    try {
      let release: () => void = () => undefined

      const getConnectionFor = vi.fn(
        () =>
          new Promise(resolve => {
            release = () =>
              resolve({
                authMode: 'token',
                connectionId: 'homelab',
                profile: 'default',
                wsUrl: 'wss://homelab.invalid/ws'
              })
          })
      )

      installDesktop({ getConnectionFor })

      // The #92434 pin above leaves gatewayMocks.connect latched on a
      // never-resolving mockImplementation; restore the resolving dial.
      gatewayMocks.connect.mockImplementation(async () => undefined)

      let outcome = 'pending'

      const dial = openGatewayForAgent('homelab', 'default').then(
        () => {
          outcome = 'resolved'
        },
        (error: Error) => {
          outcome = error.message
        }
      )

      await vi.advanceTimersByTimeAsync(60_000)
      expect(outcome).toBe('pending')

      release()
      await dial

      expect(outcome).toBe('resolved')
      expect(gatewayMocks.instances[0].connectionState).toBe('open')
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('a legacy secondary speaks for one connection', () => {
  it('declares for the connection its requests are tagged with, not the one its profile route resolved to', async () => {
    installDesktop({
      getConnection: vi.fn(async ({ profile }: { profile: string }) => ({
        authMode: 'token',
        baseUrl: 'https://spark.invalid',
        connectionId: 'spark',
        mode: 'remote',
        profile,
        token: 'fake-test-token',
        wsUrl: 'wss://spark.invalid/ws'
      }))
    })

    const onServerRequest = vi.fn()

    configureGatewayRegistry({ onEvent: vi.fn(), onServerRequest } as never)
    await ensureGatewayForProfile('work')

    const [secondary] = gatewayMocks.instances

    secondary!.requestHandler!({ id: 'srq-1', method: 'device.authorize', params: {} })

    const tagged = onServerRequest.mock.calls[0]![0].connectionId ?? null

    expect(secondary!.dialTarget!()?.connectionId ?? null).toBe(tagged)
  })
})

it("tags a request with the gateway its own socket dialled, on a pooled socket and on the window's", async () => {
  const onServerRequest = vi.fn()
  const deviceTargets = () => onServerRequest.mock.calls.map(([request]) => request.deviceTarget?.target)
  let target = 'first'

  configureGatewayRegistry({ onEvent: vi.fn(), onServerRequest } as never)
  installDesktop({
    getConnectionFor: vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      authMode: 'token',
      baseUrl: 'https://spark.invalid',
      connectionId,
      deviceTarget: { connectionId: 'spark', target },
      mode: 'remote',
      profile,
      token: 'fake-test-token',
      wsUrl: 'wss://spark.invalid/ws'
    }))
  })
  await openGatewayForAgent('spark', 'work')
  target = 'second'
  gatewayMocks.instances[0]!.requestHandler!({ id: 'srq-1', method: 'device.authorize', params: {} })
  expect(deviceTargets()).toEqual(['first'])

  try {
    const deviceTarget = { connectionId: 'spark', target: 'window' }

    setPrimaryGatewayConnection({ connectionId: 'spark', deviceTarget, mode: 'remote' })
    dispatchPrimaryServerRequest({ id: 'srq-2', method: 'device.authorize', params: {} } as never, 'work')
    // A route that names no saved connection still says which one its address was.
    setPrimaryGatewayConnection({ deviceTarget, mode: 'remote' })
    dispatchPrimaryServerRequest({ id: 'srq-3', method: 'device.authorize', params: {} } as never, 'work')
    expect(deviceTargets()).toEqual(['first', 'window', 'window'])
  } finally {
    setPrimaryGatewayConnection(null)
  }
})

describe('server→client request routing without a registry handler (#112791)', () => {
  it('answers -32601 when the registry has no onServerRequest, and forwards with the profile when it does', () => {
    const request = { fail: vi.fn(), id: 'srq-1', method: 'clarify', params: { session_id: 's1' }, respond: vi.fn() }

    // beforeEach configured a registry with onEvent only: nobody can answer,
    // so the handler declines (false) and the channel answers -32601 now
    // instead of the backend waiting out its deadline.
    expect(dispatchPrimaryServerRequest(request as never, 'default')).toBe(false)
    expect(request.fail).not.toHaveBeenCalled()

    const onServerRequest = vi.fn()

    configureGatewayRegistry({ onEvent: vi.fn(), onServerRequest } as never)
    expect(dispatchPrimaryServerRequest(request as never, 'work')).toBe(true)
    expect(request.fail).not.toHaveBeenCalled()
    expect(onServerRequest).toHaveBeenCalledTimes(1)
    expect(onServerRequest).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'srq-1', method: 'clarify', profile: 'work' })
    )
  })
})

describe('secondary reconnect backoff (#83134)', () => {
  const installWork = (): void =>
    installDesktop({
      getConnection: vi.fn(async ({ profile }: { profile: string }) => ({
        authMode: 'token',
        baseUrl: `https://${profile}.invalid`,
        mode: 'local',
        profile,
        token: 'fake-test-token',
        wsUrl: `wss://${profile}.invalid/ws`
      }))
    })

  it('climbs the ladder while the backend stays down after a stable session', async () => {
    vi.useFakeTimers()
    vi.spyOn(Math, 'random').mockReturnValue(0.5) // deterministic ladder: 150/300/600/…
    installWork()

    await ensureGatewayForProfile('work')
    const socket = gatewayMocks.instances[0]

    // A session that lived well past the stable-open window, then the backend dies.
    await vi.advanceTimersByTimeAsync(6_000)
    gatewayMocks.connect.mockRejectedValue(new Error('connection refused'))
    socket.emitState('closed')

    // Every redial is refused ('connecting' → 'error'). A refused dial never
    // opened, so it must not look like a stable session and reset the ladder.
    await vi.advanceTimersByTimeAsync(12_000)

    // Ladder from attempt 0: ≤ ~8 dials in 12 s; a reset-per-failure loop makes ~40+.
    // Deterministic ladder 150/300/…/4800 ms ⇒ 6–7 redials in 12 s: alive, but climbing.
    expect(gatewayMocks.connect.mock.calls.length).toBeGreaterThanOrEqual(5)
    expect(gatewayMocks.connect.mock.calls.length).toBeLessThanOrEqual(10)
  })

  it('treats an accept-then-close socket as a failed attempt', async () => {
    vi.useFakeTimers()
    vi.spyOn(Math, 'random').mockReturnValue(0.5)
    installWork()
    gatewayMocks.connect.mockResolvedValue(undefined)

    await ensureGatewayForProfile('work')

    // Each redial "succeeds" and the socket dies 100 ms later, forever.
    gatewayMocks.connect.mockImplementation(async () => {
      const socket = gatewayMocks.instances.at(-1)!
      setTimeout(() => socket.emitState('closed'), 100)
    })
    gatewayMocks.instances[0].emitState('closed')

    await vi.advanceTimersByTimeAsync(12_000)

    // Deterministic ladder 150/300/…/4800 ms ⇒ 6–7 redials in 12 s: alive, but climbing.
    expect(gatewayMocks.connect.mock.calls.length).toBeGreaterThanOrEqual(5)
    expect(gatewayMocks.connect.mock.calls.length).toBeLessThanOrEqual(10)
  })
})

describe('one saved connection, several profile scopes (ws-ticket mint rate)', () => {
  it('backs off per connection: sibling profile ladders do not each redial a gateway whose sockets keep dying', async () => {
    vi.useFakeTimers()
    vi.spyOn(Math, 'random').mockReturnValue(0.5) // deterministic ladder: 150/300/600/…/7500 ms
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    // Every dial reaches the machine (its ws-ticket is minted with the connection) and the socket dies.
    const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      authMode: 'oauth',
      connectionId,
      profile,
      wsUrl: `wss://${connectionId}.invalid/api/ws?ticket=t`
    }))

    // The renderer re-mints right before each connect: one fresh ticket per dial.
    const getGatewayWsUrlFor = vi.fn(
      async ({ connectionId }: { connectionId: string }) => `wss://${connectionId}.invalid/api/ws?ticket=fresh`
    )

    installDesktop({ getConnectionFor, getGatewayWsUrlFor })
    gatewayMocks.connect.mockRejectedValue(new Error('socket closed before open'))

    for (const profile of ['default', 'researcher', 'ops-bot']) {
      await expect(openGatewayForAgent('studio', profile)).rejects.toThrow('socket closed before open')
    }

    getGatewayWsUrlFor.mockClear()
    getConnectionFor.mockClear()
    await vi.advanceTimersByTimeAsync(60_000)

    // One ladder alone climbs to ~13 dials a minute; three independent ladders made ~39 (every dial
    // one ticket mint on the machine). Per connection the rate stays one ladder's.
    expect(getGatewayWsUrlFor.mock.calls.length).toBeGreaterThanOrEqual(4)
    expect(getGatewayWsUrlFor.mock.calls.length).toBeLessThanOrEqual(16)
  })
})

describe('a sleeping Hermes Cloud machine', () => {
  it('is never opened by a background open (hover prewarm, redial), only by the user', async () => {
    const { $connectionsRegistry } = await import('@/store/connection-registry-state')
    const { $fleetRoster } = await import('@/store/fleet-roster')

    $connectionsRegistry.set({
      connections: [
        { cloudAccountId: 'acct', cloudMachineId: 'm-sleep', id: 'night-owl', kind: 'cloud', label: 'Night owl' }
      ],
      primary: 'local',
      secureTokenStorage: true,
      version: 2
    } as never)
    $fleetRoster.set({
      agents: [],
      sources: [
        { connectionId: 'night-owl', error: 'connect-on-demand', kind: 'cloud', label: 'Night owl', reachable: true }
      ]
    })

    const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      authMode: 'oauth',
      connectionId,
      profile,
      wsUrl: `wss://${connectionId}.invalid/api/ws?ticket=t`
    }))

    installDesktop({ getConnectionFor, getGatewayWsUrlFor: vi.fn(async () => 'wss://night-owl.invalid/api/ws') })
    gatewayMocks.connect.mockRejectedValue(new Error('socket closed before open'))

    try {
      await expect(openGatewayForAgent('night-owl', 'default')).rejects.toThrow(/asleep/)
      expect(getConnectionFor).not.toHaveBeenCalled()
      expect(gatewayMocks.instances).toHaveLength(0)

      // The user's open goes through (and wakes it).
      await expect(openGatewayForAgent('night-owl', 'default', { spawnPriority: 'foreground' })).rejects.toThrow(
        'socket closed before open'
      )
      expect(getConnectionFor).toHaveBeenCalled()
    } finally {
      $connectionsRegistry.set(null)
      $fleetRoster.set(null)
    }
  })

  it('is never opened by a background retainGatewayForAgent either, only by a foreground retain', async () => {
    const { $connectionsRegistry } = await import('@/store/connection-registry-state')
    const { $fleetRoster } = await import('@/store/fleet-roster')

    $connectionsRegistry.set({
      connections: [
        { cloudAccountId: 'acct', cloudMachineId: 'm-sleep', id: 'night-owl', kind: 'cloud', label: 'Night owl' }
      ],
      primary: 'local',
      secureTokenStorage: true,
      version: 2
    } as never)
    $fleetRoster.set({
      agents: [],
      sources: [
        { connectionId: 'night-owl', error: 'connect-on-demand', kind: 'cloud', label: 'Night owl', reachable: true }
      ]
    })

    const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      authMode: 'oauth',
      connectionId,
      profile,
      wsUrl: `wss://${connectionId}.invalid/api/ws?ticket=t`
    }))

    installDesktop({ getConnectionFor, getGatewayWsUrlFor: vi.fn(async () => 'wss://night-owl.invalid/api/ws') })
    gatewayMocks.connect.mockRejectedValue(new Error('socket closed before open'))

    try {
      await expect(retainGatewayForAgent('night-owl', 'default')).rejects.toThrow(/asleep/)
      expect(getConnectionFor).not.toHaveBeenCalled()
      expect(gatewayMocks.instances).toHaveLength(0)

      // The user's own prompt turn dials (and wakes) it whatever its spawn priority.
      await expect(retainGatewayForSessionTurn('night-owl', 'default', 'session-1')).rejects.toThrow(
        'socket closed before open'
      )
      expect(getConnectionFor).toHaveBeenCalledTimes(1)

      await expect(retainGatewayForAgent('night-owl', 'default', { spawnPriority: 'foreground' })).rejects.toThrow(
        'socket closed before open'
      )
      expect(getConnectionFor).toHaveBeenCalledTimes(2)
    } finally {
      $connectionsRegistry.set(null)
      $fleetRoster.set(null)
    }
  })
})
