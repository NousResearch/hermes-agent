import { afterEach, describe, expect, it, vi } from 'vitest'

import { pooledDispatchProbeGuard, PooledDispatchProbeGuard } from './pooled-dispatch-policy'
import {
  ensureHealthyPooledRemoteBackendForDispatch,
  POOLED_DISPATCH_CONFIRM_MIN_TIMEOUT_MS,
  POOLED_REMOTE_DISPATCH_BUDGET_MS,
  POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS,
  POWER_RESUME_REVALIDATION_HOLDOFF_MS,
  REMOTE_LIVENESS_FAILURE_LIMIT,
  REMOTE_LIVENESS_FAILURE_WINDOW_MS,
  REMOTE_LIVENESS_TIMEOUT_MS,
  REMOTE_POOLED_LIVENESS_FAILURE_WINDOW_MS,
  RemoteLivenessTracker,
  RemoteRevalidationCoordinator,
  revalidatePooledRemoteBackends,
  revalidateRemoteConnection
} from './remote-liveness'

// The renderer's bound on the WebSocket-URL IPC that waits on this gate
// (RECONNECT_ATTEMPT_TIMEOUT_MS, src/lib/with-timeout.ts; outside this tsconfig).
const RECONNECT_ATTEMPT_TIMEOUT_MS = 20_000

describe('RemoteLivenessTracker', () => {
  it('requires consecutive failures before resetting a connection', () => {
    const tracker = new RemoteLivenessTracker()

    for (let failures = 1; failures < REMOTE_LIVENESS_FAILURE_LIMIT; failures += 1) {
      expect(tracker.recordFailure('https://gateway.example.com')).toEqual({ failures, shouldReset: false })
    }

    expect(tracker.recordFailure('https://gateway.example.com')).toEqual({
      failures: REMOTE_LIVENESS_FAILURE_LIMIT,
      shouldReset: true
    })
  })

  it('clears a failure streak after a successful probe', () => {
    const tracker = new RemoteLivenessTracker()

    tracker.recordFailure('https://gateway.example.com')
    tracker.recordFailure('https://gateway.example.com')
    tracker.recordSuccess('https://gateway.example.com')

    expect(tracker.recordFailure('https://gateway.example.com')).toEqual({ failures: 1, shouldReset: false })
  })

  it('tracks different gateways independently', () => {
    const tracker = new RemoteLivenessTracker(2)

    expect(tracker.recordFailure('https://one.example.com')).toEqual({ failures: 1, shouldReset: false })
    expect(tracker.recordFailure('https://two.example.com')).toEqual({ failures: 1, shouldReset: false })
    expect(tracker.recordFailure('https://one.example.com')).toEqual({ failures: 2, shouldReset: true })
    expect(tracker.recordFailure('https://two.example.com')).toEqual({ failures: 2, shouldReset: true })
  })

  it('clears only the successful gateway streak', () => {
    const tracker = new RemoteLivenessTracker(3)

    tracker.recordFailure('https://one.example.com')
    tracker.recordFailure('https://two.example.com')
    tracker.recordSuccess('https://one.example.com')

    expect(tracker.recordFailure('https://one.example.com')).toEqual({ failures: 1, shouldReset: false })
    expect(tracker.recordFailure('https://two.example.com')).toEqual({ failures: 2, shouldReset: false })
  })

  it('does not accumulate isolated failures across separate reconnect episodes', () => {
    let now = 0
    const tracker = new RemoteLivenessTracker(3, REMOTE_LIVENESS_FAILURE_WINDOW_MS, () => now)

    expect(tracker.recordFailure('https://gateway.example.com')).toEqual({ failures: 1, shouldReset: false })
    now += REMOTE_LIVENESS_FAILURE_WINDOW_MS + 1
    expect(tracker.recordFailure('https://gateway.example.com')).toEqual({ failures: 1, shouldReset: false })
  })

  it('clears all failure streaks when the connection state resets', () => {
    const tracker = new RemoteLivenessTracker(3)

    tracker.recordFailure('https://one.example.com')
    tracker.recordFailure('https://two.example.com')
    tracker.clear()

    expect(tracker.recordFailure('https://one.example.com')).toEqual({ failures: 1, shouldReset: false })
    expect(tracker.recordFailure('https://two.example.com')).toEqual({ failures: 1, shouldReset: false })
  })

  it('starts a fresh streak after the reset threshold is consumed', () => {
    const tracker = new RemoteLivenessTracker(1)

    expect(tracker.recordFailure('https://gateway.example.com')).toEqual({ failures: 1, shouldReset: true })
    expect(tracker.recordFailure('https://gateway.example.com')).toEqual({ failures: 1, shouldReset: true })
  })

  it('rejects invalid failure limits', () => {
    expect(() => new RemoteLivenessTracker(0)).toThrow(/positive integer/i)
    expect(() => new RemoteLivenessTracker(1.5)).toThrow(/positive integer/i)
    expect(() => new RemoteLivenessTracker(1, 0)).toThrow(/window must be positive/i)
  })
})

describe('RemoteRevalidationCoordinator', () => {
  it('coalesces simultaneous probes for the same cached connection', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const connection = Promise.resolve({ baseUrl: 'https://gateway.example.com' })
    let resolveProbe: (value: string) => void = () => undefined

    const probe = vi.fn(
      () =>
        new Promise<string>(resolve => {
          resolveProbe = resolve
        })
    )

    const first = coordinator.run(connection, probe)
    const second = coordinator.run(connection, probe)
    const third = coordinator.run(connection, probe)

    await Promise.resolve()

    expect(second).toBe(first)
    expect(third).toBe(first)
    expect(probe).toHaveBeenCalledOnce()

    resolveProbe('healthy')
    await expect(Promise.all([first, second, third])).resolves.toEqual(['healthy', 'healthy', 'healthy'])
  })

  it('runs a fresh probe after the prior one settles', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const connection = Promise.resolve({ baseUrl: 'https://gateway.example.com' })
    const probe = vi.fn().mockResolvedValue('healthy')

    await coordinator.run(connection, probe)
    await coordinator.run(connection, probe)

    expect(probe).toHaveBeenCalledTimes(2)
  })

  it('does not coalesce different cached connections', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const probe = vi.fn().mockResolvedValue('healthy')

    await Promise.all([coordinator.run(Promise.resolve('one'), probe), coordinator.run(Promise.resolve('two'), probe)])

    expect(probe).toHaveBeenCalledTimes(2)
  })

  it('cleans up a rejected probe so it can be retried', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const connection = Promise.resolve({ baseUrl: 'https://gateway.example.com' })
    const probe = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce('healthy')

    await expect(coordinator.run(connection, probe)).rejects.toThrow('offline')
    await expect(coordinator.run(connection, probe)).resolves.toBe('healthy')
    expect(probe).toHaveBeenCalledTimes(2)
  })
})

describe('revalidateRemoteConnection', () => {
  function harness(overrides: Record<string, unknown> = {}) {
    const connection = { baseUrl: 'https://gateway.example.com/', mode: 'remote' }
    const connectionPromise = Promise.resolve(connection)
    const current = { promise: connectionPromise as null | Promise<typeof connection> }
    const log = vi.fn()
    const probe = vi.fn().mockResolvedValue({ ok: true })
    const resetConnection = vi.fn()
    const tracker = new RemoteLivenessTracker()

    return {
      connectionPromise,
      current,
      log,
      options: {
        connectionPromise,
        currentConnectionPromise: () => current.promise,
        log,
        probe,
        resetConnection,
        tracker,
        ...overrides
      },
      probe,
      resetConnection,
      tracker
    }
  }

  it('probes the normalized status URL with the production timeout', async () => {
    const test = harness()

    await expect(revalidateRemoteConnection(test.options)).resolves.toEqual({ ok: true, rebuilt: false })
    expect(test.probe).toHaveBeenCalledWith(
      expect.objectContaining({ baseUrl: 'https://gateway.example.com/' }),
      '/api/status',
      {
        timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS
      }
    )
    expect(test.resetConnection).not.toHaveBeenCalled()
  })

  it('keeps failures one and two, then resets on the third failure', async () => {
    const probe = vi.fn().mockRejectedValue(new Error('offline'))
    const test = harness({ probe })

    await expect(revalidateRemoteConnection(test.options)).resolves.toEqual({ ok: true, rebuilt: false })
    await expect(revalidateRemoteConnection(test.options)).resolves.toEqual({ ok: true, rebuilt: false })
    await expect(revalidateRemoteConnection(test.options)).resolves.toEqual({ ok: true, rebuilt: true })

    expect(probe).toHaveBeenCalledTimes(3)
    expect(test.resetConnection).toHaveBeenCalledOnce()
    expect(test.log).toHaveBeenNthCalledWith(1, expect.stringContaining('(1/3)'))
    expect(test.log).toHaveBeenNthCalledWith(2, expect.stringContaining('(2/3)'))
    expect(test.log).toHaveBeenLastCalledWith(expect.stringContaining('dropping stale connection'))
  })

  it('ignores a late failed probe after the cached connection is replaced', async () => {
    let rejectProbe: (error: Error) => void = () => undefined

    const probe = vi.fn(
      () =>
        new Promise((_resolve, reject) => {
          rejectProbe = reject
        })
    )

    const test = harness({ probe })
    const pending = revalidateRemoteConnection(test.options)

    await Promise.resolve()
    test.current.promise = Promise.resolve({ baseUrl: 'https://new.example.com', mode: 'remote' })
    rejectProbe(new Error('old connection failed'))

    await expect(pending).resolves.toEqual({ ok: true, rebuilt: false })
    expect(test.resetConnection).not.toHaveBeenCalled()
    expect(test.log).not.toHaveBeenCalled()
    expect(test.tracker.recordFailure('https://gateway.example.com')).toEqual({ failures: 1, shouldReset: false })
  })

  it('does not probe a local, rejected, or already replaced connection', async () => {
    const replaced = harness()

    replaced.current.promise = null
    await expect(revalidateRemoteConnection(replaced.options)).resolves.toEqual({ ok: true, rebuilt: false })
    expect(replaced.probe).not.toHaveBeenCalled()

    const localConnection = { baseUrl: 'http://127.0.0.1:3000', mode: 'local' }
    const localPromise = Promise.resolve(localConnection)

    const local = harness({
      connectionPromise: localPromise,
      currentConnectionPromise: () => localPromise
    })

    await expect(revalidateRemoteConnection(local.options)).resolves.toEqual({ ok: true, rebuilt: false })
    expect(local.probe).not.toHaveBeenCalled()

    const rejectedPromise = Promise.reject(new Error('boot failed'))

    const rejected = harness({
      connectionPromise: rejectedPromise,
      currentConnectionPromise: () => rejectedPromise
    })

    await expect(revalidateRemoteConnection(rejected.options)).resolves.toEqual({ ok: true, rebuilt: false })
    expect(rejected.probe).not.toHaveBeenCalled()
  })

  it('keeps the process primary when forced recovery targets another window route', async () => {
    const other = harness({ force: true, matchesForcedTarget: () => false })

    await expect(revalidateRemoteConnection(other.options)).resolves.toEqual({ ok: true, rebuilt: false })
    expect(other.resetConnection).not.toHaveBeenCalled()
    expect(other.probe).not.toHaveBeenCalled()

    const same = harness({ force: true, matchesForcedTarget: () => true })

    await expect(revalidateRemoteConnection(same.options)).resolves.toEqual({ ok: true, rebuilt: true })
    expect(same.resetConnection).toHaveBeenCalledOnce()
  })

  it('drops a cached remote descriptor immediately when forced without trusting public /api/status', async () => {
    const test = harness({ force: true })

    await expect(revalidateRemoteConnection(test.options)).resolves.toEqual({ ok: true, rebuilt: true })
    expect(test.probe).not.toHaveBeenCalled()
    expect(test.resetConnection).toHaveBeenCalledOnce()

    const localConnection = { baseUrl: 'http://127.0.0.1:3000', mode: 'local' }
    const localPromise = Promise.resolve(localConnection)
    const local = harness({ connectionPromise: localPromise, currentConnectionPromise: () => localPromise, force: true })

    await expect(revalidateRemoteConnection(local.options)).resolves.toEqual({ ok: true, rebuilt: false })
    expect(local.resetConnection).not.toHaveBeenCalled()
  })
})

describe('ensureHealthyPooledRemoteBackendForDispatch', () => {
  afterEach(() => {
    pooledDispatchProbeGuard.resetForTests()
  })

  it('covers quiet-box cold-start and stays below the power-resume holdoff', () => {
    expect(POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS).toBeGreaterThanOrEqual(REMOTE_LIVENESS_TIMEOUT_MS)
    expect(POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS).toBeGreaterThanOrEqual(8_000)
    expect(POWER_RESUME_REVALIDATION_HOLDOFF_MS).toBeGreaterThan(POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS)
  })

  it('returns a healthy cached descriptor without retiring or reconnecting', async () => {
    const healthy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const connectionPromise = Promise.resolve(healthy)
    const retire = vi.fn()
    const reconnect = vi.fn()
    const probe = vi.fn().mockResolvedValue({ ok: true })

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise,
        currentConnectionPromise: () => connectionPromise,
        probe,
        reconnect,
        retire
      })
    ).resolves.toBe(healthy)

    expect(probe).toHaveBeenCalledWith(healthy, '/api/health', {
      timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS
    })
    expect(retire).not.toHaveBeenCalled()
    expect(reconnect).not.toHaveBeenCalled()
  })

  it('retires a dead cached descriptor and gives dispatch the replacement', async () => {
    const stale = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const replacement = { baseUrl: 'http://127.0.0.1:53968', mode: 'remote' }
    const stalePromise = Promise.resolve(stale)
    let currentPromise: Promise<typeof stale> | null = stalePromise

    const retire = vi.fn(async () => {
      currentPromise = null
    })

    const reconnect = vi.fn(async () => {
      currentPromise = Promise.resolve(replacement)

      return replacement
    })

    const probe = vi.fn(async connection => {
      if (connection === stale) {
        throw new Error('connect ECONNREFUSED 127.0.0.1:49525')
      }
    })

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: stalePromise,
        currentConnectionPromise: () => currentPromise,
        probe,
        reconnect,
        retire
      })
    ).resolves.toBe(replacement)

    expect(probe).toHaveBeenCalledWith(stale, '/api/health', {
      timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS
    })
    expect(retire).toHaveBeenCalledOnce()
    expect(reconnect).toHaveBeenCalledOnce()
  })

  it('falls back to /api/status when /api/health returns 404 on older backends', async () => {
    const legacy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const legacyPromise = Promise.resolve(legacy)

    const retire = vi.fn()
    const reconnect = vi.fn()

    const probe = vi.fn(async (_connection, path) => {
      if (path === '/api/health') {
        throw new Error('404: Not Found')
      }
    })

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: legacyPromise,
        currentConnectionPromise: () => legacyPromise,
        probe,
        reconnect,
        retire
      })
    ).resolves.toBe(legacy)

    expect(probe).toHaveBeenCalledWith(legacy, '/api/status', {
      timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS
    })
    expect(retire).not.toHaveBeenCalled()
    expect(reconnect).not.toHaveBeenCalled()
  })

  it('keeps a descriptor whose missed probe is answered by a fresh-socket confirmation', async () => {
    const healthy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const connectionPromise = Promise.resolve(healthy)
    const retire = vi.fn()
    const reconnect = vi.fn()
    const log = vi.fn()

    // The pooled probe rides a stalled keep-alive socket (#131765); only a
    // fresh socket reaches the healthy forward.
    const probe = vi.fn(async (_connection: unknown, _path: string, options: { freshSocket?: boolean }) => {
      if (!options.freshSocket) {
        throw Object.assign(new Error('socket hang up'), { code: 'ECONNRESET' })
      }

      return { ok: true }
    })

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        confirmDelay: async () => {},
        connectionPromise,
        currentConnectionPromise: () => connectionPromise,
        log,
        probe,
        reconnect,
        retire
      })
    ).resolves.toBe(healthy)

    expect(probe).toHaveBeenLastCalledWith(healthy, '/api/health', {
      timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS,
      freshSocket: true
    })
    expect(retire).not.toHaveBeenCalled()
    expect(reconnect).not.toHaveBeenCalled()
    expect(log).toHaveBeenCalledWith(expect.stringContaining('socket hang up; errno ECONNRESET'))
  })

  it.each([
    // [pause before the confirmation, confirmation timeout the gate must give]
    [1_500, POOLED_REMOTE_DISPATCH_BUDGET_MS - 11_500],
    // A slow pause would leave less than a real liveness window: floor it.
    [6_000, POOLED_DISPATCH_CONFIRM_MIN_TIMEOUT_MS]
  ])('fits a slow miss + confirmation into the WebSocket-mint budget (pause %ims)', async (pauseMs, expectedMs) => {
    const healthy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    let clock = 0

    // A slow SSH bring-up resolves the descriptor 30s in; that is not the gate's time.
    const connectionPromise = Promise.resolve().then(() => {
      clock += 30_000

      return healthy
    })

    let confirmTimeoutMs = 0

    // Worst case: the pooled probe burns its full timeout before failing.
    const probe = vi.fn(
      async (_connection: unknown, _path: string, options: { freshSocket?: boolean; timeoutMs: number }) => {
        if (!options.freshSocket) {
          clock += options.timeoutMs

          throw new Error(`Timed out connecting to Hermes backend after ${options.timeoutMs}ms`)
        }

        confirmTimeoutMs = options.timeoutMs

        return { ok: true }
      }
    )

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        confirmDelay: async () => {
          clock += pauseMs
        },
        connectionPromise,
        currentConnectionPromise: () => connectionPromise,
        now: () => clock,
        probe,
        reconnect: vi.fn(),
        retire: vi.fn()
      })
    ).resolves.toBe(healthy)

    expect(confirmTimeoutMs).toBe(expectedMs)
    expect(POOLED_REMOTE_DISPATCH_BUDGET_MS).toBeLessThan(RECONNECT_ATTEMPT_TIMEOUT_MS)
  })

  it('retires only after the fresh-socket confirmation also fails, naming both failures', async () => {
    const stale = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const replacement = { baseUrl: 'http://127.0.0.1:53968', mode: 'remote' }
    const stalePromise = Promise.resolve(stale)
    let currentPromise: Promise<typeof stale> | null = stalePromise

    const retire = vi.fn(async () => {
      currentPromise = null
    })

    const reconnect = vi.fn(async () => {
      currentPromise = Promise.resolve(replacement)

      return replacement
    })

    const probe = vi.fn(async () => {
      throw new Error('Timed out connecting to Hermes backend after 10000ms')
    })

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        confirmDelay: async () => {},
        connectionPromise: stalePromise,
        currentConnectionPromise: () => currentPromise,
        probe,
        reconnect,
        retire
      })
    ).resolves.toBe(replacement)

    expect(probe).toHaveBeenCalledTimes(2)
    expect(retire).toHaveBeenCalledOnce()
    expect(retire).toHaveBeenCalledWith(
      expect.objectContaining({ message: expect.stringContaining('confirmation on a fresh socket') })
    )
    expect(reconnect).toHaveBeenCalledOnce()
  })

  it('confirms an HTTP error that quotes ECONNREFUSED in its body instead of retiring the forward', async () => {
    const healthy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const connectionPromise = Promise.resolve(healthy)
    const retire = vi.fn()
    const reconnect = vi.fn()

    // The forward answered: a 503 whose body names a refused upstream is a
    // response, not a refused local port.
    const probe = vi.fn(async (_connection: unknown, _path: string, options: { freshSocket?: boolean }) => {
      if (!options.freshSocket) {
        throw Object.assign(new Error('503: {"detail":"connect ECONNREFUSED 127.0.0.1:8642"}'), { statusCode: 503 })
      }

      return { ok: true }
    })

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        confirmDelay: async () => {},
        connectionPromise,
        currentConnectionPromise: () => connectionPromise,
        probe,
        reconnect,
        retire
      })
    ).resolves.toBe(healthy)

    expect(probe).toHaveBeenCalledTimes(2)
    expect(retire).not.toHaveBeenCalled()
    expect(reconnect).not.toHaveBeenCalled()
  })

  it.each([
    // [the full-window confirmation outside the budget answers, retires]
    [true, 0],
    [false, 1]
  ])(
    'keeps the descriptor through a budget-cut confirmation timeout; a full-window confirmation decides (answers: %s)',
    async (fullWindowAnswers, retires) => {
      const healthy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
      const connectionPromise = Promise.resolve(healthy)
      const retire = vi.fn()
      const reconnect = vi.fn()
      const log = vi.fn()
      let clock = 0
      let calls = 0

      let releaseFullWindow = () => {}
      const fullWindow = new Promise<void>(resolve => (releaseFullWindow = resolve))

      // The pooled probe and the budget-cut confirmation run out their deadlines;
      // the third (full-window) probe is held until the dispatch has returned.
      const probe = vi.fn(
        async (_connection: unknown, _path: string, options: { freshSocket?: boolean; timeoutMs: number }) => {
          calls += 1

          if (calls === 3) {
            await fullWindow
          }

          clock += options.timeoutMs

          if (
            fullWindowAnswers &&
            options.freshSocket &&
            options.timeoutMs === POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS
          ) {
            return { ok: true }
          }

          throw new Error(`Timed out connecting to Hermes backend after ${options.timeoutMs}ms`)
        }
      )

      await expect(
        ensureHealthyPooledRemoteBackendForDispatch({
          confirmDelay: async () => {
            clock += 1_500
          },
          connectionPromise,
          currentConnectionPromise: () => connectionPromise,
          log,
          now: () => clock,
          probe,
          reconnect,
          retire
        })
      ).rejects.toThrow(/keeping descriptor/)

      await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(3))
      expect(retire).not.toHaveBeenCalled()
      releaseFullWindow()
      await vi.waitFor(() =>
        fullWindowAnswers
          ? expect(log).toHaveBeenCalledWith(expect.stringContaining('full-window confirmation answered'))
          : expect(retire).toHaveBeenCalledWith(
              expect.objectContaining({ message: expect.stringContaining('full-window confirmation') })
            )
      )
      expect(retire).toHaveBeenCalledTimes(retires)
      expect(probe).toHaveBeenLastCalledWith(healthy, '/api/health', {
        timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS,
        freshSocket: true
      })
      expect(reconnect).not.toHaveBeenCalled()
    }
  )

  it('does not let a stale full-window confirmation retire a descriptor a newer dispatch probe reached', async () => {
    const healthy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const connectionPromise = Promise.resolve(healthy)
    const retire = vi.fn()
    let clock = 0
    let calls = 0

    let releaseFullWindow = () => {}
    const fullWindow = new Promise<void>(resolve => (releaseFullWindow = resolve))

    // Calls 1-2: the first dispatch's probe and budget-cut confirmation time out.
    // Call 3: the detached full-window confirmation, held, then failing on its own
    // stalled socket. Call 4: a second dispatch's probe, which answers.
    const probe = vi.fn(async (_connection: unknown, _path: string, options: { timeoutMs: number }) => {
      calls += 1

      if (calls === 4) {
        return { ok: true }
      }

      if (calls === 3) {
        await fullWindow
      }

      clock += options.timeoutMs

      throw new Error(`Timed out connecting to Hermes backend after ${options.timeoutMs}ms`)
    })

    const dispatch = () =>
      ensureHealthyPooledRemoteBackendForDispatch({
        confirmDelay: async () => {
          clock += 1_500
        },
        connectionPromise,
        currentConnectionPromise: () => connectionPromise,
        now: () => clock,
        probe,
        reconnect: vi.fn(),
        retire
      })

    await expect(dispatch()).rejects.toThrow(/keeping descriptor/)
    await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(3))
    await expect(dispatch()).resolves.toBe(healthy)

    releaseFullWindow()
    // Let the detached confirmation settle (every probe here resolves at once).
    await new Promise(resolve => setTimeout(resolve, 20))

    expect(retire).not.toHaveBeenCalled()
  })

  it('does not re-probe a scope during cooldown after a timed-out dispatch', async () => {
    const stale = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const replacement = { baseUrl: 'http://127.0.0.1:53968', mode: 'remote' }
    const stalePromise = Promise.resolve(stale)
    let currentPromise: Promise<typeof stale> | null = stalePromise
    const guard = new PooledDispatchProbeGuard()

    const retire = vi.fn(async () => {
      currentPromise = null
    })

    const reconnect = vi.fn(async () => {
      currentPromise = Promise.resolve(replacement)

      return replacement
    })

    const probe = vi.fn(async () => {
      throw new Error('Timed out connecting to Hermes backend after 10000ms')
    })

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        confirmDelay: async () => undefined,
        connectionPromise: stalePromise,
        currentConnectionPromise: () => currentPromise,
        guard,
        probe,
        reconnect,
        retire,
        scopeKey: 'conn:hermes::atlas'
      })
    ).resolves.toBe(replacement)

    expect(probe).toHaveBeenCalledTimes(2)
    probe.mockClear()

    const nextPromise = Promise.resolve(replacement)
    currentPromise = nextPromise
    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: nextPromise,
        currentConnectionPromise: () => currentPromise,
        guard,
        probe,
        reconnect: vi.fn(),
        retire: vi.fn(),
        scopeKey: 'conn:hermes::atlas'
      })
    ).resolves.toBe(replacement)

    expect(probe).not.toHaveBeenCalled()
  })

  it('skips probing a cooled-down scope and keeps the cached descriptor', async () => {
    const healthy = { baseUrl: 'http://127.0.0.1:49525', mode: 'remote' }
    const connectionPromise = Promise.resolve(healthy)
    let now = 1_000
    const guard = new PooledDispatchProbeGuard({}, () => now)
    guard.recordFailure('conn:hermes::atlas')
    const probe = vi.fn()
    const retire = vi.fn()
    const reconnect = vi.fn()

    await expect(
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise,
        currentConnectionPromise: () => connectionPromise,
        guard,
        probe,
        reconnect,
        retire,
        scopeKey: 'conn:hermes::atlas'
      })
    ).resolves.toBe(healthy)

    expect(probe).not.toHaveBeenCalled()
    expect(retire).not.toHaveBeenCalled()
    expect(reconnect).not.toHaveBeenCalled()
  })
})

describe('revalidatePooledRemoteBackends', () => {
  interface TestRemoteConnection {
    authMode?: string
    baseUrl: string
    process?: unknown
    remoteBaseUrl?: null | string
  }

  const harness = (
    rawEntries: Array<[string, { process?: unknown; remoteBaseUrl?: null | string; authMode?: string }]>
  ) => {
    const entries: Array<[string, TestRemoteConnection & { connectionPromise: Promise<TestRemoteConnection> }]> =
      rawEntries.map(([profile, entry]) => {
        const connection = { ...entry, baseUrl: String(entry.remoteBaseUrl || '') }

        return [profile, { ...connection, connectionPromise: Promise.resolve(connection) }]
      })

    const unreachable = new Set<string>()
    const log = vi.fn()
    const stopBackend = vi.fn()

    const probe = vi.fn(async (connection: TestRemoteConnection) => {
      if ([...unreachable].some(base => connection.remoteBaseUrl?.startsWith(base))) {
        throw new Error('unreachable')
      }

      return {}
    })

    return {
      log,
      probe,
      stopBackend,
      unreachable,
      run: (tracker: RemoteLivenessTracker) =>
        revalidatePooledRemoteBackends({ entries, log, probe, stopBackend, tracker })
    }
  }

  it('probes only pooled entries backed by a remote host', async () => {
    const local = { process: {}, remoteBaseUrl: null }
    const spawning = { process: null, remoteBaseUrl: null }
    const remote = { process: null, remoteBaseUrl: 'https://remote.example.com' }

    const pool = harness([
      ['local', local],
      ['spawning', spawning],
      ['remote', remote]
    ])

    await pool.run(new RemoteLivenessTracker())

    expect(pool.probe).toHaveBeenCalledTimes(1)
    expect(pool.probe).toHaveBeenCalledWith(
      expect.objectContaining({ remoteBaseUrl: 'https://remote.example.com' }),
      '/api/status',
      { timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS }
    )
    expect(pool.stopBackend).not.toHaveBeenCalled()
  })

  it('passes the authenticated OAuth descriptor to the liveness probe', async () => {
    const remote = {
      process: null,
      remoteBaseUrl: 'https://remote.example.com',
      authMode: 'oauth'
    }

    const pool = harness([['oauth', remote]])

    await pool.run(new RemoteLivenessTracker())

    expect(pool.probe).toHaveBeenCalledWith(expect.objectContaining({ authMode: 'oauth' }), '/api/status', {
      timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS
    })
    expect(pool.stopBackend).not.toHaveBeenCalled()
  })

  it('drops a descriptor only after the shared failure limit', async () => {
    const pool = harness([['coder', { process: null, remoteBaseUrl: 'https://remote.example.com/' }]])
    pool.unreachable.add('https://remote.example.com')

    const tracker = new RemoteLivenessTracker()

    for (let attempt = 1; attempt < REMOTE_LIVENESS_FAILURE_LIMIT; attempt += 1) {
      await expect(pool.run(tracker)).resolves.toEqual({ dropped: [] })
      expect(pool.stopBackend).not.toHaveBeenCalled()
    }

    await expect(pool.run(tracker)).resolves.toEqual({ dropped: ['coder'] })
    expect(pool.stopBackend).toHaveBeenCalledWith('coder')
  })

  it('accumulates failures across probes minutes apart under the pooled failure window', async () => {
    // Regression test for #94381: the pool revalidation tick is driven by the
    // renderer's reconnect IPC, which fires minutes apart once the primary
    // connection is healthy — far beyond the primary's 60s failure window.
    // With that window a dead pooled descriptor's streak reset on every tick
    // and the drop path was never reached; the pool served ECONNRESETs until
    // app restart.
    const pool = harness([['coder', { process: null, remoteBaseUrl: 'https://remote.example.com' }]])
    pool.unreachable.add('https://remote.example.com')

    let now = 1_000_000

    const tracker = new RemoteLivenessTracker(
      REMOTE_LIVENESS_FAILURE_LIMIT,
      REMOTE_POOLED_LIVENESS_FAILURE_WINDOW_MS,
      () => now
    )

    for (let attempt = 1; attempt < REMOTE_LIVENESS_FAILURE_LIMIT; attempt += 1) {
      await expect(pool.run(tracker)).resolves.toEqual({ dropped: [] })
      expect(pool.stopBackend).not.toHaveBeenCalled()
      now += 4 * 60_000 // observed production cadence: ~4 minutes between probes
    }

    await expect(pool.run(tracker)).resolves.toEqual({ dropped: ['coder'] })
    expect(pool.stopBackend).toHaveBeenCalledWith('coder')
  })

  it('still resets a genuinely stale streak past the pooled window', async () => {
    const pool = harness([['coder', { process: null, remoteBaseUrl: 'https://remote.example.com' }]])
    pool.unreachable.add('https://remote.example.com')

    let now = 1_000_000

    const tracker = new RemoteLivenessTracker(
      REMOTE_LIVENESS_FAILURE_LIMIT,
      REMOTE_POOLED_LIVENESS_FAILURE_WINDOW_MS,
      () => now
    )

    // Two failures 20 minutes apart (beyond the pooled window): each must
    // count as a fresh streak of 1, not silently accumulate across outages.
    await expect(pool.run(tracker)).resolves.toEqual({ dropped: [] })
    now += 20 * 60_000
    await expect(pool.run(tracker)).resolves.toEqual({ dropped: [] })
    now += 4 * 60_000
    await expect(pool.run(tracker)).resolves.toEqual({ dropped: [] })
    expect(pool.stopBackend).not.toHaveBeenCalled()
  })

  it('clears the streak when the host answers again', async () => {
    const pool = harness([['coder', { process: null, remoteBaseUrl: 'https://remote.example.com' }]])
    const tracker = new RemoteLivenessTracker()

    pool.unreachable.add('https://remote.example.com')
    await pool.run(tracker)

    pool.unreachable.clear()
    await pool.run(tracker)

    pool.unreachable.add('https://remote.example.com')

    for (let attempt = 1; attempt < REMOTE_LIVENESS_FAILURE_LIMIT; attempt += 1) {
      await expect(pool.run(tracker)).resolves.toEqual({ dropped: [] })
    }

    expect(pool.stopBackend).not.toHaveBeenCalled()
    await expect(pool.run(tracker)).resolves.toEqual({ dropped: ['coder'] })
  })

  it('keeps a healthy sibling when another profile on a different host dies', async () => {
    const pool = harness([
      ['coder', { process: null, remoteBaseUrl: 'https://dead.example.com' }],
      ['writer', { process: null, remoteBaseUrl: 'https://live.example.com' }]
    ])

    pool.unreachable.add('https://dead.example.com')

    const tracker = new RemoteLivenessTracker()

    for (let attempt = 1; attempt < REMOTE_LIVENESS_FAILURE_LIMIT; attempt += 1) {
      await pool.run(tracker)
    }

    await expect(pool.run(tracker)).resolves.toEqual({ dropped: ['coder'] })
    expect(pool.stopBackend).toHaveBeenCalledTimes(1)
    expect(pool.stopBackend).toHaveBeenCalledWith('coder')
  })

  it('drops only matching pooled remote descriptors immediately when forced', async () => {
    const entries = new Map([
      ['conn:vps-a::default', { process: null, remoteBaseUrl: 'https://a.example.com' }],
      ['conn:vps-b::default', { process: null, remoteBaseUrl: 'https://b.example.com' }]
    ])
    const stopBackend = vi.fn()
    const probe = vi.fn().mockResolvedValue({ ok: true })

    const result = await revalidatePooledRemoteBackends({
      entries,
      force: true,
      log: vi.fn(),
      matchKey: key => key.startsWith('conn:vps-a::'),
      probe,
      stopBackend,
      tracker: new RemoteLivenessTracker()
    })

    expect(result).toEqual({ dropped: ['conn:vps-a::default'] })
    expect(probe).not.toHaveBeenCalled()
    expect(stopBackend).toHaveBeenCalledTimes(1)
    expect(stopBackend).toHaveBeenCalledWith('conn:vps-a::default')
  })
})
