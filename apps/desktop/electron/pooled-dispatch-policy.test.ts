import { describe, expect, it, onTestFinished, vi } from 'vitest'

import { evictConnectionCaches } from './connection-caches'
import { normalizeRegistry } from './connection-registry'
import { registryChanges } from './gateway-connections-store'
import {
  ensureHealthyPooledRemoteBackendForDispatch,
  InconclusiveDispatchProbeError,
  RemoteRevalidationCoordinator
} from './remote-liveness'

function pooled(profile: string, baseUrl = 'https://gateway.example/api', connectionId = 'cloud') {
  const descriptor = {
    baseUrl,
    connectionId,
    profile,
    authMode: 'token',
    token: 'test-session',
    headers: { 'CF-Access-Client-Id': 'client-a' }
  }

  const connectionPromise = Promise.resolve(descriptor)
  const currentConnectionPromise = vi.fn((): Promise<typeof descriptor> | null => connectionPromise)
  const replacement = { ...descriptor }
  const reconnect = vi.fn(async () => replacement)
  const retire = vi.fn()

  return {
    descriptor,
    replacement,
    options: { connectionPromise, currentConnectionPromise, reconnect, retire }
  }
}

describe('pooled remote dispatch', () => {
  it('shares a probe and confirmation on equivalent routes but returns each profile its own descriptor', async () => {
    const profiles = Array.from({ length: 50 }, (_, i) => pooled(`profile-${i}`))
    profiles.push(pooled('alias', 'https://gateway.example/api/', 'other-id'))

    const probe = vi.fn(async (_descriptor, _path, { freshSocket }) => {
      if (!freshSocket) {
        throw new Error('socket hang up')
      }
    })

    const confirmDelay = vi.fn(async () => {})

    const dispatch = ({ options }: ReturnType<typeof pooled>) =>
      ensureHealthyPooledRemoteBackendForDispatch({ ...options, probe, confirmDelay })

    const answers = await Promise.all(profiles.map(dispatch))
    expect(probe).toHaveBeenCalledTimes(2)
    expect(confirmDelay).toHaveBeenCalledOnce()
    profiles.forEach(({ descriptor }, index) => expect(answers[index]).toBe(descriptor))

    // A later dispatch must prove liveness again. Distinct SSH forwards and URL prefixes never share.
    await Promise.all([
      dispatch(profiles[0]),
      dispatch(pooled('prefix', 'https://gateway.example/other')),
      dispatch(pooled('ssh-a', 'http://127.0.0.1:4001', 'ssh')),
      dispatch(pooled('ssh-b', 'http://127.0.0.1:4002', 'ssh'))
    ])
    expect(probe).toHaveBeenCalledTimes(10)
  })

  const oauth = { authMode: 'oauth', token: null }

  it('probes the same OAuth connection separately when the session changes mid-flight', async () => {
    const first = pooled('first')
    const second = pooled('second')
    Object.assign(first.descriptor, oauth)
    Object.assign(second.descriptor, oauth)

    const original = Promise.withResolvers<void>()
    const changed = Promise.withResolvers<void>()
    let session = original

    const probe = vi.fn(() => session.promise)

    const dispatch = ({ options }: ReturnType<typeof pooled>) =>
      ensureHealthyPooledRemoteBackendForDispatch({ ...options, probe, confirmDelay: async () => {} })

    const pending = dispatch(first)
    await Promise.resolve()
    expect(probe).toHaveBeenCalledOnce()

    // The cookie jar or native bearer can change without a registry edit or a new connection ID.
    session = changed
    const next = dispatch(second)
    await Promise.resolve()
    expect(probe).toHaveBeenCalledTimes(2)

    changed.reject(new Error('403: Forbidden'))
    await expect(next).resolves.toBe(second.replacement)
    expect(second.options.retire).toHaveBeenCalledOnce()
    expect(second.options.reconnect).toHaveBeenCalledOnce()

    original.resolve()
    await expect(pending).resolves.toBe(first.descriptor)
    expect(first.options.retire).not.toHaveBeenCalled()
    expect(first.options.reconnect).not.toHaveBeenCalled()
  })

  it.each([
    { context: 'access-proxy headers', first: {}, second: { headers: { 'CF-Access-Client-Id': 'client-b' } } },
    { context: 'session token', first: {}, second: { token: 'another-session' } },
    { context: 'auth mode', first: {}, second: { authMode: 'oauth' } },
    { context: 'OAuth partitions', first: oauth, second: oauth }
  ])('isolates same-URL probes with different $context', async ({ first, second }) => {
    const healthy = pooled('healthy')
    const denied = pooled('denied', healthy.descriptor.baseUrl, 'alias')

    Object.assign(healthy.descriptor, first)
    Object.assign(denied.descriptor, second)

    const probe = vi.fn(async descriptor => {
      if (descriptor === denied.descriptor) {
        throw new Error('403: Forbidden')
      }
    })

    const dispatch = ({ options }: ReturnType<typeof pooled>) =>
      ensureHealthyPooledRemoteBackendForDispatch({ ...options, probe, confirmDelay: async () => {} })

    const answers = await Promise.all([dispatch(healthy), dispatch(denied)])
    expect(answers[0]).toBe(healthy.descriptor)
    expect(answers[1]).toBe(denied.replacement)
    expect(healthy.options.retire).not.toHaveBeenCalled()
    expect(denied.options.retire).toHaveBeenCalledOnce()
    expect(probe).toHaveBeenCalledTimes(3)
  })

  it('rejects every budget timeout, shares the full-window check and only retires still-stale profiles', async () => {
    vi.useFakeTimers()
    onTestFinished(() => {
      vi.useRealTimers()
    })

    const stale = pooled('stale')
    const replaced = pooled('replaced')
    const recovered = pooled('recovered')

    const probe = vi.fn(async (_descriptor, _path, { timeoutMs }) => {
      await new Promise(resolve => setTimeout(resolve, timeoutMs))
      throw new Error(`Timed out connecting to Hermes backend after ${timeoutMs}ms`)
    })

    const dispatches = Promise.allSettled(
      [stale, replaced, recovered].map(({ options }) => ensureHealthyPooledRemoteBackendForDispatch({ ...options, probe }))
    )

    await vi.advanceTimersByTimeAsync(17_000)
    expect(probe.mock.calls.map(([, , options]) => options)).toEqual([
      { timeoutMs: 10_000 },
      { timeoutMs: 5_500, freshSocket: true },
      { timeoutMs: 10_000, freshSocket: true }
    ])

    for (const outcome of await dispatches) {
      expect(outcome).toMatchObject({ status: 'rejected', reason: expect.any(InconclusiveDispatchProbeError) })
    }

    expect(stale.options.retire).not.toHaveBeenCalled()
    replaced.options.currentConnectionPromise.mockReturnValue(null)

    // A later dispatch needs a real answer even while the detached verdict is pending.
    const retry = vi.fn().mockResolvedValue({ ok: true })
    await expect(ensureHealthyPooledRemoteBackendForDispatch({ ...recovered.options, probe: retry })).resolves.toBe(
      recovered.descriptor
    )
    expect(retry).toHaveBeenCalledOnce()
    await vi.advanceTimersByTimeAsync(10_000)
    expect(stale.options.retire).toHaveBeenCalledOnce()
    expect(stale.options.reconnect).not.toHaveBeenCalled()
    expect(replaced.options.retire).not.toHaveBeenCalled()
    expect(recovered.options.retire).not.toHaveBeenCalled()
  })

  it.each(['updated', 'removed', 'replaced'])('probes the same URL anew when %s', async reason => {
    const old = pooled('old')
    const entry = { id: 'cloud', label: 'Cloud', kind: 'remote', url: old.descriptor.baseUrl, authMode: 'token' }
    const before = normalizeRegistry({ connections: [entry] })
    const after = normalizeRegistry({ connections: reason === 'updated' ? [{ ...entry, authMode: 'oauth' }] : [] })

    const initial = Promise.withResolvers<void>()
    const replacement = Promise.withResolvers<void>()
    const probe = vi.fn().mockReturnValueOnce(initial.promise).mockReturnValue(replacement.promise)

    const dispatch = ({ options }: ReturnType<typeof pooled>) =>
      ensureHealthyPooledRemoteBackendForDispatch({ ...options, probe })

    const first = dispatch(old)
    // A second saved route can keep the old probe alive even after the edited id leaves the pool.
    const alias = reason === 'replaced' ? null : dispatch(pooled('alias', old.descriptor.baseUrl, 'alias'))
    await Promise.resolve()
    expect(probe).toHaveBeenCalledOnce()

    // The pool forgets its descriptor before SSH teardown and cache eviction finish.
    old.options.currentConnectionPromise.mockReturnValue(null)

    if (reason !== 'replaced') {
      const [change] = registryChanges(before, after)
      expect(change).toEqual({ connectionId: 'cloud', reason })
      evictConnectionCaches(change.connectionId)
    }

    const next = pooled('new')
    const second = dispatch(next)
    initial.resolve()
    await expect(first).resolves.toBe(old.replacement)
    await alias
    expect(old.options.retire).not.toHaveBeenCalled()
    expect(probe).toHaveBeenCalledTimes(2)

    // Settling the old flight must not evict the replacement flight.
    const sibling = pooled('sibling')
    const third = dispatch(sibling)
    replacement.resolve()
    await expect(second).resolves.toBe(next.descriptor)
    await expect(third).resolves.toBe(sibling.descriptor)
    expect(probe).toHaveBeenCalledTimes(2)
  })

  it.each(['removed', 'rekeyed'])('confirms via the alias if the leader is %s during the pause', async reason => {
    const leader = pooled('leader')
    const alias = pooled('sibling', leader.descriptor.baseUrl, 'alias')
    const firstProbe = vi.fn().mockRejectedValue(new Error('socket hang up'))
    const aliasProbe = vi.fn().mockResolvedValue({ ok: true })

    const confirmDelay = async () => {
      if (reason === 'removed') {
        leader.options.currentConnectionPromise.mockReturnValue(null)
        evictConnectionCaches(leader.descriptor.connectionId)
      } else {
        leader.descriptor.headers['CF-Access-Client-Id'] = 'client-b'
      }
    }

    const [first, second] = await Promise.all([
      ensureHealthyPooledRemoteBackendForDispatch({ ...leader.options, probe: firstProbe, confirmDelay }),
      ensureHealthyPooledRemoteBackendForDispatch({ ...alias.options, probe: aliasProbe, confirmDelay })
    ])

    expect(firstProbe).toHaveBeenCalledOnce()
    expect(aliasProbe).toHaveBeenCalledExactlyOnceWith(alias.descriptor, '/api/health', {
      timeoutMs: 10_000,
      freshSocket: true
    })
    expect(first).toBe(leader.replacement)
    expect(second).toBe(alias.descriptor)
    expect(leader.options.retire).not.toHaveBeenCalled()
    expect(alias.options.retire).not.toHaveBeenCalled()
  })

  it('confirms for remaining siblings and never retires a replaced leader after a shared miss', async () => {
    const leader = pooled('first')
    const others = [pooled('second'), pooled('third')]
    const probe = vi.fn().mockRejectedValue(new Error('socket hang up'))

    const confirmDelay = vi.fn(async () => {
      leader.options.currentConnectionPromise.mockReturnValue(null)
    })

    const profiles = [leader, ...others]

    const results = await Promise.all(
      profiles.map(({ options }) => ensureHealthyPooledRemoteBackendForDispatch({ ...options, probe, confirmDelay }))
    )

    expect(probe).toHaveBeenCalledTimes(2)
    expect(leader.options.retire).not.toHaveBeenCalled()

    for (const sibling of others) {
      expect(sibling.options.retire).toHaveBeenCalledOnce()
    }

    profiles.forEach(({ options, replacement }, index) => {
      expect(options.reconnect).toHaveBeenCalledOnce()
      expect(results[index]).toBe(replacement)
    })
  })

  it('coalesces same-profile static-token dispatches in RemoteRevalidationCoordinator while keeping profiles independent', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const first = pooled('first')
    const second = pooled('second')

    const probe = vi
      .fn()
      .mockRejectedValue(Object.assign(new Error('connect ECONNREFUSED 127.0.0.1:49525'), { code: 'ECONNREFUSED' }))

    const dispatch = ({ options }: ReturnType<typeof pooled>) =>
      ensureHealthyPooledRemoteBackendForDispatch({
        ...options,
        coordinator,
        probe,
        confirmDelay: async () => {}
      })

    const [a1, a2, b1] = await Promise.all([dispatch(first), dispatch(first), dispatch(second)])

    // Equivalent static-token profiles still share the probe, while the same cached
    // promise coalesces into one retire/reconnect and the other profile decides independently.
    expect(probe).toHaveBeenCalledOnce()
    expect(first.options.retire).toHaveBeenCalledOnce()
    expect(first.options.reconnect).toHaveBeenCalledOnce()
    expect(second.options.retire).toHaveBeenCalledOnce()
    expect(second.options.reconnect).toHaveBeenCalledOnce()
    expect(a1).toBe(first.replacement)
    expect(a2).toBe(first.replacement)
    expect(b1).toBe(second.replacement)
  })

  it('does not coalesce same-profile OAuth dispatches in RemoteRevalidationCoordinator across logout or login rotation', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const runSpy = vi.spyOn(coordinator, 'run')

    // Prove the real coordinator is actively coalescing static-token dispatches on the same instance.
    const staticEntry = pooled('static-profile', 'https://static.example/api', 'static-conn')

    const staticProbe = vi
      .fn()
      .mockRejectedValue(Object.assign(new Error('connect ECONNREFUSED 127.0.0.1:49525'), { code: 'ECONNREFUSED' }))

    await Promise.all([
      ensureHealthyPooledRemoteBackendForDispatch({
        ...staticEntry.options,
        coordinator,
        probe: staticProbe,
        confirmDelay: async () => {}
      }),
      ensureHealthyPooledRemoteBackendForDispatch({
        ...staticEntry.options,
        coordinator,
        probe: staticProbe,
        confirmDelay: async () => {}
      })
    ])
    expect(runSpy).toHaveBeenCalled()
    expect(staticEntry.options.retire).toHaveBeenCalledOnce()
    expect(staticEntry.options.reconnect).toHaveBeenCalledOnce()
    const coordinatorCallsBeforeOauth = runSpy.mock.calls.length

    // Logout rotation on the SAME cached OAuth connectionPromise: post-logout must not inherit pre-logout probe.
    const oauthEntry = pooled('oauth-profile', 'https://oauth.example/api', 'oauth-conn')
    Object.assign(oauthEntry.descriptor, oauth)
    let currentOauthPromise: Promise<typeof oauthEntry.descriptor> | null = oauthEntry.options.connectionPromise
    const preLogout = Promise.withResolvers<void>()
    const postLogout = Promise.withResolvers<void>()
    let session = preLogout

    const probe = vi.fn(() => session.promise)

    const retire = vi.fn(async () => {
      currentOauthPromise = null
    })

    const reconnect = vi.fn(async () => oauthEntry.replacement)

    const dispatchOauth = () =>
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: oauthEntry.options.connectionPromise,
        coordinator,
        currentConnectionPromise: () => currentOauthPromise,
        probe,
        confirmDelay: async () => {},
        reconnect,
        retire
      })

    const beforeLogout = dispatchOauth()
    await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(1))

    // Logout clears bearer/cookies without replacing the cached connectionPromise.
    session = postLogout
    const afterLogout = dispatchOauth()
    await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(2))

    postLogout.reject(new Error('403: Forbidden'))
    await expect(afterLogout).resolves.toBe(oauthEntry.replacement)
    expect(retire).toHaveBeenCalledOnce()
    expect(reconnect).toHaveBeenCalledOnce()

    // The pre-logout probe resolving late sees the entry was retired and reconnects instead of returning stale auth.
    preLogout.resolve()
    await expect(beforeLogout).resolves.toBe(oauthEntry.replacement)
    expect(retire).toHaveBeenCalledOnce()
    expect(reconnect).toHaveBeenCalledTimes(2)

    // Login rotation on the SAME cached OAuth connectionPromise: post-login must probe independently and succeed immediately.
    const loginEntry = pooled('oauth-login', 'https://oauth-login.example/api', 'oauth-login-conn')
    Object.assign(loginEntry.descriptor, oauth)
    const preLogin = Promise.withResolvers<void>()
    const postLogin = Promise.withResolvers<void>()
    let loginSession = preLogin
    const loginProbe = vi.fn(() => loginSession.promise)
    const loginRetire = vi.fn()
    const loginReconnect = vi.fn(async () => loginEntry.replacement)

    const dispatchLogin = () =>
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: loginEntry.options.connectionPromise,
        coordinator,
        currentConnectionPromise: () => loginEntry.options.connectionPromise,
        probe: loginProbe,
        confirmDelay: async () => {},
        reconnect: loginReconnect,
        retire: loginRetire
      })

    const beforeLogin = dispatchLogin()
    await vi.waitFor(() => expect(loginProbe).toHaveBeenCalledTimes(1))

    // Login stores new bearer/cookies without replacing connectionPromise.
    loginSession = postLogin
    const afterLogin = dispatchLogin()
    await vi.waitFor(() => expect(loginProbe).toHaveBeenCalledTimes(2))

    postLogin.resolve()
    await expect(afterLogin).resolves.toBe(loginEntry.descriptor)
    expect(loginRetire).not.toHaveBeenCalled()

    // Pre-login probe's first attempt fails, then its confirmation runs under the new logged-in session and succeeds.
    preLogin.reject(new Error('401: Unauthorized'))
    await expect(beforeLogin).resolves.toBe(loginEntry.descriptor)
    expect(loginRetire).not.toHaveBeenCalled()
    expect(loginReconnect).not.toHaveBeenCalled()
    expect(runSpy).toHaveBeenCalledTimes(coordinatorCallsBeforeOauth)
  })

  it.each(['oauth', 'sibling', 'same profile'])('does not inherit a stale detached verdict: %s', async kind => {
    const first = pooled('leader')
    const next = kind === 'sibling' ? pooled('sibling') : first
    if (kind === 'oauth') {
      Object.assign(first.descriptor, oauth)
    }

    const coordinator = new RemoteRevalidationCoordinator()
    const stale = Promise.withResolvers<void>()
    const fresh = Promise.withResolvers<void>()
    const miss = async (entry: typeof first, result: Promise<void>) => {
      let clock = 0
      const probe = vi.fn(async (_descriptor, _path, { timeoutMs, freshSocket }) => {
        if (freshSocket && timeoutMs === 10_000) {
          return result
        }

        clock += timeoutMs
        throw new Error('Timed out')
      })
      await expect(
        ensureHealthyPooledRemoteBackendForDispatch({
          ...entry.options,
          confirmDelay: async () => {},
          coordinator,
          now: () => clock,
          probe
        })
      ).rejects.toBeInstanceOf(InconclusiveDispatchProbeError)

      return probe
    }

    await miss(first, stale.promise)
    if (kind !== 'oauth') {
      await ensureHealthyPooledRemoteBackendForDispatch({ ...next.options, coordinator, probe: async () => ({}) })
    }

    const newer = await miss(next, fresh.promise)
    fresh.resolve()
    await new Promise(resolve => setImmediate(resolve))
    stale.reject(new Error('401: Unauthorized'))
    await new Promise(resolve => setImmediate(resolve))
    expect(next.options.retire).not.toHaveBeenCalled()
    expect(newer).toHaveBeenCalledTimes(3)
    if (first !== next) {
      expect(first.options.retire).toHaveBeenCalledOnce()
    }
  })

  it.each(['foreground', 'detached'])('does not let a late pre-logout success hide a newer %s failure', async phase => {
    const { descriptor, options, replacement } = pooled('logout')
    Object.assign(descriptor, oauth)
    const coordinator = new RemoteRevalidationCoordinator()
    const beforeLogout = Promise.withResolvers<void>()
    const afterLogout = Promise.withResolvers<void>()
    const confirming = Promise.withResolvers<void>()
    const previous = ensureHealthyPooledRemoteBackendForDispatch({
      ...options,
      coordinator,
      probe: () => beforeLogout.promise
    })
    await Promise.resolve()
    let clock = 0
    const current = ensureHealthyPooledRemoteBackendForDispatch({
      ...options,
      confirmDelay: async () => {},
      coordinator,
      now: () => clock,
      probe: async (_connection, _path, { freshSocket, timeoutMs }) => {
        if (!freshSocket || (phase === 'detached' && timeoutMs < 10_000)) {
          clock += timeoutMs
          throw new Error('Timed out')
        }

        confirming.resolve()

        return afterLogout.promise
      }
    })
    if (phase === 'detached') {
      await expect(current).rejects.toBeInstanceOf(InconclusiveDispatchProbeError)
    }
    await confirming.promise
    beforeLogout.resolve()
    await expect(previous).resolves.toBe(descriptor)
    afterLogout.reject(new Error('403: Forbidden'))
    if (phase === 'foreground') {
      await expect(current).resolves.toBe(replacement)
    }
    await new Promise(resolve => setImmediate(resolve))
    expect(options.retire).toHaveBeenCalledOnce()
  })

  it('rejects a late pre-login OAuth confirmation without retiring the descriptor validated after login', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const { descriptor, options } = pooled('oauth-login')
    Object.assign(descriptor, oauth)
    const confirming = Promise.withResolvers<void>()
    const confirmation = Promise.withResolvers<void>()
    let loggedIn = false

    const probe = vi.fn(async (_descriptor, _path, { freshSocket }) => {
      if (loggedIn) {
        return
      }

      if (!freshSocket) {
        throw new Error('socket hang up')
      }

      confirming.resolve()

      return confirmation.promise
    })

    const dispatch = () =>
      ensureHealthyPooledRemoteBackendForDispatch({ ...options, coordinator, probe, confirmDelay: async () => {} })

    const beforeLogin = dispatch()
    await confirming.promise
    loggedIn = true
    await expect(dispatch()).resolves.toBe(descriptor)

    confirmation.reject(new Error('401: Unauthorized'))
    await expect(beforeLogin).rejects.toThrow('401: Unauthorized')
    expect(options.retire).not.toHaveBeenCalled()
    expect(options.reconnect).not.toHaveBeenCalled()
  })

  it('re-enters RemoteRevalidationCoordinator without circular wait on an in-place route rekey with alias confirmation', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const runSpy = vi.spyOn(coordinator, 'run')
    const leader = pooled('leader', 'https://rekey-alias.example/api', 'rekey-leader')
    const alias = pooled('sibling', leader.descriptor.baseUrl, 'rekey-alias')
    const seenHeaders: string[] = []
    let leaderAttempts = 0

    const leaderProbe = vi.fn(async (descriptor: typeof leader.descriptor) => {
      seenHeaders.push(descriptor.headers['CF-Access-Client-Id'])
      leaderAttempts += 1

      if (leaderAttempts === 1) {
        throw new Error('socket hang up')
      }

      return { ok: true }
    })

    const aliasProbe = vi.fn().mockResolvedValue({ ok: true })
    let rekeyed = false

    const confirmDelay = async () => {
      if (!rekeyed) {
        rekeyed = true
        // In-place route change: owner.isCurrent() becomes false while connectionPromise stays unchanged.
        leader.descriptor.headers['CF-Access-Client-Id'] = 'client-b'
      }
    }

    const dispatchLeader = (): Promise<typeof leader.descriptor> =>
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: leader.options.connectionPromise,
        coordinator,
        currentConnectionPromise: () => leader.options.connectionPromise,
        probe: leaderProbe,
        confirmDelay,
        reconnect: () => dispatchLeader(),
        retire: leader.options.retire
      })

    const dispatchAlias = (): Promise<typeof alias.descriptor> =>
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: alias.options.connectionPromise,
        coordinator,
        currentConnectionPromise: () => alias.options.connectionPromise,
        probe: aliasProbe,
        confirmDelay,
        reconnect: () => dispatchAlias(),
        retire: alias.options.retire
      })

    const settled = await Promise.race([
      Promise.all([dispatchLeader(), dispatchLeader(), dispatchAlias()]),
      new Promise<never>((_, reject) => setTimeout(() => reject(new Error('circular wait on coordinator')), 500))
    ])

    expect(runSpy).toHaveBeenCalled()
    expect(settled).toEqual([leader.descriptor, leader.descriptor, alias.descriptor])
    // First probe ran on client-a (coalesced across the two concurrent leader calls),
    // alias confirmed client-a, then re-entered leader probed the new client-b route.
    expect(seenHeaders).toEqual(['client-a', 'client-b'])
    expect(aliasProbe).toHaveBeenCalledExactlyOnceWith(alias.descriptor, '/api/health', {
      timeoutMs: 10_000,
      freshSocket: true
    })
    expect(leader.options.retire).not.toHaveBeenCalled()
    expect(alias.options.retire).not.toHaveBeenCalled()
  })

  it.each(['probe-rejects', 'probe-resolves'] as const)(
    'invalidates the old coordination identity before reconnecting on in-place rekey (%s) without deadlock',
    async outcome => {
      const coordinator = new RemoteRevalidationCoordinator()
      const runSpy = vi.spyOn(coordinator, 'run')
      const entry = pooled(`rekey-${outcome}`, `https://rekey-${outcome}.example/api`, `rekey-${outcome}`)
      const firstProbe = Promise.withResolvers<void>()
      const seenHeaders: string[] = []

      const probe = vi.fn(async (descriptor: typeof entry.descriptor) => {
        const header = descriptor.headers['CF-Access-Client-Id']
        seenHeaders.push(header)

        if (header === 'client-a') {
          return firstProbe.promise
        }

        return { ok: true }
      })

      const dispatch = (): Promise<typeof entry.descriptor> =>
        ensureHealthyPooledRemoteBackendForDispatch({
          connectionPromise: entry.options.connectionPromise,
          coordinator,
          currentConnectionPromise: () => entry.options.connectionPromise,
          probe,
          confirmDelay: async () => {},
          reconnect: () => dispatch(),
          retire: entry.options.retire
        })

      // Two concurrent callers coalesce onto the initial client-a coordinator flight.
      const caller1 = dispatch()
      const caller2 = dispatch()
      await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(1))
      expect(seenHeaders).toEqual(['client-a'])

      // Mutate the route in place without replacing connectionPromise and settle the
      // stale flight directly so reconnect() re-enters while flight1 is still registered.
      entry.descriptor.headers['CF-Access-Client-Id'] = 'client-b'

      if (outcome === 'probe-rejects') {
        firstProbe.reject(new Error('socket hang up'))
      } else {
        firstProbe.resolve()
      }

      const [r1, r2] = await Promise.race([
        Promise.all([caller1, caller2]),
        new Promise<never>((_, reject) => setTimeout(() => reject(new Error('circular wait on coordinator')), 500))
      ])

      expect(runSpy).toHaveBeenCalledTimes(3)
      expect(seenHeaders).toEqual(['client-a', 'client-b'])
      expect(r1).toBe(entry.descriptor)
      expect(r2).toBe(entry.descriptor)
      expect(entry.options.retire).not.toHaveBeenCalled()
    }
  )

  it('starts a fresh coordinator flight for a post-rekey caller without waiting for a stalled pre-rekey probe', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const runSpy = vi.spyOn(coordinator, 'run')
    const entry = pooled('rekey-concurrent', 'https://rekey-concurrent.example/api', 'rekey-concurrent')
    const staleProbe = Promise.withResolvers<void>()
    const freshProbe = Promise.withResolvers<void>()
    const seenHeaders: string[] = []

    const probe = vi.fn(async (descriptor: typeof entry.descriptor) => {
      const header = descriptor.headers['CF-Access-Client-Id']
      seenHeaders.push(header)

      if (header === 'client-a') {
        return staleProbe.promise
      }

      return freshProbe.promise
    })

    const dispatch = (): Promise<typeof entry.descriptor> =>
      ensureHealthyPooledRemoteBackendForDispatch({
        connectionPromise: entry.options.connectionPromise,
        coordinator,
        currentConnectionPromise: () => entry.options.connectionPromise,
        probe,
        confirmDelay: async () => {},
        reconnect: () => dispatch(),
        retire: entry.options.retire
      })

    const staleCaller = dispatch()
    await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(1))

    entry.descriptor.headers['CF-Access-Client-Id'] = 'client-b'

    const freshCaller = dispatch()
    await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(2))
    expect(seenHeaders).toEqual(['client-a', 'client-b'])

    // Stale flight settling while freshCaller is in flight must not clobber freshCaller's flight;
    // instead its reconnect coalesces onto the active client-b flight.
    staleProbe.resolve()
    await vi.waitFor(() => expect(runSpy).toHaveBeenCalledTimes(3))

    freshProbe.resolve()

    const [freshResult, staleResult] = await Promise.race([
      Promise.all([freshCaller, staleCaller]),
      new Promise<never>((_, reject) => setTimeout(() => reject(new Error('circular wait on coordinator')), 500))
    ])

    expect(freshResult).toBe(entry.descriptor)
    expect(staleResult).toBe(entry.descriptor)
    expect(seenHeaders).toEqual(['client-a', 'client-b'])
    expect(entry.options.retire).not.toHaveBeenCalled()
  })

  it('keeps local native gateway descriptors excluded from sharing and coordinator coalescing', async () => {
    const coordinator = new RemoteRevalidationCoordinator()
    const nativeA = pooled('native-a', 'http://127.0.0.1:43123', 'local')
    const nativeB = pooled('native-b', 'http://127.0.0.1:43123', 'local')
    Object.assign(nativeA.descriptor, { gatewayEndpoint: { url: 'http://127.0.0.1:43123', grant: 'grant-a' } })
    Object.assign(nativeB.descriptor, { gatewayEndpoint: { url: 'http://127.0.0.1:43123', grant: 'grant-b' } })

    const gate = Promise.withResolvers<void>()
    const probe = vi.fn(() => gate.promise)

    const dispatch = ({ options }: ReturnType<typeof pooled>) =>
      ensureHealthyPooledRemoteBackendForDispatch({
        ...options,
        coordinator,
        probe,
        confirmDelay: async () => {}
      })

    const calls = Promise.all([dispatch(nativeA), dispatch(nativeA), dispatch(nativeB)])
    await vi.waitFor(() => expect(probe).toHaveBeenCalledTimes(3))
    gate.resolve()
    await expect(calls).resolves.toEqual([nativeA.descriptor, nativeA.descriptor, nativeB.descriptor])
  })
})
