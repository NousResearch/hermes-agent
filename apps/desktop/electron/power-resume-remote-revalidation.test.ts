import { describe, expect, it, vi } from 'vitest'

import {
  attachPowerResumeRemoteRevalidation,
  evictDeadSshConnectionsAfterResume,
  POWER_RESUME_REVALIDATION_HOLDOFF_MS,
  RemoteLivenessTracker,
  revalidatePooledRemoteBackends,
  revalidateSuspectPooledRemoteBackends
} from './remote-liveness'
import { createBootstrapCoordinator } from './ssh-bootstrap-coordinator'

describe('revalidateSuspectPooledRemoteBackends (#93910)', () => {
  const descriptor = (baseUrl: string) => ({ baseUrl, mode: 'remote' })

  const remoteEntry = (baseUrl: string) => ({
    connectionPromise: Promise.resolve(descriptor(baseUrl)),
    process: null,
    remoteBaseUrl: baseUrl
  })

  it('retires and rebuilds a dead-tunnel descriptor while leaving a healthy one alone', async () => {
    const entries: Array<[string, ReturnType<typeof remoteEntry>]> = [
      ['conn:ssh-dead::default', remoteEntry('http://127.0.0.1:53101')],
      ['conn:ssh-live::default', remoteEntry('http://127.0.0.1:53102')]
    ]

    const probe = vi.fn(async (connection: { baseUrl?: null | string }) => {
      if (connection.baseUrl === 'http://127.0.0.1:53101') {
        throw new Error('connect ECONNREFUSED 127.0.0.1:53101')
      }

      return { ok: true }
    })

    const retire = vi.fn(async (_poolKey: string) => undefined)
    const rebuild = vi.fn(async (_poolKey: string) => descriptor('http://127.0.0.1:53109'))

    const result = await revalidateSuspectPooledRemoteBackends({
      entries,
      log: vi.fn(),
      probe,
      rebuild,
      retire,
      tracker: new RemoteLivenessTracker()
    })

    expect(retire.mock.calls.map(call => call[0])).toEqual(['conn:ssh-dead::default'])
    expect(rebuild.mock.calls.map(call => call[0])).toEqual(['conn:ssh-dead::default'])
    expect(result).toEqual({ rebuilt: ['conn:ssh-dead::default'], retired: ['conn:ssh-dead::default'] })
  })

  it('retires a dead descriptor on the FIRST failed post-resume probe, not after a failure streak', async () => {
    // The background revalidation policy tolerates REMOTE_LIVENESS_FAILURE_LIMIT
    // consecutive failures before dropping a descriptor. After sleep/wake the
    // SSH master is gone for good — a suspect descriptor that fails one bounded
    // probe must be retired immediately instead of surviving two more rounds.
    const retire = vi.fn(async () => undefined)

    const result = await revalidateSuspectPooledRemoteBackends({
      entries: [['conn:ssh-dead::default', remoteEntry('http://127.0.0.1:53101')]],
      log: vi.fn(),
      probe: vi.fn(async () => {
        throw new Error('socket hang up')
      }),
      rebuild: vi.fn(async () => descriptor('http://127.0.0.1:53110')),
      retire,
      tracker: new RemoteLivenessTracker()
    })

    expect(retire).toHaveBeenCalledTimes(1)
    expect(result.retired).toEqual(['conn:ssh-dead::default'])
  })

  it('skips local child-backed entries entirely', async () => {
    const probe = vi.fn(async () => ({ ok: true }))
    const retire = vi.fn()
    const rebuild = vi.fn()

    const result = await revalidateSuspectPooledRemoteBackends({
      entries: [
        [
          'default',
          {
            connectionPromise: Promise.resolve(descriptor('http://127.0.0.1:9')),
            process: { pid: 4 },
            remoteBaseUrl: null
          }
        ],
        [
          'work',
          {
            connectionPromise: Promise.resolve(descriptor('http://127.0.0.1:9')),
            process: { pid: 5 },
            remoteBaseUrl: ''
          }
        ]
      ],
      log: vi.fn(),
      probe,
      rebuild,
      retire,
      tracker: new RemoteLivenessTracker()
    })

    expect(probe).not.toHaveBeenCalled()
    expect(retire).not.toHaveBeenCalled()
    expect(rebuild).not.toHaveBeenCalled()
    expect(result).toEqual({ rebuilt: [], retired: [] })
  })

  it('fails closed when the rebuild dial rejects: descriptor is retired, no throw, no rebuilt claim', async () => {
    const log = vi.fn()

    const result = await revalidateSuspectPooledRemoteBackends({
      entries: [['conn:ssh-dead::default', remoteEntry('http://127.0.0.1:53101')]],
      log,
      probe: vi.fn(async () => {
        throw new Error('socket hang up')
      }),
      rebuild: vi.fn(async () => {
        throw new Error('ssh bootstrap failed')
      }),
      retire: vi.fn(async () => undefined),
      tracker: new RemoteLivenessTracker()
    })

    expect(result.retired).toEqual(['conn:ssh-dead::default'])
    expect(result.rebuilt).toEqual([])
    expect(log.mock.calls.some(call => String(call[0]).includes('ssh bootstrap failed'))).toBe(true)
  })

  it('does not rebuild on top of a descriptor whose retire failed', async () => {
    const rebuild = vi.fn(async () => descriptor('http://127.0.0.1:53110'))

    const result = await revalidateSuspectPooledRemoteBackends({
      entries: [['conn:ssh-dead::default', remoteEntry('http://127.0.0.1:53101')]],
      log: vi.fn(),
      probe: vi.fn(async () => {
        throw new Error('socket hang up')
      }),
      rebuild,
      retire: vi.fn(async () => {
        throw new Error('stop timed out')
      }),
      tracker: new RemoteLivenessTracker()
    })

    expect(rebuild).not.toHaveBeenCalled()
    expect(result).toEqual({ rebuilt: [], retired: [] })
  })

  it.each([false, true])(
    'clears only recovered ownership streaks through real sweeps (retire=%s)',
    async shouldRetire => {
      const baseUrl = 'http://127.0.0.1:53101'
      const recovering = { ...remoteEntry(baseUrl), sharedProbeKey: 'recovering-source' }
      const sibling = { ...remoteEntry(baseUrl), sharedProbeKey: 'recovering-source' }
      const unrelated = { ...remoteEntry(baseUrl), sharedProbeKey: 'other-source' }
      const entries = new Map([
        ['recovering', recovering],
        ['sibling', sibling],
        ['unrelated', unrelated]
      ])
      const tracker = new RemoteLivenessTracker(3, 60_000, () => 1_000)
      const offline = vi.fn(async () => {
        throw new Error('socket hang up')
      })
      const stopBackend = vi.fn()
      const sweep = () =>
        revalidatePooledRemoteBackends({
          entries,
          log: vi.fn(),
          probe: offline,
          stopBackend,
          tracker
        })

      expect(await sweep()).toEqual({ dropped: [] })
      expect(await sweep()).toEqual({ dropped: [] })
      const result = await revalidateSuspectPooledRemoteBackends({
        entries: [
          ['recovering', recovering],
          ['sibling', sibling]
        ],
        log: vi.fn(),
        probe: shouldRetire ? offline : vi.fn(async () => ({})),
        rebuild: vi.fn(async key => {
          entries.set(key, { ...remoteEntry(baseUrl), sharedProbeKey: 'recovering-source' })
        }),
        retire: vi.fn(async key => {
          entries.delete(key)
        }),
        tracker
      })

      expect(result.retired).toEqual(shouldRetire ? ['recovering', 'sibling'] : [])
      expect(result.rebuilt).toEqual(shouldRetire ? ['recovering', 'sibling'] : [])
      expect(await sweep()).toEqual({ dropped: ['unrelated'] })
      expect(stopBackend).toHaveBeenCalledExactlyOnceWith('unrelated')
    }
  )

  it('does not retire or rebuild a descriptor replaced during a resume probe', async () => {
    const entry = remoteEntry('http://127.0.0.1:53101')
    const replacement = remoteEntry('http://127.0.0.1:53101')
    const entries = new Map([['profile', entry]])
    let rejectProbe!: (error: Error) => void
    let started!: () => void
    const probing = new Promise<void>(resolve => {
      started = resolve
    })
    const probe = vi.fn(() => {
      started()
      return new Promise<void>((_, reject) => {
        rejectProbe = reject
      })
    })
    const retire = vi.fn()
    const rebuild = vi.fn()
    const pending = revalidateSuspectPooledRemoteBackends({
      entries,
      isCurrentEntry: (key, captured) => entries.get(key) === captured,
      log: vi.fn(),
      probe,
      retire,
      rebuild,
      tracker: new RemoteLivenessTracker()
    })
    await probing
    entries.set('profile', replacement)
    rejectProbe(new Error('old descriptor offline'))
    expect(await pending).toEqual({ rebuilt: [], retired: [] })
    expect(retire).not.toHaveBeenCalled()
    expect(rebuild).not.toHaveBeenCalled()
    expect(entries.get('profile')).toBe(replacement)
  })
})

describe('attachPowerResumeRemoteRevalidation (#93910)', () => {
  function fakePowerMonitor() {
    const listeners = new Map<string, Array<() => void>>()

    return {
      emit(event: string) {
        for (const listener of listeners.get(event) ?? []) {
          listener()
        }
      },
      on(event: string, listener: () => void) {
        listeners.set(event, [...(listeners.get(event) ?? []), listener])

        return this
      }
    }
  }

  it('kicks one bounded revalidation per resume, coalescing resume + unlock-screen bursts (no hot loop)', async () => {
    const powerMonitor = fakePowerMonitor()
    let resolveRevalidate: (() => void) | undefined

    const revalidate = vi.fn(
      () =>
        new Promise<void>(resolve => {
          resolveRevalidate = resolve
        })
    )

    let now = 1_000_000
    attachPowerResumeRemoteRevalidation({
      log: vi.fn(),
      now: () => now,
      powerMonitor,
      revalidate
    })

    // macOS wake fires 'resume' and 'unlock-screen' near-simultaneously.
    powerMonitor.emit('resume')
    powerMonitor.emit('unlock-screen')
    powerMonitor.emit('resume')
    expect(revalidate).toHaveBeenCalledTimes(1)

    resolveRevalidate?.()
    await Promise.resolve()
    await Promise.resolve()

    // Still inside the holdoff window: no re-kick even after the run settled.
    now += POWER_RESUME_REVALIDATION_HOLDOFF_MS - 1
    powerMonitor.emit('resume')
    expect(revalidate).toHaveBeenCalledTimes(1)

    // A later, distinct wake is allowed through.
    now += POWER_RESUME_REVALIDATION_HOLDOFF_MS
    powerMonitor.emit('resume')
    expect(revalidate).toHaveBeenCalledTimes(2)
  })

  it('swallows and logs a rejected revalidation without wedging future wakes', async () => {
    const powerMonitor = fakePowerMonitor()
    const log = vi.fn()

    const revalidate = vi.fn(async () => {
      throw new Error('probe exploded')
    })

    let now = 5_000_000

    const trigger = attachPowerResumeRemoteRevalidation({
      log,
      now: () => now,
      powerMonitor,
      revalidate
    })

    powerMonitor.emit('resume')
    await trigger()
    expect(log.mock.calls.some(call => String(call[0]).includes('probe exploded'))).toBe(true)

    now += POWER_RESUME_REVALIDATION_HOLDOFF_MS + 1
    powerMonitor.emit('resume')
    expect(revalidate).toHaveBeenCalledTimes(2)
  })
})

describe('evictDeadSshConnectionsAfterResume (#178393)', () => {
  it('evicts a half-open primary SSH mux and resets the cached primary descriptor while leaving healthy ones untouched', async () => {
    const deadPrimary = {
      ownershipId: 'own-primary',
      ssh: { isAlive: vi.fn(async () => false) }
    }

    const healthyPooled = {
      ownershipId: 'own-pooled',
      ssh: { isAlive: vi.fn(async () => true) }
    }

    const states = new Map([
      ['', deadPrimary],
      ['conn:box::work', healthyPooled]
    ])

    let primaryPromise: Promise<{ baseUrl: string; mode: string; remoteIdentity: string; remoteKind: string }> | null =
      Promise.resolve({
        baseUrl: 'http://127.0.0.1:53101',
        mode: 'remote',
        remoteIdentity: 'own-primary',
        remoteKind: 'ssh'
      })

    const discard = vi.fn(async (scope: string) => {
      states.delete(scope)
    })

    const resetPrimary = vi.fn(() => {
      primaryPromise = null
    })

    const result = await evictDeadSshConnectionsAfterResume({
      bootstraps: createBootstrapCoordinator(),
      connections: states.entries(),
      currentConnection: scope => states.get(scope),
      currentPrimaryPromise: () => primaryPromise,
      discard,
      log: vi.fn(),
      resetPrimary
    })

    expect(deadPrimary.ssh.isAlive).toHaveBeenCalledWith({ verifyMux: true })
    expect(healthyPooled.ssh.isAlive).toHaveBeenCalledWith({ verifyMux: true })
    expect(discard).toHaveBeenCalledWith('', deadPrimary)
    expect(discard).not.toHaveBeenCalledWith('conn:box::work', expect.anything())
    expect(resetPrimary).toHaveBeenCalledTimes(1)
    expect(result).toEqual({ evicted: [''], resetPrimary: true })
    expect(states.has('')).toBe(false)
    expect(states.get('conn:box::work')).toBe(healthyPooled)
  })

  it('evicts a dead pooled SSH mux without resetting a healthy primary SSH connection', async () => {
    const healthyPrimary = {
      ownershipId: 'own-primary',
      ssh: { isAlive: vi.fn(async () => true) }
    }

    const deadPooled = {
      ownershipId: 'own-pooled',
      ssh: { isAlive: vi.fn(async () => false) }
    }

    const states = new Map([
      ['', healthyPrimary],
      ['conn:box::work', deadPooled]
    ])

    const primaryPromise = Promise.resolve({
      baseUrl: 'http://127.0.0.1:53101',
      mode: 'remote',
      remoteIdentity: 'own-primary',
      remoteKind: 'ssh'
    })

    const discard = vi.fn(async (scope: string) => {
      states.delete(scope)
    })

    const resetPrimary = vi.fn()

    const result = await evictDeadSshConnectionsAfterResume({
      bootstraps: createBootstrapCoordinator(),
      connections: states.entries(),
      currentConnection: scope => states.get(scope),
      currentPrimaryPromise: () => primaryPromise,
      discard,
      log: vi.fn(),
      resetPrimary
    })

    expect(discard).toHaveBeenCalledWith('conn:box::work', deadPooled)
    expect(resetPrimary).not.toHaveBeenCalled()
    expect(result).toEqual({ evicted: ['conn:box::work'], resetPrimary: false })
  })

  it('skips scopes with an in-flight SSH bootstrap so the sweep never closes a mux under a concurrent redial', async () => {
    const busyState = {
      ownershipId: 'own-primary',
      ssh: { isAlive: vi.fn(async () => false) }
    }
    const states = new Map([['', busyState]])
    const discard = vi.fn(async () => undefined)
    const resetPrimary = vi.fn()

    const result = await evictDeadSshConnectionsAfterResume({
      connections: states.entries(),
      currentConnection: scope => states.get(scope),
      currentPrimaryPromise: () => null,
      discard,
      bootstraps: { ...createBootstrapCoordinator(), pending: new Map([['', {}]]) },
      log: vi.fn(),
      resetPrimary
    })

    expect(busyState.ssh.isAlive).not.toHaveBeenCalled()
    expect(discard).not.toHaveBeenCalled()
    expect(result).toEqual({ evicted: [], resetPrimary: false })
  })

  it('does not evict or reset when a newer connection replaced the stale one during verification', async () => {
    let finishCheck: (alive: boolean) => void = () => undefined

    const stale = {
      ownershipId: 'own-primary',
      ssh: {
        isAlive: vi.fn(
          () =>
            new Promise<boolean>(resolve => {
              finishCheck = resolve
            })
        )
      }
    }

    const replacement = {
      ownershipId: 'own-primary',
      ssh: { isAlive: vi.fn(async () => true) }
    }

    const states = new Map([['', stale]])
    const primaryPromise = Promise.resolve({
      baseUrl: 'http://127.0.0.1:53101',
      mode: 'remote',
      remoteIdentity: 'own-primary',
      remoteKind: 'ssh'
    })

    const discard = vi.fn(async () => undefined)
    const resetPrimary = vi.fn()

    const pending = evictDeadSshConnectionsAfterResume({
      bootstraps: createBootstrapCoordinator(),
      connections: states.entries(),
      currentConnection: scope => states.get(scope),
      currentPrimaryPromise: () => primaryPromise,
      discard,
      log: vi.fn(),
      resetPrimary
    })

    states.set('', replacement)
    finishCheck(false)

    await expect(pending).resolves.toEqual({ evicted: [], resetPrimary: false })
    expect(discard).not.toHaveBeenCalled()
    expect(resetPrimary).not.toHaveBeenCalled()
  })

  it('makes a redial that starts during the eviction wait until the dead transport is gone', async () => {
    const dead = { ownershipId: 'own-primary', ssh: { isAlive: vi.fn(async () => false) } }
    const states = new Map([['', dead]])
    const bootstraps = createBootstrapCoordinator()
    const seen: unknown[] = []
    let redial: Promise<unknown> = Promise.resolve()

    await evictDeadSshConnectionsAfterResume({
      bootstraps,
      connections: states.entries(),
      currentConnection: scope => states.get(scope),
      currentPrimaryPromise: () => null,
      discard: async scope => {
        // Releasing the tickets makes a waiting request redial at once, before the close is through.
        redial = bootstraps.start(scope, 'same-host', async () => seen.push(states.get(scope)))
        await new Promise(resolve => setImmediate(resolve))
        states.delete(scope)
      },
      log: vi.fn(),
      resetPrimary: vi.fn()
    })
    await redial

    expect(seen).toEqual([undefined])
  })
})
