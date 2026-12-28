import { describe, expect, it } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import {
  assertDescriptorStillOwned,
  forgetFailedDescriptor,
  forgetStaleConnectionDescriptor,
  forgetStaleDescriptor,
  retireFailedDescriptor,
  sameGatewayDescriptor
} from './backend-descriptor-cache'
import { backendScopeKey } from './connection-registry'
import { sendProfileApiRequest } from './profile-api-redial'
import { registryLocalDescriptorKeys } from './registry-local-backend'
import { resolveSharedSshProfileBackend } from './ssh-shared-profile-backend'

// The descriptor cache never owns a process: an entry is a promise for a
// gateway descriptor. Two invariants keep concurrent dials and profile
// mutations honest around the `gateway ensure` await.

describe('backend descriptor cache ownership', () => {
  it('a late dial failure forgets only its own entry, never a newer descriptor installed under the same key', () => {
    const cache = new Map<string, { connectionPromise: Promise<unknown> | null }>()
    const stale = { connectionPromise: Promise.reject(new Error('first dial died')) }
    const fresh = { connectionPromise: Promise.resolve({ baseUrl: 'http://127.0.0.1:1' }) }

    stale.connectionPromise.catch(() => undefined)
    cache.set('research', stale)
    // A retire + re-dial raced ahead of the stale rejection.
    cache.set('research', fresh)

    forgetFailedDescriptor(cache, 'research', stale)

    expect(cache.get('research')).toBe(fresh)

    forgetFailedDescriptor(cache, 'research', fresh)

    expect(cache.has('research')).toBe(false)
  })

  it('a dial whose entry was forgotten mid-flight (profile delete, retirement) refuses to hand back a descriptor', () => {
    const cache = new Map<string, { connectionPromise: Promise<unknown> | null }>()
    const entry = { connectionPromise: null }

    cache.set('research', entry)
    expect(() => assertDescriptorStillOwned(cache, 'research', entry)).not.toThrow()

    // Profile delete lands while `gateway ensure` is still running.
    cache.delete('research')

    expect(() => assertDescriptorStillOwned(cache, 'research', entry)).toThrow(/cancelled/)

    // A replacement installed by a newer caller is not ours either.
    cache.set('research', { connectionPromise: null })

    expect(() => assertDescriptorStillOwned(cache, 'research', entry)).toThrow(/cancelled/)
  })
})

describe('retiring the descriptor a redial found stale', () => {
  const endpoint = { instance_id: 'gw-1', transport: 'ssh' }
  const failed = { baseUrl: 'http://127.0.0.1:5556', gatewayEndpoint: endpoint }

  it('matches the failed descriptor or a shallow copy of it, nothing else', () => {
    expect(sameGatewayDescriptor(failed, failed)).toBe(true)
    // The registry hands out `{ ...descriptor, connectionId }`: the endpoint object is shared.
    expect(sameGatewayDescriptor({ ...failed, connectionId: 'office' }, failed)).toBe(true)
    expect(sameGatewayDescriptor({ ...failed, gatewayEndpoint: { ...endpoint } }, failed)).toBe(false)
    expect(sameGatewayDescriptor(null, failed)).toBe(false)
  })

  it('retires the cached entry only when it holds the failed descriptor', async () => {
    const cache = new Map<string, { connectionPromise: Promise<unknown> | null }>()
    const local = {
      connectionPromise: Promise.resolve({ baseUrl: 'http://127.0.0.1:9', gatewayEndpoint: { instance_id: 'local' } })
    }
    const remote = { connectionPromise: Promise.resolve({ ...failed, connectionId: 'office' }) }
    cache.set('default', local)
    cache.set('conn:office::default', remote)

    // The local key never holds the failed remote descriptor: it is left alone.
    expect(await forgetStaleDescriptor(cache, 'default', failed)).toBe(false)
    expect(await forgetStaleDescriptor(cache, 'conn:office::default', failed)).toBe(true)
    expect([...cache.keys()]).toEqual(['default'])
  })

  it('leaves a newer descriptor installed under the same key while the check awaited', async () => {
    const cache = new Map<string, { connectionPromise: Promise<unknown> | null }>()
    let resolve: (value: unknown) => void = () => undefined
    const stale = {
      connectionPromise: new Promise(r => {
        resolve = r
      })
    }
    const fresh = { connectionPromise: Promise.resolve({ baseUrl: 'x' }) }
    cache.set('k', stale)
    const pending = forgetStaleDescriptor(cache, 'k', failed)
    cache.set('k', fresh)
    resolve(failed)
    expect(await pending).toBe(false)
    expect(cache.get('k')).toBe(fresh)
  })

  it('without a failed descriptor the caller named the key: its entry is retired', async () => {
    const cache = new Map<string, { connectionPromise: Promise<unknown> | null }>([['k', { connectionPromise: null }]])
    expect(await forgetStaleDescriptor(cache, 'k')).toBe(true)
    expect(cache.size).toBe(0)
    expect(await forgetStaleDescriptor(cache, 'missing')).toBe(false)
  })
})

describe("retiring a named profile that rides an SSH connection's default backend", () => {
  // A default attached to the host's gateway (`transport: 'ssh'`) is not shared any more
  // (ssh-gateway-named-profile.test.ts); the retire rule still holds for a shared default.
  const endpoint = { instance_id: 'gw-1' }
  const scope = (profile: string) => backendScopeKey('box', profile)

  async function pooledDefault() {
    const cache = new Map<string, { connectionPromise: Promise<unknown> | null }>()
    const entry = {
      connectionPromise: Promise.resolve({
        baseUrl: 'http://127.0.0.1:5556',
        connectionId: 'box',
        gatewayEndpoint: endpoint
      })
    }
    cache.set(scope('default'), entry)
    // The descriptor a request for "work" gets, exactly as main hands it out.
    const shared = await resolveSharedSshProfileBackend({ id: 'box', kind: 'ssh', remoteProfile: '' }, 'work', {
      ensureDefault: () => entry.connectionPromise as Promise<{ baseUrl: string }>,
      listProfiles: async () => ({ profiles: [{ name: 'default' }, { name: 'work' }] })
    })

    return { cache, shared }
  }

  it("a stale shared descriptor retires the connection's default entry, so the redial attaches again", async () => {
    const { cache, shared } = await pooledDefault()
    expect(shared).toMatchObject({ profile: 'work', sharedRemote: true })
    expect(cache.has(scope('work'))).toBe(false)

    expect(await forgetStaleConnectionDescriptor(cache, scope, 'work', shared)).toBe(scope('default'))
    expect(cache.size).toBe(0)
  })

  it('leaves the default entry when it holds another descriptor, and without a failed one', async () => {
    const { cache, shared } = await pooledDefault()
    expect(
      await forgetStaleConnectionDescriptor(cache, scope, 'work', { ...shared, gatewayEndpoint: { ...endpoint } })
    ).toBeNull()
    expect(await forgetStaleConnectionDescriptor(cache, scope, 'work')).toBeNull()
    expect(cache.has(scope('default'))).toBe(true)
  })
})

describe('retiring a failed This device descriptor by identity', () => {
  const entry = (descriptor: unknown) => ({ connectionPromise: Promise.resolve(descriptor) })

  const primaryHolding = (descriptor: unknown) => {
    const state = createBackendConnectionState<unknown, unknown>()
    state.setPromise(state.startAttempt(), Promise.resolve(descriptor))

    return state
  }

  it('retires the forced-local child that failed and keeps a primary still caching another host', async () => {
    // Booted with a remote registry primary, then Make primary -> This device: the cached primary is
    // the remote, the This device delete dialed the forced-local child, and that child failed.
    const remote = { baseUrl: 'https://remote.example', mode: 'remote' }
    const failed = { baseUrl: 'http://127.0.0.1:9', gatewayEndpoint: { instance_id: 'local-1' }, mode: 'local' }
    const cache = new Map([['conn:local::default', entry(failed)]])
    const primary = primaryHolding(remote)
    const cached = primary.getPromise()

    await expect(
      retireFailedDescriptor(cache, registryLocalDescriptorKeys('default', 'default'), failed, primary)
    ).resolves.toBe('conn:local::default')
    expect(cache.has('conn:local::default')).toBe(false)
    expect(primary.getPromise()).toBe(cached)
  })

  it('retires the primary only when it is the descriptor that failed', async () => {
    const failed = { baseUrl: 'http://127.0.0.1:9', gatewayEndpoint: { instance_id: 'local-1' }, mode: 'local' }
    const other = { baseUrl: 'http://127.0.0.1:10', gatewayEndpoint: { instance_id: 'local-2' }, mode: 'local' }
    const keys = registryLocalDescriptorKeys('default', 'work')

    const unrelated = primaryHolding(other)
    const unrelatedPromise = unrelated.getPromise()
    await expect(retireFailedDescriptor(new Map(), keys, failed, unrelated)).resolves.toBeNull()
    expect(unrelated.getPromise()).toBe(unrelatedPromise)

    const stale = primaryHolding({ ...failed, connectionId: 'local' })
    await expect(retireFailedDescriptor(new Map(), keys, failed, stale)).resolves.toBe('primary')
    expect(stale.getPromise()).toBeNull()
  })
})

// #170866: several panels ask a gateway that just went away. The first failure starts its replacement; the
// others must wait for that start, not cancel it and run the whole start once each.
it('requests that find the same gateway gone share one replacement start', async () => {
  const state = createBackendConnectionState<never, { gatewayEndpoint: { instance_id: string } }>()
  let starts = 0

  const ensure = () => {
    const running = state.getPromise()

    if (running) {
      return running
    }
    const instance_id = `owner-${++starts}`
    const attempt = state.startAttempt()

    const started = new Promise<{ gatewayEndpoint: { instance_id: string } }>(resolve => {
      setTimeout(() => resolve({ gatewayEndpoint: { instance_id } }), 20)
    })

    state.setPromise(attempt, started)

    return started
  }

  await ensure()

  const request = (failsAfter: number) =>
    sendProfileApiRequest({
      ensure,
      fetch: async ({ gatewayEndpoint: { instance_id } }) => {
        await new Promise(resolve => {
          setTimeout(resolve, failsAfter)
        })

        if (instance_id === 'owner-1') {
          throw new Error('Gateway ticket bootstrap failed')
        }

        return instance_id
      },
      forget: (_profile, _request, failed) =>
        retireFailedDescriptor(new Map(), [], failed, state).then(() => undefined),
      requestPath: '/api/profiles',
      routeProfile: 'default',
      timeoutMs: 1_000
    }).then(sent => sent.response)

  // The last one fails after the replacement is already up.
  await expect(Promise.all([request(0), request(0), request(5), request(60)])).resolves.toEqual(
    Array(4).fill('owner-2')
  )
  expect(starts).toBe(2)
})
