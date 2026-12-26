import { describe, expect, it } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import {
  assertDescriptorStillOwned,
  forgetFailedDescriptor,
  forgetPrimaryStaleDescriptor,
  forgetStaleConnectionDescriptor,
  forgetStaleDescriptor,
  sameGatewayDescriptor
} from './backend-descriptor-cache'
import { backendScopeKey } from './connection-registry'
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
    const local = { connectionPromise: Promise.resolve({ baseUrl: 'http://127.0.0.1:9', gatewayEndpoint: { instance_id: 'local' } }) }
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
    const stale = { connectionPromise: new Promise(r => { resolve = r }) }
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

describe('retiring a named profile that rides an SSH connection\'s default backend', () => {
  // A default attached to the host's gateway (`transport: 'ssh'`) is not shared any more
  // (ssh-gateway-named-profile.test.ts); the retire rule still holds for a shared default.
  const endpoint = { instance_id: 'gw-1' }
  const scope = (profile: string) => backendScopeKey('box', profile)

  async function pooledDefault() {
    const cache = new Map<string, { connectionPromise: Promise<unknown> | null }>()
    const entry = { connectionPromise: Promise.resolve({ baseUrl: 'http://127.0.0.1:5556', connectionId: 'box', gatewayEndpoint: endpoint }) }
    cache.set(scope('default'), entry)
    // The descriptor a request for "work" gets, exactly as main hands it out.
    const shared = await resolveSharedSshProfileBackend({ id: 'box', kind: 'ssh', remoteProfile: '' }, 'work', {
      ensureDefault: () => entry.connectionPromise as Promise<{ baseUrl: string }>,
      listProfiles: async () => ({ profiles: [{ name: 'default' }, { name: 'work' }] })
    })

    return { cache, shared }
  }

  it('a stale shared descriptor retires the connection\'s default entry, so the redial attaches again', async () => {
    const { cache, shared } = await pooledDefault()
    expect(shared).toMatchObject({ profile: 'work', sharedRemote: true })
    expect(cache.has(scope('work'))).toBe(false)

    expect(await forgetStaleConnectionDescriptor(cache, scope, 'work', shared)).toBe(scope('default'))
    expect(cache.size).toBe(0)
  })

  it('leaves the default entry when it holds another descriptor, and without a failed one', async () => {
    const { cache, shared } = await pooledDefault()
    expect(await forgetStaleConnectionDescriptor(cache, scope, 'work', { ...shared, gatewayEndpoint: { ...endpoint } })).toBeNull()
    expect(await forgetStaleConnectionDescriptor(cache, scope, 'work')).toBeNull()
    expect(cache.has(scope('default'))).toBe(true)
  })
})

describe('retiring the primary backend promise on stale-endpoint errors (#164424)', () => {
  const endpoint1 = { instance_id: 'gw-1' }
  const endpoint2 = { instance_id: 'gw-2' }
  const staleDesc = { baseUrl: 'http://127.0.0.1:8001', gatewayEndpoint: endpoint1 }
  const freshDesc = { baseUrl: 'http://127.0.0.1:8002', gatewayEndpoint: endpoint2 }

  it('retires the cached primary once across concurrent stale failures and returns false when already empty', async () => {
    const state = createBackendConnectionState<unknown, typeof staleDesc>()
    const attempt = state.startAttempt()
    const resolved = Promise.resolve(staleDesc)
    state.setPromise(attempt, resolved)
    await resolved

    const results = await Promise.all([
      forgetPrimaryStaleDescriptor(state, staleDesc),
      forgetPrimaryStaleDescriptor(state, staleDesc),
      forgetPrimaryStaleDescriptor(state, staleDesc)
    ])

    expect(results.filter(Boolean)).toHaveLength(1)
    expect(state.getPromise()).toBeNull()
    expect(await forgetPrimaryStaleDescriptor(state, staleDesc)).toBe(false)
  })

  it('never evicts a newer in-flight startHermes() promise when a late caller forgets an older descriptor', async () => {
    const state = createBackendConnectionState<unknown, typeof staleDesc>()
    const firstAttempt = state.startAttempt()
    const firstPromise = Promise.resolve(staleDesc)
    state.setPromise(firstAttempt, firstPromise)
    await firstPromise

    // Request 1 retires staleDesc and starts a fresh ensure that is still pending.
    expect(await forgetPrimaryStaleDescriptor(state, staleDesc)).toBe(true)
    let resolveFresh: (value: typeof freshDesc) => void = () => undefined
    const pendingFresh = new Promise<typeof freshDesc>(resolve => {
      resolveFresh = resolve
    })
    const secondAttempt = state.startAttempt()
    state.setPromise(secondAttempt, pendingFresh)

    // Request 2 arrives late with the old staleDesc: must NOT evict pendingFresh or block on it.
    expect(await forgetPrimaryStaleDescriptor(state, staleDesc)).toBe(false)
    expect(state.getPromise()).toBe(pendingFresh)

    // Even after pendingFresh resolves to freshDesc, staleDesc still must not evict it.
    resolveFresh(freshDesc)
    await pendingFresh
    expect(await forgetPrimaryStaleDescriptor(state, staleDesc)).toBe(false)
    expect(state.getPromise()).toBe(pendingFresh)
  })
})
