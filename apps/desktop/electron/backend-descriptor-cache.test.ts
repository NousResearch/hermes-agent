import { describe, expect, it } from 'vitest'

import { assertDescriptorStillOwned, forgetFailedDescriptor, forgetStaleDescriptor, sameGatewayDescriptor } from './backend-descriptor-cache'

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
