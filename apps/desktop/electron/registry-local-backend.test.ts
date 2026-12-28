import { describe, expect, it } from 'vitest'

import { ensureRegistryLocalBackend, type RegistryLocalBackendDeps } from './registry-local-backend'

interface Entry {
  connectionPromise: Promise<any> | null
}

// Inert deps: no process, no filesystem, no dial leaves this map. Each call is recorded.
function deps(overrides: Partial<RegistryLocalBackendDeps<Entry>> = {}) {
  const calls: string[] = []
  const pool = new Map<string, Entry>()

  const d: RegistryLocalBackendDeps<Entry> = {
    assertCanStart: key => calls.push(`gate:${key}`),
    backendPool: pool,
    delegate: async () => (calls.push('delegate'), { mode: 'remote' }),
    dialForcedLocal: async (key, _entry, opts) => (calls.push(`dial:${key}:${opts.poolKey}`), { mode: 'local' }),
    globalRemote: () => false,
    localProfileExists: () => true,
    logSpawnFailure: label => calls.push(`log:${label}`),
    newEntry: () => ({ connectionPromise: null }),
    profileRemoteOverride: () => false,
    ...overrides
  }

  return { calls, d, pool }
}

describe('ensureRegistryLocalBackend', () => {
  it('keeps the v1 delegation for an ordinary local route', async () => {
    const { calls, d } = deps()

    await expect(ensureRegistryLocalBackend(d, null, { passive: false })).resolves.toEqual({ mode: 'remote' })
    expect(calls).toEqual(['gate:default', 'delegate'])
  })

  it('pools a This device mutation as one forced-local child and never delegates', async () => {
    const { calls, d, pool } = deps({ globalRemote: () => true })
    const first = ensureRegistryLocalBackend(d, null, { passive: false, thisDeviceOnly: true })
    const second = ensureRegistryLocalBackend(d, null, { passive: false, thisDeviceOnly: true })

    await expect(first).resolves.toEqual({ mode: 'local' })
    expect(second).toBe(first)
    expect([...pool.keys()]).toEqual(['conn:local::default'])
    expect(calls).toEqual(['gate:default', 'dial:default:conn:local::default', 'gate:default'])
  })

  it('logs and forgets a failed forced-local dial so the next call redials', async () => {
    const { calls, d, pool } = deps({ dialForcedLocal: async () => Promise.reject(new Error('boom')) })

    await expect(ensureRegistryLocalBackend(d, null, { passive: false, thisDeviceOnly: true })).rejects.toThrow('boom')
    expect(pool.size).toBe(0)
    expect(calls).toContain('log:"default" (forced-local)')
  })
})
