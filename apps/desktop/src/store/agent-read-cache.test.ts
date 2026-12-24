// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { evaluateRuntimeReadiness, invalidateRuntimeReadinessCache } from '@/lib/runtime-readiness'
import { $freeTierStatus, invalidateFreeTierCache, refreshFreeTierStatus, resetFreeTierStatus } from '@/store/free-tier'
import { invalidateSharedMetricsCache, readSharedMetricsConsent, saveSharedMetricsConsent } from '@/store/shared-metrics'
import type { FreeTierStatus } from '@/types/hermes'

const FREE_A: FreeTierStatus = {
  available: true,
  enabled: true,
  has_guest: true,
  label: 'Nous A',
  model: 'nous/a',
  notice_pending: false
}

const FREE_B: FreeTierStatus = { ...FREE_A, label: 'Nous B', model: 'nous/b' }

afterEach(() => {
  invalidateRuntimeReadinessCache()
  invalidateFreeTierCache()
  invalidateSharedMetricsCache()
  resetFreeTierStatus()
  vi.useRealTimers()
})

describe('per-agent read coalescing and caching', () => {
  it('coalesces concurrent runtime-readiness reads, caches per scope, skips fallbacks, and clears on invalidation', async () => {
    let resolveSetup!: (v: unknown) => void
    const req = vi.fn((method: string) => {
      if (method === 'setup.status') {
        return new Promise(r => (resolveSetup = r))
      }

      return Promise.resolve({ ok: true })
    })

    const p1 = evaluateRuntimeReadiness(req as never, { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    const p2 = evaluateRuntimeReadiness(req as never, { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    expect(req).toHaveBeenCalledTimes(2) // 1 setup.status + 1 setup.runtime_check

    resolveSetup({ provider_configured: true })
    const [r1, r2] = await Promise.all([p1, p2])
    expect(r1.ready).toBe(true)
    expect(r2.ready).toBe(true)

    // Warm hit on same scope: 0 extra RPCs.
    await evaluateRuntimeReadiness(req as never, { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    expect(req).toHaveBeenCalledTimes(2)

    // Different connection with same profile name does not share cache.
    const req2 = vi.fn(async (method: string) =>
      method === 'setup.status' ? { provider_configured: false } : { ok: false }
    )
    const rOther = await evaluateRuntimeReadiness(req2 as never, { cacheKey: 'conn-2\0a', maxAgeMs: 30_000 })
    expect(rOther.ready).toBe(false)
    expect(req2).toHaveBeenCalledTimes(2)

    // Transport fallback (both reject) is never cached.
    const failing = vi.fn(async () => {
      throw new Error('offline')
    })
    const fb = await evaluateRuntimeReadiness(failing, { cacheKey: 'conn-1\0fail', maxAgeMs: 30_000 })
    expect(fb.source).toBe('fallback')
    await evaluateRuntimeReadiness(failing, { cacheKey: 'conn-1\0fail', maxAgeMs: 30_000 })
    expect(failing).toHaveBeenCalledTimes(4)

    // Invalidation clears cached entry.
    invalidateRuntimeReadinessCache()
    const req3 = vi.fn(async () => ({ ok: true, provider_configured: true }))
    await evaluateRuntimeReadiness(req3 as never, { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    expect(req3).toHaveBeenCalledTimes(2)
  })

  it('coalesces concurrent free-tier reads, isolates late replies across scopes, and restores warm cache on return', async () => {
    let resolveA!: (v: FreeTierStatus) => void
    let resolveB!: (v: FreeTierStatus) => void
    const reqA = vi.fn(() => new Promise<FreeTierStatus>(r => (resolveA = r))) as never
    const reqB = vi.fn(() => new Promise<FreeTierStatus>(r => (resolveB = r))) as never

    let active = 'a'
    const a1 = refreshFreeTierStatus(reqA, () => active === 'a', 'conn-1', { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    const a2 = refreshFreeTierStatus(reqA, () => active === 'a', 'conn-1', { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    expect(reqA).toHaveBeenCalledTimes(1)

    // Switch to B before A answers; B answers first, then A answers late.
    active = 'b'
    resetFreeTierStatus()
    const b1 = refreshFreeTierStatus(reqB, () => active === 'b', 'conn-1', { cacheKey: 'conn-1\0b', maxAgeMs: 30_000 })
    resolveB(FREE_B)
    await b1
    expect($freeTierStatus.get()?.label).toBe('Nous B')

    resolveA(FREE_A)
    await Promise.all([a1, a2])
    // Late reply from A must NOT overwrite B's active status.
    expect($freeTierStatus.get()?.label).toBe('Nous B')

    // Returning to A restores A from cache without hitting the wire.
    active = 'a'
    await refreshFreeTierStatus(reqA, () => active === 'a', 'conn-1', { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    expect($freeTierStatus.get()?.label).toBe('Nous A')
    expect(reqA).toHaveBeenCalledTimes(1)

    // An uncached refresh (e.g. finishSignIn) invalidates prior scoped entries so a later
    // cached read pulls the new signed-in state instead of replaying the old cached value.
    const signedInReq = vi.fn(async () => ({ ...FREE_A, label: 'Nous A signed-in' }))
    await refreshFreeTierStatus(signedInReq as never)
    expect($freeTierStatus.get()?.label).toBe('Nous A signed-in')
    const afterSignIn = vi.fn(async () => ({ ...FREE_A, label: 'Nous A fresh' }))
    await refreshFreeTierStatus(afterSignIn as never, () => true, 'conn-1', { cacheKey: 'conn-1\0a', maxAgeMs: 30_000 })
    expect(afterSignIn).toHaveBeenCalledTimes(1)
    expect($freeTierStatus.get()?.label).toBe('Nous A fresh')
  })

  it('coalesces and caches shared-metrics consent per scope and clears on save or invalidation', async () => {
    let resolveConsent!: (v: unknown) => void
    const req = vi.fn(() => new Promise(r => (resolveConsent = r)))

    const p1 = readSharedMetricsConsent(req as never, { cacheKey: 'conn-1|a', maxAgeMs: 30_000 })
    const p2 = readSharedMetricsConsent(req as never, { cacheKey: 'conn-1|a', maxAgeMs: 30_000 })
    expect(req).toHaveBeenCalledTimes(1)

    resolveConsent({ decided: true, enabled: true, send: true })
    expect(await Promise.all([p1, p2])).toEqual([
      { decided: true, enabled: true, send: true },
      { decided: true, enabled: true, send: true }
    ])

    await readSharedMetricsConsent(req as never, { cacheKey: 'conn-1|a', maxAgeMs: 30_000 })
    expect(req).toHaveBeenCalledTimes(1)

    // Saving clears the cache so the next read pulls fresh state.
    const saveReq = vi.fn(async () => ({ decided: true, enabled: false, send: false }))
    await saveSharedMetricsConsent(saveReq as never, { enabled: false, send: false })
    const after = await readSharedMetricsConsent(saveReq as never, { cacheKey: 'conn-1|a', maxAgeMs: 30_000 })
    expect(after).toEqual({ decided: true, enabled: false, send: false })
    expect(saveReq).toHaveBeenCalledTimes(2)
  })
})
