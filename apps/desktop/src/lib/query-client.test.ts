import type { ModelOptionsResult } from '@hermes/shared'
import { beforeEach, describe, expect, it } from 'vitest'

import { invalidateProfileScopedQueries, keepWarmNousRow, queryClient, shouldRetryQuery } from './query-client'

function invalidated(key: unknown[]): boolean {
  return queryClient.getQueryState(key)?.isInvalidated ?? false
}

describe('invalidateProfileScopedQueries', () => {
  beforeEach(() => {
    queryClient.clear()
  })

  it('invalidates profile-scoped caches and leaves account/global caches intact', () => {
    const profileScoped = [
      ['hermes-config-record'],
      ['hermes-config-schema'],
      ['skills-list'],
      ['toolsets-list'],
      ['model-options', 'global'],
      ['command-palette', 'sessions'],
      ['session-picker', 'sessions']
    ]

    const global = [
      ['billing', 'state'],
      ['billing', 'subscription'],
      ['marketplace-themes', 'all'],
      ['marketplace-themes-settings', 'x'],
      ['onboarding-model-options', 'y'],
      ['contrib-logs-tail']
    ]

    for (const key of [...profileScoped, ...global]) {
      queryClient.setQueryData(key, { seeded: true })
    }

    invalidateProfileScopedQueries()

    for (const key of profileScoped) {
      expect(invalidated(key), `${JSON.stringify(key)} should be invalidated`).toBe(true)
    }

    for (const key of global) {
      expect(invalidated(key), `${JSON.stringify(key)} should be left intact`).toBe(false)
    }
  })

  it('preserves owner-scoped model-options, slash-completions, and bot roster on profileOnly invalidation', () => {
    const preserved = [
      ['model-options', 'default', 'global'],
      ['model-options', 'research', 'rt:1', 'owner', 'remote-a'],
      ['slash-completions', 'catalog:remote-a::research'],
      ['hermes-bots', 'roster', 'remote-a']
    ]
    const stillInvalidated = [
      ['model-options', 'global'],
      ['slash-completions', 'catalog:unscoped'],
      ['hermes-config-record'],
      ['skills-list']
    ]

    for (const key of [...preserved, ...stillInvalidated]) {
      queryClient.setQueryData(key, { seeded: true })
    }

    invalidateProfileScopedQueries({ profileOnly: true })

    for (const key of preserved) {
      expect(invalidated(key), `${JSON.stringify(key)} should survive profileOnly`).toBe(false)
    }
    for (const key of stillInvalidated) {
      expect(invalidated(key), `${JSON.stringify(key)} should still be invalidated`).toBe(true)
    }

    // Full invalidation (connection switch / reconnect) still clears everything.
    invalidateProfileScopedQueries()
    for (const key of preserved) {
      expect(invalidated(key), `${JSON.stringify(key)} should clear on full invalidation`).toBe(true)
    }
  })

  it('invalidates unknown/non-string-rooted keys by default (correctness-safe)', () => {
    queryClient.setQueryData(['some-future-profile-query'], 1)
    queryClient.setQueryData([{ scope: 'weird' }], 1)

    invalidateProfileScopedQueries()

    expect(invalidated(['some-future-profile-query'])).toBe(true)
    expect(invalidated([{ scope: 'weird' }])).toBe(true)
  })
})

const warm: ModelOptionsResult = {
  providers: [
    {
      models: ['example/model-a', 'example/model-free:free'],
      name: 'Nous Portal',
      slug: 'nous',
      unavailable_models: [],
      usage_basis: 'example/model-a',
      usage_basis_name: 'Model A',
      usage_free_models: ['example/model-free:free'],
      usage_multipliers: { 'example/model-a': 1 }
    }
  ]
}

const pending: ModelOptionsResult = {
  providers: [
    {
      free_tier_pending: true,
      models: ['example/model-a', 'example/model-free:free'],
      name: 'Nous Portal',
      slug: 'nous',
      unavailable_models: ['example/model-a', 'example/model-free:free']
    }
  ]
}

describe('keepWarmNousRow', () => {
  it('keeps the last warm multiplier / Free chips while a cache-only read is still pending', () => {
    const merged = keepWarmNousRow(warm, pending) as ModelOptionsResult
    const row = merged.providers?.[0]

    expect(row?.usage_multipliers).toEqual(warm.providers?.[0].usage_multipliers)
    expect(row?.usage_basis).toBe('example/model-a')
    expect(row?.usage_basis_name).toBe('Model A')
    expect(row?.usage_free_models).toEqual(['example/model-free:free'])
    expect(row?.unavailable_models).toEqual([])
    // Still pending, so the menu keeps re-reading until the warm row lands.
    expect(row?.free_tier_pending).toBe(true)
  })

  it('takes a warm reply as is, and leaves a first pending reply alone', () => {
    expect(keepWarmNousRow(pending, warm)).toEqual(warm)
    expect(keepWarmNousRow(undefined, pending)).toEqual(pending)
  })

  it('keeps the warm chips across several pending replies in a row', () => {
    const once = keepWarmNousRow(warm, pending)
    const twice = keepWarmNousRow(once, structuredClone(pending)) as ModelOptionsResult
    const row = twice.providers?.[0]

    expect(row?.usage_multipliers).toEqual(warm.providers?.[0].usage_multipliers)
    expect(row?.unavailable_models).toEqual([])
  })

  it("keeps the warm subscription-billed ids (no Free chip) on the pending row's fresh plan_usage", () => {
    const gauges = [{ label: 'day', left_fraction: 0.5, style: 'bar' }]
    const fresh = [{ label: 'day', left_fraction: 0.2, style: 'bar' }]

    const warmSubscribed: ModelOptionsResult = {
      providers: [
        {
          ...warm.providers![0],
          plan_usage: { gauges, kind: 'usage_window', subscription_model_ids: ['example/model-sub'] },
          usage_free_models: [...(warm.providers![0].usage_free_models ?? []), 'example/model-sub']
        }
      ]
    }

    const pendingSubscribed: ModelOptionsResult = {
      providers: [{ ...pending.providers![0], plan_usage: { gauges: fresh, kind: 'usage_window' } }]
    }

    const row = (keepWarmNousRow(warmSubscribed, pendingSubscribed) as ModelOptionsResult).providers?.[0]

    expect(row?.usage_free_models).toContain('example/model-sub')
    expect(row?.plan_usage?.subscription_model_ids).toEqual(['example/model-sub'])
    // The gauges are the pending row's own (fresh), not the warm row's.
    expect(row?.plan_usage?.gauges).toEqual(fresh)
  })
})

describe('shouldRetryQuery', () => {
  it('allows exactly one retry for a transient failure', () => {
    expect(shouldRetryQuery(0, new Error('502: bad gateway'))).toBe(true)
    expect(shouldRetryQuery(0, new Error('socket hang up'))).toBe(true)
    expect(shouldRetryQuery(1, new Error('502: bad gateway'))).toBe(false)
    expect(shouldRetryQuery(2, new Error('502: bad gateway'))).toBe(false)
  })

  it('stops immediately on a timeout or abort', () => {
    const timedOut = new Error('Timed out waiting for Hermes backend after 30000ms')
    const etimedout = Object.assign(new Error('connect ETIMEDOUT'), { code: 'ETIMEDOUT' })
    const aborted = Object.assign(new Error('The operation was aborted'), { name: 'AbortError' })
    const diskTimeout = Object.assign(new Error('write timed out'), { code: 'ETIMEDOUT' })

    for (const error of [timedOut, etimedout, aborted, diskTimeout]) {
      expect(shouldRetryQuery(0, error)).toBe(false)
    }
  })

  it('does not retry an AbortError cancellation', () => {
    const aborted = Object.assign(new Error('This operation was aborted'), { name: 'AbortError' })
    const signalled = new Error('signal is aborted without reason')
    const messageOnly = new Error('The operation was aborted')

    for (const error of [aborted, signalled, messageOnly]) {
      expect(shouldRetryQuery(0, error)).toBe(false)
    }
  })

  it('retries connection aborts that are not cancellations, exactly once', () => {
    const econnaborted = Object.assign(new Error('connect ECONNABORTED'), { code: 'ECONNABORTED' })
    const connectionAborted = new Error('net::ERR_CONNECTION_ABORTED')
    // A mid-response TCP reset reaches the renderer as a bare Error('aborted').
    const transportAborted = new Error('aborted')

    for (const error of [econnaborted, connectionAborted, transportAborted]) {
      expect(shouldRetryQuery(0, error)).toBe(true)
      expect(shouldRetryQuery(1, error)).toBe(false)
    }
  })

  it('stops immediately when the local disk is full', () => {
    const enospc = Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' })
    const edquot = Object.assign(new Error('EDQUOT: disk quota exceeded'), { code: 'EDQUOT' })
    const sqliteFull = new Error('SQLITE_FULL: database or disk is full')
    const diskFull = new Error('disk_full')

    for (const error of [enospc, edquot, sqliteFull, diskFull, 'no space left on device']) {
      expect(shouldRetryQuery(0, error)).toBe(false)
    }
  })

  it('stops immediately on 4xx answers, except 408 and 429', () => {
    expect(shouldRetryQuery(0, Object.assign(new Error('404: no such session'), { statusCode: 404 }))).toBe(false)
    expect(shouldRetryQuery(0, Object.assign(new Error('403: forbidden'), { status: 403 }))).toBe(false)
    expect(shouldRetryQuery(0, { response: { status: 400 } })).toBe(false)
    // The renderer's invoke wrapper strips the error to its message prefix.
    expect(shouldRetryQuery(0, new Error('404: no such session'))).toBe(false)
    expect(shouldRetryQuery(0, Object.assign(new Error('429: slow down'), { statusCode: 429 }))).toBe(true)
    expect(shouldRetryQuery(0, new Error('408: request timeout'))).toBe(true)
  })
})
