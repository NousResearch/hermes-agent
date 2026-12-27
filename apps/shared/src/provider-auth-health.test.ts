import { describe, expect, it } from 'vitest'

import {
  applyProviderAuthEvent,
  clearProviderAuthConnection,
  dismissProviderAuthBanner,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  hydrateProviderAuthState,
  providerAuthBannerKey,
  providerAuthEntryKey,
  type ProviderAuthHealthEntry,
  visibleStaleProviders
} from './provider-auth-health'

const STALE_CODEX: ProviderAuthHealthEntry = {
  checked_at: 100,
  cli_command: 'hermes auth add openai-codex',
  connectionId: null,
  detail: 'Codex token expired',
  profile: null,
  provider: 'openai-codex',
  provider_label: 'OpenAI Codex',
  reason: 'refresh_rejected',
  status: 'stale'
}

function assertGlobalInvariants(
  state: typeof EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  oracleMaxTs: Map<string, number>
): void {
  for (const entry of Object.values(state.entries)) {
    expect(entry.connectionId).not.toBe('spoofed')
    expect(entry.status).not.toBe('absent')
  }
  for (const [k, maxTs] of oracleMaxTs.entries()) {
    expect(state.lastCheckedAt[k]).toBe(maxTs)
  }
}

describe('provider-auth-health reducer', () => {
  it('tracks stale transitions, session-scoped dismissals, and auto-restores on healthy', () => {
    const s1 = applyProviderAuthEvent(EMPTY_PROVIDER_AUTH_HEALTH_STATE, STALE_CODEX)
    expect(s1.changed).toBe(true)
    expect(s1.restored).toBeNull()
    expect(visibleStaleProviders(s1.state)).toEqual([STALE_CODEX])

    const dismissed = dismissProviderAuthBanner(s1.state, STALE_CODEX)
    expect(visibleStaleProviders(dismissed)).toEqual([])
    expect(providerAuthBannerKey(STALE_CODEX)).not.toBeNull()

    // Different failure detail resurfaces; healthy clears dismissals and flags restored.
    const s2 = applyProviderAuthEvent(dismissed, { ...STALE_CODEX, detail: 'HTTP 401' })
    expect(visibleStaleProviders(s2.state)).toHaveLength(1)

    const s3 = applyProviderAuthEvent(s2.state, { ...STALE_CODEX, detail: '', reason: null, status: 'healthy' })
    expect(s3.restored?.provider).toBe('openai-codex')
    expect(visibleStaleProviders(s3.state)).toEqual([])
    expect(s3.state.dismissedKeys.size).toBe(0)
  })

  it('preserves untouched entries by reference but replaces an accepted report even at the same timestamp', () => {
    const work = { ...STALE_CODEX, profile: 'work' }
    const key = providerAuthEntryKey(work.provider, work.profile, 'gw-a')
    const first = hydrateProviderAuthState(EMPTY_PROVIDER_AUTH_HEALTH_STATE, [work], work.profile, 'gw-a')

    const healthy = { ...STALE_CODEX, detail: null, reason: null, status: 'healthy' }
    const other = hydrateProviderAuthState(first, [healthy], null, 'gw-a')
    expect(other.entries[key]).toBe(first.entries[key])

    const repeated = hydrateProviderAuthState(other, [work], work.profile, 'gw-a')
    expect(repeated.entries[key]).toEqual(first.entries[key])
    expect(repeated.entries[key]).not.toBe(first.entries[key])
  })

  it('satisfies freshness, absent-tombstone, wire-connectionId, and connection-reset invariants over randomized streams', () => {
    // Deterministic PRNG (LCG high bits — avoids low-bit parity alternation) for 200-step verification.
    let seed = 0x51a7_c0de
    const nextInt = (max: number) => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return (seed >>> 16) % max
    }

    const conns = [null, 'gw-a', 'gw-b'] as const
    const profiles = [null, 'work'] as const
    const providers = ['openai-codex', 'anthropic', 'nous'] as const
    const statuses = ['stale', 'healthy', 'absent'] as const

    let state = EMPTY_PROVIDER_AUTH_HEALTH_STATE
    const oracleMaxTs = new Map<string, number>()
    let hydrateCount = 0
    let namedProfileCount = 0
    let resetCount = 0

    for (let step = 0; step < 200; step++) {
      const conn = conns[nextInt(conns.length)]
      const profile = profiles[nextInt(profiles.length)]
      const provider = providers[nextInt(providers.length)]
      const status = statuses[nextInt(statuses.length)]
      const ts = 1 + nextInt(50)
      const op = nextInt(10)
      const key = providerAuthEntryKey(provider, profile, conn)
      if (profile !== null) {
        namedProfileCount++
      }

      if (op === 0) {
        resetCount++
        // Connection reset must clear 100% of `conn` and 0% of every other connection.
        const beforeOther = Object.entries(state.entries).filter(([, e]) => (e.connectionId ?? null) !== conn)
        state = clearProviderAuthConnection(state, conn)
        expect(Object.values(state.entries).filter(e => (e.connectionId ?? null) === conn)).toHaveLength(0)
        expect(Object.entries(state.entries).filter(([, e]) => (e.connectionId ?? null) !== conn)).toEqual(beforeOther)
        for (const k of Array.from(oracleMaxTs.keys())) {
          if (k.startsWith(`${conn ?? ''}\u0000`)) {
            oracleMaxTs.delete(k)
          }
        }
      } else if (op === 1) {
        hydrateCount++
        // Hydrate snapshot omitting other providers reconciles omitted entries while honoring tombstones.
        const payload = { ...STALE_CODEX, checked_at: ts, connectionId: 'spoofed', profile, provider, status }
        state = hydrateProviderAuthState(state, [payload], profile, conn)
        const prev = oracleMaxTs.get(key) ?? 0
        if (ts >= prev) {
          oracleMaxTs.set(key, ts)
        }
        // Every other provider in the same (conn, profile) scope was omitted and must be removed.
        for (const entry of Object.values(state.entries)) {
          if ((entry.connectionId ?? null) === conn && (entry.profile ?? null) === profile) {
            expect(entry.provider).toBe(provider)
          }
        }
      } else {
        // Wire-supplied `connectionId: 'spoofed'` must NEVER leak into state.
        const payload = { ...STALE_CODEX, checked_at: ts, connectionId: 'spoofed', profile, provider, status }
        const res = applyProviderAuthEvent(state, payload, conn)
        const prev = oracleMaxTs.get(key) ?? 0
        if (ts < prev) {
          expect(res.changed).toBe(false)
          expect(res.entry).toBeNull()
        } else {
          oracleMaxTs.set(key, ts)
          expect(res.entry?.connectionId ?? null).toBe(conn)
        }
        state = res.state
        if (op === 2 && res.entry?.status === 'stale') {
          state = dismissProviderAuthBanner(state, res.entry)
        }
      }

      assertGlobalInvariants(state, oracleMaxTs)
    }

    expect(hydrateCount).toBeGreaterThan(0)
    expect(namedProfileCount).toBeGreaterThan(0)
    expect(resetCount).toBeGreaterThan(0)

    // Snapshot omission race: an empty snapshot started BEFORE a live 401 must not wipe the 401,
    // while a snapshot started AFTER the entry reconciles a genuine omission.
    const baselineBefore401 = { ...EMPTY_PROVIDER_AUTH_HEALTH_STATE.lastCheckedAt }
    const afterLive401 = applyProviderAuthEvent(EMPTY_PROVIDER_AUTH_HEALTH_STATE, { ...STALE_CODEX, checked_at: 200 }).state
    const afterInFlightEmpty = hydrateProviderAuthState(afterLive401, [], null, null, baselineBefore401)
    expect(visibleStaleProviders(afterInFlightEmpty)).toHaveLength(1)
    const afterSubsequentEmpty = hydrateProviderAuthState(afterInFlightEmpty, [], null, null, {
      ...afterInFlightEmpty.lastCheckedAt
    })
    expect(visibleStaleProviders(afterSubsequentEmpty)).toHaveLength(0)
  })
})
