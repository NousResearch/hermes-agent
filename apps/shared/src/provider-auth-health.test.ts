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
  it('keeps a shared warning until its last reporting profile drops it, without forgetting freshness', () => {
    const first = hydrateProviderAuthState(EMPTY_PROVIDER_AUTH_HEALTH_STATE, [STALE_CODEX], 'work')
    const both = hydrateProviderAuthState(first, [STALE_CODEX], 'research')
    expect(visibleStaleProviders(both)).toHaveLength(1)
    const one = hydrateProviderAuthState(both, [], 'work')
    expect(visibleStaleProviders(one)).toHaveLength(1)
    const dismissed = dismissProviderAuthBanner(one, STALE_CODEX)
    const none = hydrateProviderAuthState(dismissed, [], 'research')
    expect(Object.keys(none.entries)).toHaveLength(0)
    expect(none.dismissedKeys.size).toBe(0)
    expect(applyProviderAuthEvent(none, { ...STALE_CODEX, checked_at: 99 }).changed).toBe(false)
  })

  it('does not let borrower omissions erase independent root reports or a newer live failure', () => {
    const work = hydrateProviderAuthState(EMPTY_PROVIDER_AUTH_HEALTH_STATE, [STALE_CODEX], 'work')
    const root = hydrateProviderAuthState(work, [STALE_CODEX])
    expect(visibleStaleProviders(hydrateProviderAuthState(root, [], 'work'))).toHaveLength(1)
    expect(visibleStaleProviders(hydrateProviderAuthState(work, [], 'unrelated'))).toHaveLength(1)
    const live = applyProviderAuthEvent(work, { ...STALE_CODEX, checked_at: 101 }).state
    const late = hydrateProviderAuthState(live, [], 'work', null, work.lastCheckedAt)
    expect(visibleStaleProviders(late)).toHaveLength(1)
    expect(visibleStaleProviders(hydrateProviderAuthState(late, [], 'work'))).toHaveLength(0)
    expect(visibleStaleProviders(hydrateProviderAuthState(work, []))).toHaveLength(0)
  })

  it('tracks only observed borrowers, including when a profile takes over its own login', () => {
    const reported = { ...STALE_CODEX, snapshotProfiles: ['unrelated'] }
    const root = hydrateProviderAuthState(EMPTY_PROVIDER_AUTH_HEALTH_STATE, [reported])
    const work = hydrateProviderAuthState(root, [reported], 'work')
    const again = hydrateProviderAuthState(work, [reported], 'work')
    expect(visibleStaleProviders(again)[0]?.snapshotProfiles).toEqual(['', 'work'])
    const own = { ...STALE_CODEX, profile: 'work', status: 'healthy' }
    const separate = hydrateProviderAuthState(again, [own], 'work')
    expect(visibleStaleProviders(separate)[0]?.snapshotProfiles).not.toContain('work')
    expect(Object.values(separate.entries)).toHaveLength(2)
    expect(clearProviderAuthConnection(separate, null).entries).toEqual({})
  })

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
