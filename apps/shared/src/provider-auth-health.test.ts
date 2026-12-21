import { describe, expect, it } from 'vitest'

import {
  applyProviderAuthEvent,
  clearProviderAuthConnection,
  dismissProviderAuthBanner,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  hydrateProviderAuthState,
  providerAuthBannerKey,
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

describe('provider-auth-health reducer', () => {
  it('tracks stale transitions, session-scoped dismissals, and auto-restores on healthy', () => {
    const step1 = applyProviderAuthEvent(EMPTY_PROVIDER_AUTH_HEALTH_STATE, STALE_CODEX)

    expect(step1.changed).toBe(true)
    expect(step1.restored).toBeNull()
    expect(visibleStaleProviders(step1.state)).toEqual([STALE_CODEX])

    const dismissed = dismissProviderAuthBanner(step1.state, STALE_CODEX)

    expect(visibleStaleProviders(dismissed)).toEqual([])
    expect(providerAuthBannerKey(STALE_CODEX)).not.toBeNull()

    // Different failure detail produces a new banner key and resurfaces.
    const step2 = applyProviderAuthEvent(dismissed, { ...STALE_CODEX, detail: 'HTTP 401' })

    expect(visibleStaleProviders(step2.state)).toHaveLength(1)

    // Restoring to healthy clears dismissals and flags `restored`.
    const step3 = applyProviderAuthEvent(step2.state, {
      ...STALE_CODEX,
      detail: '',
      reason: null,
      status: 'healthy'
    })

    expect(step3.restored?.provider).toBe('openai-codex')
    expect(visibleStaleProviders(step3.state)).toEqual([])
    expect(step3.state.dismissedKeys.size).toBe(0)
  })

  it('hydrates multiple providers deterministically and drops absent entries', () => {
    const hydrated = hydrateProviderAuthState(EMPTY_PROVIDER_AUTH_HEALTH_STATE, [
      STALE_CODEX,
      { ...STALE_CODEX, provider: 'anthropic', provider_label: 'Anthropic' }
    ])

    expect(visibleStaleProviders(hydrated).map(entry => entry.provider)).toEqual(['anthropic', 'openai-codex'])

    const removed = applyProviderAuthEvent(hydrated, { ...STALE_CODEX, status: 'absent' })

    expect(visibleStaleProviders(removed.state).map(entry => entry.provider)).toEqual(['anthropic'])
  })

  it('isolates gateways with the same profile/provider and ignores older delayed snapshots', () => {
    const aStale = applyProviderAuthEvent(EMPTY_PROVIDER_AUTH_HEALTH_STATE, { ...STALE_CODEX, checked_at: 200 }, 'gw-a')
    const bStale = applyProviderAuthEvent(aStale.state, { ...STALE_CODEX, checked_at: 200 }, 'gw-b')

    expect(visibleStaleProviders(bStale.state)).toHaveLength(2)

    // Recovering gw-b must not clear gw-a.
    const bHealthy = applyProviderAuthEvent(
      bStale.state,
      { ...STALE_CODEX, checked_at: 210, detail: '', reason: null, status: 'healthy' },
      'gw-b'
    )

    expect(visibleStaleProviders(bHealthy.state)).toHaveLength(1)
    expect(visibleStaleProviders(bHealthy.state)[0]?.connectionId).toBe('gw-a')

    // An older connect-time healthy snapshot (checked_at: 100) must not overwrite newer live stale (200).
    const afterLateSnapshot = hydrateProviderAuthState(
      bHealthy.state,
      [{ ...STALE_CODEX, checked_at: 100, detail: '', reason: null, status: 'healthy' }],
      null,
      'gw-a'
    )

    expect(visibleStaleProviders(afterLateSnapshot)).toHaveLength(1)
    expect(visibleStaleProviders(afterLateSnapshot)[0]?.status).toBe('stale')

    // A reconnect snapshot omitting Codex (even if remaining Anthropic has an older checked_at: 100)
    // must remove Codex instead of keeping its warning forever.
    const afterReconnectWithoutCodex = hydrateProviderAuthState(
      afterLateSnapshot,
      [{ ...STALE_CODEX, checked_at: 100, provider: 'anthropic', provider_label: 'Anthropic' }],
      null,
      'gw-a'
    )

    expect(visibleStaleProviders(afterReconnectWithoutCodex).map(e => e.provider)).toEqual(['anthropic'])

    // Clearing the primary connection preserves secondary gateway entries AND dismissals.
    const withPrimary = applyProviderAuthEvent(afterReconnectWithoutCodex, { ...STALE_CODEX, checked_at: 300 }).state
    const secEntry = visibleStaleProviders(withPrimary).find(e => e.connectionId === 'gw-a')!
    const dismissedSec = dismissProviderAuthBanner(withPrimary, secEntry)
    const afterPrimaryReset = clearProviderAuthConnection(dismissedSec, null)

    expect(visibleStaleProviders(afterPrimaryReset)).toHaveLength(0)
    expect(Object.values(afterPrimaryReset.entries).every(e => Boolean(e.connectionId))).toBe(true)
    expect(afterPrimaryReset.dismissedKeys.size).toBe(1)

    // Astra #6: absent@200 must not be resurrected by delayed snapshot stale@100;
    // Astra #8: wire-supplied connectionId is ignored when transport says primary (null).
    const afterAbsent = applyProviderAuthEvent(
      EMPTY_PROVIDER_AUTH_HEALTH_STATE,
      { ...STALE_CODEX, checked_at: 200, connectionId: 'spoofed-gw', status: 'absent' }
    ).state
    const afterLateStale = hydrateProviderAuthState(afterAbsent, [{ ...STALE_CODEX, checked_at: 100 }])
    expect(visibleStaleProviders(afterLateStale)).toHaveLength(0)
  })
})
