import { describe, expect, it } from 'vitest'

import {
  applyProviderAuthEvent,
  dismissProviderAuthBanner,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  hydrateProviderAuthState,
  providerAuthBannerKey,
  type ProviderAuthHealthEntry,
  visibleStaleProviders
} from './provider-auth-health'

const STALE_CODEX: ProviderAuthHealthEntry = {
  checked_at: 1000,
  cli_command: 'hermes auth add openai-codex',
  detail: 'Refresh token rejected',
  flow: 'device_code',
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
})
