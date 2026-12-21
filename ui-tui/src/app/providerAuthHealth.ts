/**
 * Ink TUI projection of the gateway's `provider.auth.changed` event stream.
 *
 * Uses `@hermes/shared/provider-auth-health` to track per-(profile, provider) state and
 * renders stale/restored transitions through the TUI's keyed status-bar notice spine.
 */

import {
  applyProviderAuthEvent,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  hydrateProviderAuthState,
  providerAuthBannerKey,
  type ProviderAuthHealthEntry,
  type ProviderAuthHealthState
} from '@hermes/shared/provider-auth-health'

export interface TuiNoticeSink {
  clearNotice: (key: string | undefined) => void
  showNotice: (payload: {
    key: string
    kind: 'sticky' | 'ttl'
    level: 'info' | 'success' | 'warn'
    text: string
    ttl_ms?: number
  }) => void
}

export function providerAuthNoticeKey(provider: string, profile?: null | string): string {
  const scope = profile?.trim()

  return scope ? `provider.auth.${scope}.${provider}` : `provider.auth.${provider}`
}

export function formatTuiStaleNotice(entry: ProviderAuthHealthEntry): string {
  const label = entry.provider_label || entry.provider

  if (entry.reason === 'probe_unreachable') {
    return `⚠ ${label} verification unavailable — retry Refresh when back online`
  }

  const cmd = entry.cli_command ? `run \`${entry.cli_command}\` to reconnect` : 'sign in again to reconnect'

  return `⚠ ${label} OAuth expired — ${cmd}`
}

export function createProviderAuthHealthHandler(sink: TuiNoticeSink) {
  let state: ProviderAuthHealthState = EMPTY_PROVIDER_AUTH_HEALTH_STATE

  return {
    handleEvent: (payload: unknown): void => {
      const result = applyProviderAuthEvent(state, payload)

      if (!result.changed || !result.entry) {
        state = result.state

        return
      }

      state = result.state
      const entry = result.entry
      const noticeKey = providerAuthNoticeKey(entry.provider, entry.profile)

      if (result.restored) {
        const label = result.restored.provider_label || result.restored.provider

        sink.clearNotice(noticeKey)
        sink.showNotice({
          key: `${noticeKey}.restored`,
          kind: 'ttl',
          level: 'success',
          text: `✓ ${label} OAuth reconnected`,
          ttl_ms: 4000
        })

        return
      }

      const key = providerAuthBannerKey(entry)

      if (key && !state.dismissedKeys.has(key)) {
        sink.showNotice({
          key: noticeKey,
          kind: 'sticky',
          level: 'warn',
          text: formatTuiStaleNotice(entry)
        })
      } else if (entry.status === 'healthy' || entry.status === 'absent') {
        sink.clearNotice(noticeKey)
      }
    },
    snapshotBaseline: (): Readonly<Record<string, number>> => ({ ...state.lastCheckedAt }),
    hydrate: (providers: readonly unknown[], baselineCheckedAt?: Readonly<Record<string, number>>): void => {
      const prev = state
      const next = hydrateProviderAuthState(prev, providers, undefined, undefined, baselineCheckedAt)
      state = next

      for (const [key, oldEntry] of Object.entries(prev.entries)) {
        if (!next.entries[key] || next.entries[key].status === 'healthy') {
          sink.clearNotice(providerAuthNoticeKey(oldEntry.provider, oldEntry.profile))
        }
      }

      for (const entry of Object.values(next.entries)) {
        const key = providerAuthBannerKey(entry)

        if (key && !next.dismissedKeys.has(key)) {
          sink.showNotice({
            key: providerAuthNoticeKey(entry.provider, entry.profile),
            kind: 'sticky',
            level: 'warn',
            text: formatTuiStaleNotice(entry)
          })
        }
      }
    }
  }
}
