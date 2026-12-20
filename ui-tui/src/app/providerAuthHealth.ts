/**
 * Ink TUI projection of the gateway's `provider.auth.changed` event stream.
 *
 * Uses `@hermes/shared/provider-auth-health` to track per-(profile, provider) state and
 * renders stale/restored transitions through the TUI's keyed status-bar notice
 * spine so the transcript never scrolls and the notice auto-clears on restore.
 */

import {
  applyProviderAuthEvent,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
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
    getState: () => state,
    handleEvent: (payload: unknown): void => {
      const result = applyProviderAuthEvent(state, payload)

      if (!result.changed) {
        return
      }

      state = result.state

      if (result.restored) {
        const label = result.restored.provider_label || result.restored.provider
        const noticeKey = providerAuthNoticeKey(result.restored.provider, result.restored.profile)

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

      const entry = payload as ProviderAuthHealthEntry
      const key = providerAuthBannerKey(entry)
      const noticeKey = providerAuthNoticeKey(entry.provider, entry.profile)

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
    }
  }
}
