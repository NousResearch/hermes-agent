/**
 * Ink TUI projection of the gateway's `provider.auth.changed` event stream.
 *
 * Uses `@hermes/shared/provider-auth-health` to track per-provider state and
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

export function providerAuthNoticeKey(provider: string): string {
  return `provider.auth.${provider}`
}

export function formatTuiStaleNotice(entry: ProviderAuthHealthEntry): string {
  const label = entry.provider_label || entry.provider
  const cmd = entry.cli_command ? `run \`${entry.cli_command}\` then \`/auth refresh\`` : 'sign in again, then `/auth refresh`'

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

        sink.clearNotice(providerAuthNoticeKey(result.restored.provider))
        sink.showNotice({
          key: `${providerAuthNoticeKey(result.restored.provider)}.restored`,
          kind: 'ttl',
          level: 'success',
          text: `✓ ${label} OAuth reconnected`,
          ttl_ms: 4000
        })

        return
      }

      const entry = payload as ProviderAuthHealthEntry
      const key = providerAuthBannerKey(entry)

      if (key && !state.dismissedKeys.has(key)) {
        sink.showNotice({
          key: providerAuthNoticeKey(entry.provider),
          kind: 'sticky',
          level: 'warn',
          text: formatTuiStaleNotice(entry)
        })
      } else if (entry.status === 'healthy' || entry.status === 'absent') {
        sink.clearNotice(providerAuthNoticeKey(entry.provider))
      }
    }
  }
}
