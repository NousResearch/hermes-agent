/**
 * Desktop projection of the gateway's `provider.auth.changed` event stream.
 *
 * Uses the shared `@hermes/shared` reducer for session-scoped dismissal keys and
 * projects active stale OAuth providers onto Desktop's persistent top-center
 * NotificationStack (with one-click Sign in + Refresh actions) and native OS
 * notifications when backgrounded.
 */

import {
  applyProviderAuthEvent,
  dismissProviderAuthBanner,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  hydrateProviderAuthState,
  providerAuthBannerKey,
  type ProviderAuthHealthEntry,
  type ProviderAuthHealthState
} from '@hermes/shared'
import { atom } from 'nanostores'

import { activeGateway } from '@/store/gateway'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { dismissNotification, notify } from '@/store/notifications'
import { startManualProviderOAuth } from '@/store/onboarding'

export const $providerAuthHealth = atom<ProviderAuthHealthState>(EMPTY_PROVIDER_AUTH_HEALTH_STATE)

const refreshingProviders = new Set<string>()

function toastId(provider: string): string {
  return `provider-auth:${provider}`
}

function showStaleNotification(entry: ProviderAuthHealthEntry, refreshing = false): void {
  const label = entry.provider_label || entry.provider
  const profile = entry.profile ?? undefined
  const detail = entry.detail?.trim()
  const message = detail || `${label} sign-in expired. Sign in again, then click Refresh.`

  notify({
    action: {
      label: 'Sign in',
      onClick: () => {
        void startManualProviderOAuth(entry.provider, profile)
      }
    },
    id: toastId(entry.provider),
    kind: 'warning',
    message,
    onDismiss: () => {
      $providerAuthHealth.set(dismissProviderAuthBanner($providerAuthHealth.get(), entry))
    },
    persistent: true,
    placement: 'default',
    secondaryAction: {
      label: refreshing ? 'Refreshing…' : 'Refresh',
      onClick: () => {
        void refreshProviderAuth(entry.provider, profile)
      }
    },
    title: `${label} sign-in expired`
  })
}

/** Apply one `provider.auth.changed` gateway event payload. */
export function handleProviderAuthChanged(payload: unknown): void {
  const prev = $providerAuthHealth.get()
  const { changed, restored, state } = applyProviderAuthEvent(prev, payload)

  if (!changed) {
    return
  }

  $providerAuthHealth.set(state)

  if (restored) {
    dismissNotification(toastId(restored.provider))
    notify({
      id: `${toastId(restored.provider)}:restored`,
      kind: 'success',
      message: `${restored.provider_label || restored.provider} reconnected.`,
      placement: 'bottom-right'
    })

    return
  }

  const record = payload as ProviderAuthHealthEntry
  const key = providerAuthBannerKey(record)

  if (key && !state.dismissedKeys.has(key)) {
    const wasAlreadyStale = prev.entries[record.provider]?.status === 'stale'

    showStaleNotification(record, refreshingProviders.has(record.provider))

    if (!wasAlreadyStale) {
      dispatchNativeNotification({
        body: record.detail?.trim() || `${record.provider_label || record.provider} OAuth expired. Click to sign in.`,
        kind: 'credits',
        title: `${record.provider_label || record.provider} sign-in expired`
      })
    }
  } else if (record.status === 'healthy' || record.status === 'absent') {
    dismissNotification(toastId(record.provider))
  }
}

/** Ask the gateway to re-read, verify, and hot-swap credentials for *provider*. */
export async function refreshProviderAuth(provider: string, profile?: string): Promise<void> {
  if (refreshingProviders.has(provider)) {
    return
  }

  const gw = activeGateway()

  if (!gw) {
    return
  }

  refreshingProviders.add(provider)

  const current = $providerAuthHealth.get().entries[provider]

  if (current?.status === 'stale') {
    showStaleNotification(current, true)
  }

  try {
    const result = (await gw.request('provider.auth.refresh', {
      ...(profile ? { profile } : {}),
      provider
    })) as { health?: unknown } | undefined

    if (result?.health) {
      handleProviderAuthChanged(result.health)
    }
  } finally {
    refreshingProviders.delete(provider)

    const after = $providerAuthHealth.get().entries[provider]

    if (after?.status === 'stale') {
      const key = providerAuthBannerKey(after)

      if (key && !$providerAuthHealth.get().dismissedKeys.has(key)) {
        showStaleNotification(after, false)
      }
    }
  }
}

/** Hydrate stale provider health on gateway connect / reconnect. */
export async function hydrateProviderAuthHealth(profile?: string): Promise<void> {
  const gw = activeGateway()

  if (!gw) {
    return
  }

  try {
    const result = (await gw.request('provider.auth.status', profile ? { profile } : {})) as
      | { providers?: unknown[] }
      | undefined

    if (!Array.isArray(result?.providers)) {
      return
    }

    const next = hydrateProviderAuthState($providerAuthHealth.get(), result.providers)

    $providerAuthHealth.set(next)

    for (const entry of Object.values(next.entries)) {
      const key = providerAuthBannerKey(entry)

      if (key && !next.dismissedKeys.has(key)) {
        showStaleNotification(entry, refreshingProviders.has(entry.provider))
      }
    }
  } catch {
    // Older gateways without provider.auth.status stay silent.
  }
}

export function resetProviderAuthHealthForTests(): void {
  refreshingProviders.clear()
  $providerAuthHealth.set(EMPTY_PROVIDER_AUTH_HEALTH_STATE)
}
