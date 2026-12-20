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
  providerAuthEntryKey,
  type ProviderAuthHealthEntry,
  type ProviderAuthHealthState
} from '@hermes/shared'
import { atom } from 'nanostores'

import { activeGateway } from '@/store/gateway'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { dismissNotification, notify } from '@/store/notifications'
import { startManualProviderOAuth } from '@/store/onboarding'

export const $providerAuthHealth = atom<ProviderAuthHealthState>(EMPTY_PROVIDER_AUTH_HEALTH_STATE)

const refreshingKeys = new Set<string>()
const programmaticWithdrawals = new Set<string>()

function toastId(provider: string, profile?: null | string): string {
  const scope = profile?.trim()

  return scope ? `provider-auth:${scope}:${provider}` : `provider-auth:${provider}`
}

function withdrawToast(id: string): void {
  programmaticWithdrawals.add(id)

  try {
    dismissNotification(id)
  } finally {
    programmaticWithdrawals.delete(id)
  }
}

function showStaleNotification(entry: ProviderAuthHealthEntry, refreshing = false): void {
  const label = entry.provider_label || entry.provider
  const profile = entry.profile ?? undefined
  const detail = entry.detail?.trim()
  const unreachable = entry.reason === 'probe_unreachable'
  const message =
    detail ||
    (unreachable
      ? `Could not reach ${label} to verify sign-in. Click Refresh to retry.`
      : `${label} sign-in expired. Sign in again, then click Refresh.`)
  const id = toastId(entry.provider, profile)

  notify({
    action: {
      label: 'Sign in',
      onClick: () => {
        programmaticWithdrawals.add(id)
        queueMicrotask(() => programmaticWithdrawals.delete(id))
        void startManualProviderOAuth(entry.provider, profile)
      }
    },
    id,
    kind: unreachable ? 'info' : 'warning',
    message,
    onDismiss: () => {
      if (programmaticWithdrawals.has(id)) {
        return
      }

      $providerAuthHealth.set(dismissProviderAuthBanner($providerAuthHealth.get(), entry))
    },
    persistent: !unreachable,
    placement: 'default',
    secondaryAction: {
      label: refreshing ? 'Refreshing…' : 'Refresh',
      onClick: () => {
        programmaticWithdrawals.add(id)
        queueMicrotask(() => programmaticWithdrawals.delete(id))
        void refreshProviderAuth(entry.provider, profile)
      }
    },
    title: unreachable ? `${label} verification unavailable` : `${label} sign-in expired`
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
    const id = toastId(restored.provider, restored.profile)

    withdrawToast(id)
    notify({
      id: `${id}:restored`,
      kind: 'success',
      message: `${restored.provider_label || restored.provider} reconnected.`,
      placement: 'bottom-right'
    })

    return
  }

  const record = payload as ProviderAuthHealthEntry
  const entryKey = providerAuthEntryKey(record.provider, record.profile)
  const key = providerAuthBannerKey(record)
  const id = toastId(record.provider, record.profile)

  if (key && !state.dismissedKeys.has(key)) {
    const wasAlreadyStale = prev.entries[entryKey]?.status === 'stale'

    showStaleNotification(record, refreshingKeys.has(entryKey))

    if (!wasAlreadyStale) {
      dispatchNativeNotification({
        body: record.detail?.trim() || `${record.provider_label || record.provider} OAuth expired. Click to sign in.`,
        kind: 'credits',
        title: `${record.provider_label || record.provider} sign-in expired`
      })
    }
  } else if (record.status === 'healthy' || record.status === 'absent') {
    withdrawToast(id)
  }
}

/** Ask the gateway to re-read, verify, and hot-swap credentials for *provider*. */
export async function refreshProviderAuth(provider: string, profile?: string): Promise<void> {
  const entryKey = providerAuthEntryKey(provider, profile)

  if (refreshingKeys.has(entryKey)) {
    return
  }

  const gw = activeGateway()

  if (!gw) {
    return
  }

  refreshingKeys.add(entryKey)

  const current = $providerAuthHealth.get().entries[entryKey]

  if (current?.status === 'stale') {
    queueMicrotask(() => {
      if (refreshingKeys.has(entryKey)) {
        showStaleNotification(current, true)
      }
    })
  }

  let errorDetail: null | string = null

  try {
    const result = (await gw.request('provider.auth.refresh', {
      ...(profile ? { profile } : {}),
      provider
    })) as { health?: unknown } | undefined

    if (result?.health) {
      handleProviderAuthChanged(result.health)
    }
  } catch (err) {
    errorDetail = err instanceof Error ? err.message : 'Refresh failed. Try again.'
  } finally {
    refreshingKeys.delete(entryKey)

    const after = $providerAuthHealth.get().entries[entryKey]

    if (after?.status === 'stale') {
      const key = providerAuthBannerKey(after)

      if (errorDetail) {
        showStaleNotification({ ...after, detail: errorDetail }, false)
      } else if (key && !$providerAuthHealth.get().dismissedKeys.has(key)) {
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

    const prev = $providerAuthHealth.get()
    const next = hydrateProviderAuthState(prev, result.providers, profile)

    $providerAuthHealth.set(next)

    for (const [key, oldEntry] of Object.entries(prev.entries)) {
      if (!next.entries[key] || next.entries[key].status === 'healthy') {
        withdrawToast(toastId(oldEntry.provider, oldEntry.profile))
      }
    }

    for (const [entryKey, entry] of Object.entries(next.entries)) {
      const key = providerAuthBannerKey(entry)

      if (key && !next.dismissedKeys.has(key)) {
        showStaleNotification(entry, refreshingKeys.has(entryKey))
      }
    }
  } catch {
    // Older gateways without provider.auth.status stay silent.
  }
}

export function resetProviderAuthHealthForTests(): void {
  refreshingKeys.clear()
  programmaticWithdrawals.clear()
  $providerAuthHealth.set(EMPTY_PROVIDER_AUTH_HEALTH_STATE)
}
