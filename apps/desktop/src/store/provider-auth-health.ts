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

import { dismissNotification, notify } from '@/store/notifications'

export const $providerAuthHealth = atom<ProviderAuthHealthState>(EMPTY_PROVIDER_AUTH_HEALTH_STATE)

const refreshingKeys = new Set<string>()
const programmaticWithdrawals = new Set<string>()
const hydrationSeqByScope = new Map<string, number>()
const liveEventSeqByScope = new Map<string, number>()
const generationByConn = new Map<string, number>()

function connKeyFor(connectionId?: null | string): string {
  return connectionId?.trim() ?? ''
}

function generationFor(connectionId?: null | string): number {
  return generationByConn.get(connKeyFor(connectionId)) ?? 0
}

function scopeKeyFor(connectionId?: null | string, profile?: null | string): string {
  return `${connectionId?.trim() ?? ''}\u0000${profile?.trim() ?? ''}`
}

function toastId(provider: string, profile?: null | string, connectionId?: null | string): string {
  const conn = connectionId?.trim()
  const scope = profile?.trim()

  if (conn) {
    return scope ? `provider-auth:${conn}:${scope}:${provider}` : `provider-auth:${conn}:${provider}`
  }

  return scope ? `provider-auth:${scope}:${provider}` : `provider-auth:${provider}`
}

async function resolveGatewayFor(connectionId?: null | string, profile?: null | string) {
  const { activeGateway, gatewayRouteState } = await import('@/store/gateway')

  if (connectionId?.trim()) {
    return gatewayRouteState(connectionId, profile?.trim() || 'default').gateway
  }

  return activeGateway()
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
  const connectionId = entry.connectionId ?? null
  const detail = entry.detail?.trim()
  const unreachable = entry.reason === 'probe_unreachable'
  const message =
    detail ||
    (unreachable
      ? `Could not reach ${label} to verify sign-in. Click Refresh to retry.`
      : `${label} sign-in expired. Sign in again, then click Refresh.`)
  const id = toastId(entry.provider, profile, connectionId)

  notify({
    action: {
      label: 'Sign in',
      onClick: () => {
        programmaticWithdrawals.add(id)
        queueMicrotask(() => programmaticWithdrawals.delete(id))
        const targetScope = connectionId ? { connectionId, profile: profile ?? 'default' } : profile
        void import('@/store/onboarding').then(({ startManualProviderOAuth }) =>
          startManualProviderOAuth(entry.provider, targetScope)
        )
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
        void refreshProviderAuth(entry.provider, profile, connectionId)
      }
    },
    title: unreachable ? `${label} verification unavailable` : `${label} sign-in expired`
  })
}

/** Apply one `provider.auth.changed` gateway event payload. */
export function handleProviderAuthChanged(payload: unknown, connectionId?: null | string): void {
  const prev = $providerAuthHealth.get()
  const { changed, restored, state } = applyProviderAuthEvent(prev, payload, connectionId)

  if (!changed) {
    return
  }

  $providerAuthHealth.set(state)

  if (restored) {
    const id = toastId(restored.provider, restored.profile, restored.connectionId)

    withdrawToast(id)
    notify({
      id: `${id}:restored`,
      kind: 'success',
      message: `${restored.provider_label || restored.provider} reconnected.`,
      placement: 'bottom-right'
    })

    return
  }

  const raw = payload as ProviderAuthHealthEntry
  const resolvedConn = connectionId?.trim() || raw.connectionId?.trim() || null
  const sKey = scopeKeyFor(resolvedConn, raw.profile)
  liveEventSeqByScope.set(sKey, (liveEventSeqByScope.get(sKey) ?? 0) + 1)
  const entryKey = providerAuthEntryKey(raw.provider, raw.profile, resolvedConn)
  const record = state.entries[entryKey] ?? (resolvedConn ? { ...raw, connectionId: resolvedConn } : raw)
  const key = providerAuthBannerKey(record)
  const id = toastId(record.provider, record.profile, resolvedConn)

  if (key && !state.dismissedKeys.has(key)) {
    const wasAlreadyStale = prev.entries[entryKey]?.status === 'stale'

    showStaleNotification(record, refreshingKeys.has(entryKey))

    if (!wasAlreadyStale && record.reason !== 'probe_unreachable') {
      void import('@/store/native-notifications').then(({ dispatchNativeNotification }) => {
        dispatchNativeNotification({
          body: record.detail?.trim() || `${record.provider_label || record.provider} OAuth expired. Click to sign in.`,
          kind: 'credits',
          title: `${record.provider_label || record.provider} sign-in expired`
        })
      })
    }
  } else if (record.status === 'healthy' || record.status === 'absent') {
    withdrawToast(id)
  }
}

/** Ask the owning gateway to re-read, verify, and hot-swap credentials for *provider*. */
export async function refreshProviderAuth(
  provider: string,
  profile?: string,
  connectionId?: null | string
): Promise<void> {
  const entryKey = providerAuthEntryKey(provider, profile, connectionId)

  if (refreshingKeys.has(entryKey)) {
    return
  }

  const hasConnection = Boolean(connectionId?.trim())
  const { activeGateway, requestGatewayForAgent } = await import('@/store/gateway')
  const gw = hasConnection ? null : activeGateway()

  if (!hasConnection && !gw) {
    return
  }

  const startGeneration = generationFor(connectionId)
  refreshingKeys.add(entryKey)

  const current = $providerAuthHealth.get().entries[entryKey]

  if (current?.status === 'stale') {
    queueMicrotask(() => {
      if (generationFor(connectionId) === startGeneration && refreshingKeys.has(entryKey)) {
        showStaleNotification(current, true)
      }
    })
  }

  let errorDetail: null | string = null

  try {
    const params = {
      ...(profile ? { profile } : {}),
      provider
    }
    const result = (
      hasConnection
        ? await requestGatewayForAgent<{ health?: unknown }>(
            connectionId ?? null,
            profile?.trim() || 'default',
            'provider.auth.refresh',
            params
          )
        : await gw!.request('provider.auth.refresh', params)
    ) as { health?: unknown } | undefined

    if (generationFor(connectionId) !== startGeneration) {
      return
    }

    if (result?.health) {
      handleProviderAuthChanged(result.health, connectionId)
    }
  } catch (err) {
    errorDetail = err instanceof Error ? err.message : 'Refresh failed. Try again.'
  } finally {
    refreshingKeys.delete(entryKey)

    if (generationFor(connectionId) === startGeneration) {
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
}

/** Hydrate stale provider health on gateway connect / reconnect. */
export async function hydrateProviderAuthHealth(profile?: string, connectionId?: null | string): Promise<void> {
  const gw = await resolveGatewayFor(connectionId, profile)

  if (!gw) {
    return
  }

  const startGeneration = generationFor(connectionId)
  const scopeKey = scopeKeyFor(connectionId, profile)
  const seq = (hydrationSeqByScope.get(scopeKey) ?? 0) + 1
  const liveSeqAtStart = liveEventSeqByScope.get(scopeKey) ?? 0
  hydrationSeqByScope.set(scopeKey, seq)

  try {
    const result = (await gw.request('provider.auth.status', profile ? { profile } : {})) as
      | { providers?: unknown[] }
      | undefined

    if (
      generationFor(connectionId) !== startGeneration ||
      !Array.isArray(result?.providers) ||
      hydrationSeqByScope.get(scopeKey) !== seq ||
      (liveEventSeqByScope.get(scopeKey) ?? 0) !== liveSeqAtStart
    ) {
      return
    }

    const prev = $providerAuthHealth.get()
    const next = hydrateProviderAuthState(prev, result.providers, profile, connectionId)

    $providerAuthHealth.set(next)

    for (const [key, oldEntry] of Object.entries(prev.entries)) {
      if (!next.entries[key] || next.entries[key].status === 'healthy') {
        withdrawToast(toastId(oldEntry.provider, oldEntry.profile, oldEntry.connectionId))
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

/**
 * Wipe OAuth auth-health state, withdraw persistent toasts, and invalidate
 * in-flight requests for the outgoing backend on gateway switch while leaving
 * surviving registered secondary gateways intact.
 */
export function resetProviderAuthHealthForGatewaySwitch(outgoingConnectionId?: null | string): void {
  const targetConn = connKeyFor(outgoingConnectionId)
  generationByConn.set(targetConn, generationFor(targetConn) + 1)

  const current = $providerAuthHealth.get()
  const remainingEntries: Record<string, ProviderAuthHealthEntry> = {}

  for (const [key, entry] of Object.entries(current.entries)) {
    if (connKeyFor(entry.connectionId) === targetConn) {
      withdrawToast(toastId(entry.provider, entry.profile, entry.connectionId))
      refreshingKeys.delete(key)
    } else {
      remainingEntries[key] = entry
    }
  }

  const scopePrefix = `${targetConn}\u0000`
  for (const key of Array.from(hydrationSeqByScope.keys())) {
    if (key.startsWith(scopePrefix)) {
      hydrationSeqByScope.delete(key)
    }
  }
  for (const key of Array.from(liveEventSeqByScope.keys())) {
    if (key.startsWith(scopePrefix)) {
      liveEventSeqByScope.delete(key)
    }
  }

  const dismissedKeys = new Set<string>()
  for (const dk of current.dismissedKeys) {
    if (targetConn ? !dk.startsWith(`conn:${targetConn}:`) : dk.startsWith('conn:')) {
      dismissedKeys.add(dk)
    }
  }

  $providerAuthHealth.set({ dismissedKeys, entries: remainingEntries })
}

export function resetProviderAuthHealthForTests(): void {
  const current = $providerAuthHealth.get()

  for (const entry of Object.values(current.entries)) {
    withdrawToast(toastId(entry.provider, entry.profile, entry.connectionId))
  }

  refreshingKeys.clear()
  programmaticWithdrawals.clear()
  hydrationSeqByScope.clear()
  liveEventSeqByScope.clear()
  generationByConn.clear()
  $providerAuthHealth.set(EMPTY_PROVIDER_AUTH_HEALTH_STATE)
}
