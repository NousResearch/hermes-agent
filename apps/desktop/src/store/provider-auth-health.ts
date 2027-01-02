/**
 * Desktop projection of the gateway's `provider.auth.changed` event stream.
 *
 * Uses `@hermes/shared` for connection/profile-scoped state and dismissal keys and
 * projects active stale OAuth providers onto Desktop's NotificationStack (Sign in + Refresh)
 * and native OS notifications when backgrounded.
 */

import {
  applyProviderAuthEvent,
  clearProviderAuthConnection,
  dismissProviderAuthBanner,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  hydrateProviderAuthState,
  providerAuthBannerKey,
  providerAuthEntryKey,
  type ProviderAuthHealthEntry,
  type ProviderAuthHealthState
} from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { loginOwnerName } from '@/store/connection-names'
import { dismissNotification, notify } from '@/store/notifications'
import { $connection } from '@/store/session'

export const $providerAuthHealth = atom<ProviderAuthHealthState>(EMPTY_PROVIDER_AUTH_HEALTH_STATE)

const refreshingKeys = new Set<string>()
const programmaticWithdrawals = new Set<string>()
const hydrationSeqByScope = new Map<string, number>()
const generationByConn = new Map<string, number>()

function connKeyFor(connectionId?: null | string): string {
  return connectionId?.trim() ?? ''
}

function generationFor(connectionId?: null | string): number {
  return generationByConn.get(connKeyFor(connectionId)) ?? 0
}

function scopeKeyFor(connectionId?: null | string, profile?: null | string): string {
  return `${connKeyFor(connectionId)}\u0000${profile?.trim() ?? ''}`
}

function toastId(provider: string, profile?: null | string, connectionId?: null | string): string {
  const conn = connKeyFor(connectionId)
  const scope = profile?.trim() ?? ''

  return `provider-auth:${conn || 'primary'}:${scope || 'default'}:${provider}`
}

async function resolvePassiveGatewayFor(connectionId?: null | string, profile?: null | string) {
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

/** The alert's heading with whose login it is, so the same provider on two agents or machines reads apart. */
function withOwner(heading: string, entry: Pick<ProviderAuthHealthEntry, 'connectionId' | 'profile'>): string {
  const owner = loginOwnerName(entry.connectionId || ($connection.get()?.connectionId ?? null), entry.profile)

  return owner ? `${heading} · ${owner}` : heading
}

/** Reasons a background Refresh cannot clear: only a fresh sign-in replaces the credential. */
const TERMINAL_STALE_REASONS: Record<string, true> = {
  expired_no_refresh: true,
  missing_tokens: true,
  refresh_rejected: true
}

function showStaleNotification(entry: ProviderAuthHealthEntry, refreshing = false): void {
  const label = entry.provider_label || entry.provider
  const profile = entry.profile ?? undefined
  const connectionId = entry.connectionId ?? null
  // The title names this machine, so its button must not follow the window to another one.
  const machine = connectionId || ($connection.get()?.connectionId ?? null)
  const detail = entry.detail?.trim()
  const unreachable = entry.reason === 'probe_unreachable'
  const terminal = Object.hasOwn(TERMINAL_STALE_REASONS, entry.reason ?? '')
  const message =
    detail ||
    (unreachable
      ? `Could not reach ${label} to verify sign-in. Click Refresh to retry.`
      : terminal
        ? translateNow('notifications.providerAuth.signInExpired', label)
        : `${label} sign-in expired. Sign in again, then click Refresh.`)
  const id = toastId(entry.provider, profile, connectionId)

  notify({
    action: {
      label: 'Sign in',
      onClick: () => {
        programmaticWithdrawals.add(id)
        queueMicrotask(() => programmaticWithdrawals.delete(id))
        const targetScope = machine ? { connectionId: machine, profile: profile ?? 'default' } : profile
        void import('@/store/onboarding').then(({ startManualProviderOAuth }) =>
          startManualProviderOAuth(entry.provider, targetScope)
        )
      }
    },
    id,
    kind: unreachable ? 'info' : 'warning',
    message,
    onDismiss: () => {
      if (!programmaticWithdrawals.has(id)) {
        $providerAuthHealth.set(dismissProviderAuthBanner($providerAuthHealth.get(), entry))
      }
    },
    persistent: !unreachable,
    placement: 'default',
    secondaryAction: terminal
      ? undefined
      : {
          label: refreshing ? 'Refreshing…' : 'Refresh',
          onClick: () => {
            programmaticWithdrawals.add(id)
            queueMicrotask(() => programmaticWithdrawals.delete(id))
            void refreshProviderAuth(entry.provider, profile, connectionId)
          }
        },
    title: withOwner(unreachable ? `${label} verification unavailable` : `${label} sign-in expired`, entry)
  })
}

/** Apply one `provider.auth.changed` gateway event payload. */
export function handleProviderAuthChanged(payload: unknown, connectionId?: null | string): void {
  const prev = $providerAuthHealth.get()
  const { changed, entry, restored, state } = applyProviderAuthEvent(prev, payload, connectionId)

  if (!changed || !entry) {
    if (state !== prev) {
      $providerAuthHealth.set(state)
    }

    return
  }

  $providerAuthHealth.set(state)
  const id = toastId(entry.provider, entry.profile, entry.connectionId)

  if (restored) {
    withdrawToast(id)
    notify({
      id: `${id}:restored`,
      kind: 'success',
      message: withOwner(`${restored.provider_label || restored.provider} reconnected`, entry),
      placement: 'bottom-right'
    })

    return
  }

  const entryKey = providerAuthEntryKey(entry.provider, entry.profile, entry.connectionId)
  const key = providerAuthBannerKey(entry)

  if (key && !state.dismissedKeys.has(key)) {
    const wasAlreadyStale = prev.entries[entryKey]?.status === 'stale'

    showStaleNotification(entry, refreshingKeys.has(entryKey))

    if (!wasAlreadyStale && entry.reason !== 'probe_unreachable') {
      void import('@/store/native-notifications').then(({ dispatchNativeNotification }) => {
        dispatchNativeNotification({
          body: entry.detail?.trim() || `${entry.provider_label || entry.provider} OAuth expired. Click to sign in.`,
          kind: 'credits',
          title: withOwner(`${entry.provider_label || entry.provider} sign-in expired`, entry)
        })
      })
    }
  } else {
    // A dismissed failure can also supersede a different warning on this card.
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

  const startGeneration = generationFor(connectionId)
  refreshingKeys.add(entryKey)

  let errorDetail: null | string = null

  try {
    const { activeGateway, requestGatewayForAgent } = await import('@/store/gateway')
    const hasConnection = Boolean(connectionId?.trim())
    const gw = hasConnection ? null : activeGateway()

    if ((!hasConnection && !gw) || generationFor(connectionId) !== startGeneration) {
      return
    }

    const current = $providerAuthHealth.get().entries[entryKey]

    if (current?.status === 'stale') {
      queueMicrotask(() => {
        if (generationFor(connectionId) === startGeneration && refreshingKeys.has(entryKey)) {
          showStaleNotification(current, true)
        }
      })
    }

    const params = { ...(profile ? { profile } : {}), provider }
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

    if (generationFor(connectionId) === startGeneration && result?.health) {
      handleProviderAuthChanged(result.health, connectionId)
    }
  } catch (err) {
    errorDetail = err instanceof Error ? err.message : 'Refresh failed. Try again.'
  } finally {
    if (generationFor(connectionId) === startGeneration) {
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
}

/** Hydrate stale provider health on gateway connect / reconnect. */
export async function hydrateProviderAuthHealth(profile?: string, connectionId?: null | string): Promise<void> {
  const startGeneration = generationFor(connectionId)
  const scopeKey = scopeKeyFor(connectionId, profile)
  const seq = (hydrationSeqByScope.get(scopeKey) ?? 0) + 1
  hydrationSeqByScope.set(scopeKey, seq)

  const gw = await resolvePassiveGatewayFor(connectionId, profile)

  if (!gw || generationFor(connectionId) !== startGeneration || hydrationSeqByScope.get(scopeKey) !== seq) {
    return
  }

  try {
    const baselineCheckedAt = { ...$providerAuthHealth.get().lastCheckedAt }
    const result = (await gw.request('provider.auth.status', profile ? { profile } : {})) as
      | { providers?: unknown[] }
      | undefined

    if (
      generationFor(connectionId) !== startGeneration ||
      !Array.isArray(result?.providers) ||
      hydrationSeqByScope.get(scopeKey) !== seq
    ) {
      return
    }

    const prev = $providerAuthHealth.get()
    const next = hydrateProviderAuthState(prev, result.providers, profile, connectionId, baselineCheckedAt)

    $providerAuthHealth.set(next)

    for (const [key, oldEntry] of Object.entries(prev.entries)) {
      if (oldEntry.status === 'stale' && next.entries[key]?.status !== 'stale') {
        withdrawToast(toastId(oldEntry.provider, oldEntry.profile, oldEntry.connectionId))
      }
    }

    for (const [entryKey, entry] of Object.entries(next.entries)) {
      // The reducer retains entries outside this snapshot. Replaying one would reopen
      // another profile's warning after Sign in closed it.
      if (entry === prev.entries[entryKey]) {
        continue
      }

      const key = providerAuthBannerKey(entry)

      if (key && !next.dismissedKeys.has(key)) {
        showStaleNotification(entry, refreshingKeys.has(entryKey))
      } else if (key) {
        withdrawToast(toastId(entry.provider, entry.profile, entry.connectionId))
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

  for (const [key, entry] of Object.entries(current.entries)) {
    if (connKeyFor(entry.connectionId) === targetConn) {
      withdrawToast(toastId(entry.provider, entry.profile, entry.connectionId))
      refreshingKeys.delete(key)
    }
  }

  const scopePrefix = `${targetConn}\u0000`
  for (const key of Array.from(hydrationSeqByScope.keys())) {
    if (key.startsWith(scopePrefix)) {
      hydrationSeqByScope.delete(key)
    }
  }

  $providerAuthHealth.set(clearProviderAuthConnection(current, targetConn))
}

export function resetProviderAuthHealthForTests(): void {
  for (const entry of Object.values($providerAuthHealth.get().entries)) {
    withdrawToast(toastId(entry.provider, entry.profile, entry.connectionId))
  }

  refreshingKeys.clear()
  programmaticWithdrawals.clear()
  hydrationSeqByScope.clear()
  generationByConn.clear()
  $providerAuthHealth.set(EMPTY_PROVIDER_AUTH_HEALTH_STATE)
}
