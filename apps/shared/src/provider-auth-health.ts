/**
 * Shared client rule for live OAuth provider auth-health notifications across
 * Desktop, Ink TUI, and the classic CLI Python twin (`hermes_cli/provider_auth_notice.py`).
 * Keep the two in step.
 */

export type ProviderAuthStatus = 'absent' | 'healthy' | 'refreshing' | 'stale'

export interface ProviderAuthHealthEntry {
  checked_at: number
  cli_command: string
  detail?: null | string
  flow: string
  profile?: null | string
  provider: string
  provider_label: string
  reason?: null | string
  status: ProviderAuthStatus
}

export interface ProviderAuthHealthState {
  readonly dismissedKeys: ReadonlySet<string>
  readonly entries: Readonly<Record<string, ProviderAuthHealthEntry>>
}

export const EMPTY_PROVIDER_AUTH_HEALTH_STATE: ProviderAuthHealthState = {
  dismissedKeys: new Set<string>(),
  entries: {}
}

/**
 * Stable dismissal key for a stale provider banner: scoped to
 * `(profile, provider, status, reason, detail)` so dismissing hides this exact
 * failure for the session while a new failure or state change surfaces again.
 */
export function providerAuthBannerKey(entry: null | ProviderAuthHealthEntry | undefined): null | string {
  if (!entry || entry.status !== 'stale') {
    return null
  }

  return [
    entry.profile ?? '',
    entry.provider,
    entry.status,
    entry.reason ?? '',
    entry.detail ?? ''
  ].join('\u0000')
}

export function isProviderAuthPayload(value: unknown): value is ProviderAuthHealthEntry {
  if (!value || typeof value !== 'object') {
    return false
  }

  const record = value as Record<string, unknown>

  return (
    typeof record.provider === 'string' &&
    record.provider.length > 0 &&
    typeof record.provider_label === 'string' &&
    (record.status === 'healthy' ||
      record.status === 'refreshing' ||
      record.status === 'stale' ||
      record.status === 'absent') &&
    typeof record.flow === 'string' &&
    typeof record.cli_command === 'string' &&
    typeof record.checked_at === 'number'
  )
}

function clearDismissalsForProvider(dismissedKeys: ReadonlySet<string>, provider: string): Set<string> {
  const next = new Set<string>()
  const marker = `\u0000${provider}\u0000`

  for (const key of dismissedKeys) {
    if (!key.includes(marker)) {
      next.add(key)
    }
  }

  return next
}

/** Apply one `provider.auth.changed` event payload into the state. */
export function applyProviderAuthEvent(
  state: ProviderAuthHealthState,
  payload: unknown
): {
  changed: boolean
  restored: null | ProviderAuthHealthEntry
  state: ProviderAuthHealthState
} {
  if (!isProviderAuthPayload(payload)) {
    return { changed: false, restored: null, state }
  }

  const prev = state.entries[payload.provider]
  const restored = prev?.status === 'stale' && payload.status === 'healthy' ? payload : null

  if (payload.status === 'absent') {
    if (!prev) {
      return { changed: false, restored: null, state }
    }

    const { [payload.provider]: _removed, ...rest } = state.entries

    return {
      changed: true,
      restored: null,
      state: {
        dismissedKeys: clearDismissalsForProvider(state.dismissedKeys, payload.provider),
        entries: rest
      }
    }
  }

  const nextDismissed =
    payload.status === 'healthy'
      ? clearDismissalsForProvider(state.dismissedKeys, payload.provider)
      : state.dismissedKeys

  return {
    changed: true,
    restored,
    state: {
      dismissedKeys: nextDismissed,
      entries: { ...state.entries, [payload.provider]: payload }
    }
  }
}

/** Hydrate state from a `provider.auth.status` snapshot list. */
export function hydrateProviderAuthState(
  state: ProviderAuthHealthState,
  providers: readonly unknown[]
): ProviderAuthHealthState {
  let next = state

  for (const item of providers) {
    next = applyProviderAuthEvent(next, item).state
  }

  return next
}

/** Dismiss the current stale banner for *entry* until its failure key changes or it recovers. */
export function dismissProviderAuthBanner(
  state: ProviderAuthHealthState,
  entry: null | ProviderAuthHealthEntry | undefined
): ProviderAuthHealthState {
  const key = providerAuthBannerKey(entry)

  if (!key || state.dismissedKeys.has(key)) {
    return state
  }

  const next = new Set(state.dismissedKeys)

  next.add(key)

  return { ...state, dismissedKeys: next }
}

/** Active stale providers whose banner has not been dismissed for the current session. */
export function visibleStaleProviders(state: ProviderAuthHealthState): ProviderAuthHealthEntry[] {
  return Object.values(state.entries)
    .filter(entry => {
      const key = providerAuthBannerKey(entry)

      return key !== null && !state.dismissedKeys.has(key)
    })
    .toSorted((a, b) => a.provider.localeCompare(b.provider))
}
