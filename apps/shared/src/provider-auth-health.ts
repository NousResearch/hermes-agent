/**
 * Shared client reducer for `provider.auth.changed` gateway events.
 *
 * Keeps Desktop, Ink TUI, and any future JS surface in lock-step on:
 * - connection- and profile-scoped entry & dismissal keys,
 * - per-entry `checked_at` freshness guards (including `absent` tombstones),
 * - stale -> healthy restoration detection.
 */

import type { ProviderAuthChangedPayload } from './gateway-contract.generated.js'

export type ProviderAuthStatus = ProviderAuthChangedPayload['status']

export interface ProviderAuthHealthEntry extends ProviderAuthChangedPayload {
  /** Local transport-derived connection identifier (never read from the wire). */
  connectionId?: null | string
  /** Profiles whose status snapshots reported this shared login. Empty string is the owner. */
  snapshotProfiles?: readonly string[]
}

export interface ProviderAuthHealthState {
  readonly dismissedKeys: ReadonlySet<string>
  readonly entries: Readonly<Record<string, ProviderAuthHealthEntry>>
  readonly lastCheckedAt: Readonly<Record<string, number>>
}

export const EMPTY_PROVIDER_AUTH_HEALTH_STATE: ProviderAuthHealthState = {
  dismissedKeys: new Set<string>(),
  entries: {},
  lastCheckedAt: {}
}

/** Composite map key for `(connectionId, profile, provider)`. */
export function providerAuthEntryKey(provider: string, profile?: null | string, connectionId?: null | string): string {
  return `${connectionId?.trim() ?? ''}\u0000${profile?.trim() ?? ''}\u0000${provider}`
}

/** Stable session-scoped dismissal key for a stale warning banner. */
export function providerAuthBannerKey(entry: null | ProviderAuthHealthEntry | undefined): null | string {
  if (!entry || entry.status !== 'stale') {
    return null
  }

  return [
    entry.connectionId?.trim() ?? '',
    entry.profile?.trim() ?? '',
    entry.provider,
    entry.status,
    entry.reason ?? '',
    entry.detail ?? ''
  ].join('\u0000')
}

function isOptionalNullableString(value: unknown): boolean {
  return value === undefined || value === null || typeof value === 'string'
}

export function isProviderAuthPayload(value: unknown): value is ProviderAuthChangedPayload {
  if (!value || typeof value !== 'object') {
    return false
  }

  const record = value as Record<string, unknown>

  return (
    typeof record.provider === 'string' &&
    record.provider.length > 0 &&
    typeof record.provider_label === 'string' &&
    (record.status === 'healthy' || record.status === 'stale' || record.status === 'absent') &&
    typeof record.cli_command === 'string' &&
    typeof record.checked_at === 'number' &&
    isOptionalNullableString(record.detail) &&
    isOptionalNullableString(record.reason) &&
    isOptionalNullableString(record.profile)
  )
}

function filterDismissals(dismissedKeys: ReadonlySet<string>, excludePrefix: string): Set<string> {
  const next = new Set<string>()

  for (const key of dismissedKeys) {
    if (!key.startsWith(excludePrefix)) {
      next.add(key)
    }
  }

  return next
}

/** Apply one `provider.auth.changed` event payload into the state. */
export function applyProviderAuthEvent(
  state: ProviderAuthHealthState,
  payload: unknown,
  connectionId?: null | string
): {
  changed: boolean
  entry: null | ProviderAuthHealthEntry
  restored: null | ProviderAuthHealthEntry
  state: ProviderAuthHealthState
} {
  if (!isProviderAuthPayload(payload)) {
    return { changed: false, entry: null, restored: null, state }
  }

  const resolvedConn = connectionId?.trim() || null
  const entry: ProviderAuthHealthEntry = {
    checked_at: payload.checked_at,
    cli_command: payload.cli_command,
    connectionId: resolvedConn,
    detail: payload.detail ?? null,
    profile: payload.profile ?? null,
    provider: payload.provider,
    provider_label: payload.provider_label,
    reason: payload.reason ?? null,
    status: payload.status
  }

  const entryKey = providerAuthEntryKey(entry.provider, entry.profile, resolvedConn)
  const prev = state.entries[entryKey]
  const prevCheckedAt = state.lastCheckedAt[entryKey] ?? prev?.checked_at ?? 0

  if (entry.checked_at < prevCheckedAt) {
    return { changed: false, entry: null, restored: null, state }
  }

  const lastCheckedAt = { ...state.lastCheckedAt, [entryKey]: entry.checked_at }
  const entryPrefix = `${resolvedConn ?? ''}\u0000${entry.profile?.trim() ?? ''}\u0000${entry.provider}\u0000`

  if (entry.status === 'absent') {
    if (!prev) {
      return { changed: false, entry, restored: null, state: { ...state, lastCheckedAt } }
    }

    const entries = { ...state.entries }
    delete entries[entryKey]

    return {
      changed: true,
      entry,
      restored: null,
      state: { dismissedKeys: filterDismissals(state.dismissedKeys, entryPrefix), entries, lastCheckedAt }
    }
  }

  const restored = prev?.status === 'stale' && entry.status === 'healthy' ? entry : null
  // A live status change updates the login, not which profiles use it.
  if (prev?.snapshotProfiles) {
    entry.snapshotProfiles = prev.snapshotProfiles
  }
  const dismissedKeys =
    entry.status === 'healthy' ? filterDismissals(state.dismissedKeys, entryPrefix) : state.dismissedKeys

  return {
    changed: true,
    entry,
    restored,
    state: {
      dismissedKeys,
      entries: { ...state.entries, [entryKey]: entry },
      lastCheckedAt
    }
  }
}

/** A named snapshot can report the default login. Track who saw it without
 * duplicating the owner's entry, notification or dismissal key. */
function reconcileSnapshotProfile(
  entry: ProviderAuthHealthEntry,
  scope: string,
  seen: boolean,
  previouslyKnown: boolean
): null | ProviderAuthHealthEntry {
  if (seen) {
    if (entry.profile || (!scope && !entry.snapshotProfiles)) {
      return entry
    }
    // An existing entry without borrower metadata was reported directly.
    const profiles = entry.snapshotProfiles ?? (previouslyKnown ? [''] : [])

    return profiles.includes(scope) ? entry : { ...entry, snapshotProfiles: [...profiles, scope] }
  }
  if ((entry.profile?.trim() ?? '') === scope) {
    return null
  }
  if (!entry.snapshotProfiles?.includes(scope)) {
    return entry
  }
  // An empty borrower snapshot cannot withdraw another profile's observation.
  const remaining = entry.snapshotProfiles.filter(name => name !== scope)

  return remaining.length ? { ...entry, snapshotProfiles: remaining } : null
}

/**
 * Merge a full `provider.auth.status` snapshot for *(connectionId, profile)*, removing omitted entries
 * that have NOT received a newer live event since *baselineCheckedAt* (captured when the RPC began).
 */
export function hydrateProviderAuthState(
  state: ProviderAuthHealthState,
  providers: readonly unknown[],
  profile?: null | string,
  connectionId?: null | string,
  baselineCheckedAt?: Readonly<Record<string, number>>
): ProviderAuthHealthState {
  const scope = profile?.trim() ?? ''
  const conn = connectionId?.trim() ?? ''
  const seenKeys = new Set<string>()
  let next = state

  for (const item of providers) {
    if (isProviderAuthPayload(item)) {
      seenKeys.add(providerAuthEntryKey(item.provider, item.profile, conn || null))
      next = applyProviderAuthEvent(next, item, conn || null).state
    }
  }

  const entries = { ...next.entries }
  let dismissedKeys = next.dismissedKeys

  for (const [key, entry] of Object.entries(entries)) {
    if ((entry.connectionId ?? '') !== conn) {
      continue
    }
    const advancedSinceRequest =
      baselineCheckedAt !== undefined && (next.lastCheckedAt[key] ?? 0) > (baselineCheckedAt[key] ?? 0)
    if (!seenKeys.has(key) && advancedSinceRequest) {
      continue
    }
    const retained = reconcileSnapshotProfile(entry, scope, seenKeys.has(key), !!state.entries[key])
    if (retained) {
      entries[key] = retained
    } else {
      delete entries[key]
      dismissedKeys = filterDismissals(dismissedKeys, `${key}\u0000`)
    }
  }

  return { dismissedKeys, entries, lastCheckedAt: next.lastCheckedAt }
}

/** Remove all entries, timestamps, and dismissal keys belonging to *connectionId* (empty/null = primary). */
export function clearProviderAuthConnection(
  state: ProviderAuthHealthState,
  connectionId?: null | string
): ProviderAuthHealthState {
  const targetConn = connectionId?.trim() ?? ''
  const connPrefix = `${targetConn}\u0000`
  const entries = Object.fromEntries(
    Object.entries(state.entries).filter(([, entry]) => (entry.connectionId?.trim() ?? '') !== targetConn)
  )
  const lastCheckedAt = Object.fromEntries(
    Object.entries(state.lastCheckedAt).filter(([key]) => !key.startsWith(connPrefix))
  )

  return { dismissedKeys: filterDismissals(state.dismissedKeys, connPrefix), entries, lastCheckedAt }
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

  const dismissedKeys = new Set(state.dismissedKeys)
  dismissedKeys.add(key)

  return { ...state, dismissedKeys }
}

/** Visible (non-dismissed) stale providers sorted deterministically by `(connectionId, profile, provider)`. */
export function visibleStaleProviders(state: ProviderAuthHealthState): ProviderAuthHealthEntry[] {
  return Object.values(state.entries)
    .filter(entry => {
      const key = providerAuthBannerKey(entry)

      return key !== null && !state.dismissedKeys.has(key)
    })
    .toSorted((a, b) =>
      `${a.connectionId ?? ''}\u0000${a.profile ?? ''}\u0000${a.provider}`.localeCompare(
        `${b.connectionId ?? ''}\u0000${b.profile ?? ''}\u0000${b.provider}`
      )
    )
}
