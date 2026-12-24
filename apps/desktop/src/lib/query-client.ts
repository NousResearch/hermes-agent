import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared'
import { QueryClient, type QueryKey, replaceEqualDeep } from '@tanstack/react-query'

// Shared React Query client. Lives in its own module (not main.tsx) so non-React
// code — e.g. the profile store on a gateway swap — can invalidate cached,
// profile-scoped settings without importing the app entry point.
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: shouldRetryQuery,
      staleTime: 60_000
    }
  }
})

// TanStack's default retries a failing query three times, so one stalled or
// disk-full read became a 3x-amplified 30-60s stall per query (#HADESK-916).
const MAX_QUERY_RETRIES = 1

// Lowercase fragments of failures a retry cannot fix: a timeout burns the same
// wall clock again, and a full local disk (`ENOSPC`, `EDQUOT`, SQLite's
// `SQLITE_FULL`) stays full until the user frees space. Matched against the
// error name, message and `code` so both `httpStatusError`'s "<status>: <body>"
// shape and a raw fs error are recognised.
const NON_RETRYABLE_TEXT = [
  'timed out',
  'etimedout',
  'enospc',
  'edquot',
  'sqlite_full',
  'disk_full',
  'no space left on device',
  'database or disk is full'
]

// A cancellation, not a failure: the caller abandoned the request, so a retry
// runs for nobody. A bare `abort` fragment cannot express that — it also catches
// real transport errors (`ECONNABORTED`, `net::ERR_CONNECTION_ABORTED`, a
// mid-response `Error('aborted')`) that deserve their one retry — so match the
// cancellation shapes explicitly.
const ABORT_CANCELLATIONS = ['aborterror', 'the operation was aborted', 'signal is aborted']

// 4xx answers are the client's fault (bad request, auth, gone): retrying only
// repeats them. 408 (request timeout) and 429 (rate limited) are worth one.
const RETRYABLE_4XX = new Set([408, 429])

/** `value` as a string-keyed record, or null when it is not object-shaped. */
function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' ? (value as Record<string, unknown>) : null
}

/** Numeric field of an unknown error object; NaN when absent or non-numeric. */
function numberField(source: unknown, key: string): number {
  const record = asRecord(source)

  if (!record || !(key in record)) {
    return NaN
  }

  const value = Number(record[key])

  return Number.isFinite(value) ? value : NaN
}

/** String field of an unknown error object; '' when absent or not a string. */
function textField(source: unknown, key: string): string {
  const record = asRecord(source)

  if (!record || !(key in record)) {
    return ''
  }

  const value = record[key]

  return typeof value === 'string' ? value : ''
}

/** `status` of an axios-shaped `error.response`, NaN when there is none. */
function responseStatus(error: unknown): number {
  const record = asRecord(error)

  return record && 'response' in record ? numberField(record.response, 'status') : NaN
}

function queryErrorStatus(error: unknown): number {
  const carried = [numberField(error, 'statusCode'), numberField(error, 'status'), responseStatus(error)].find(
    value => !Number.isNaN(value)
  )

  if (carried !== undefined) {
    return carried
  }

  // The renderer's invoke wrapper strips errors to "<status>: <body>" without
  // carrying a statusCode, so read the status off the message prefix.
  const prefixed = /(?:^|\s)(\d{3}):/.exec(queryErrorText(error))

  return prefixed ? Number(prefixed[1]) : NaN
}

function queryErrorText(error: unknown): string {
  if (error instanceof Error) {
    return `${error.name} ${error.message} ${textField(error, 'code')}`.toLowerCase()
  }

  return String(error ?? '').toLowerCase()
}

/**
 * Whether a failed query gets another automatic attempt.
 *
 * `failureCount` is TanStack's count of failures so far (0 on the first), so
 * `failureCount < MAX_QUERY_RETRIES` allows exactly one retry. Non-retryable
 * failures — 4xx, timeouts, cancellations, disk-full — return false immediately
 * instead of paying the retry delay for a guaranteed failure.
 */
export function shouldRetryQuery(failureCount: number, error: unknown): boolean {
  if (failureCount >= MAX_QUERY_RETRIES) {
    return false
  }

  const status = queryErrorStatus(error)

  if (Number.isInteger(status) && status >= 400 && status < 500) {
    return RETRYABLE_4XX.has(status)
  }

  const text = queryErrorText(error)

  if (ABORT_CANCELLATIONS.some(fragment => text.includes(fragment))) {
    return false
  }

  return !NON_RETRYABLE_TEXT.some(fragment => text.includes(fragment))
}

// A cache-only `model.options` read can answer for Nous before the backend has re-warmed its catalog /
// entitlement caches (`pricing_pending` / `free_tier_pending`): no multiplier / Free chips and, while the
// entitlement is unknown, every model locked. The model menu re-reads every 2s until a warm row lands,
// so a warm reply followed by a pending one made the chips blink off and on. Keep what the last warm row
// said until a warm one replaces it. Window plans only: only their rows carry `usage_multipliers`.
const WARM_NOUS_FIELDS = [
  'usage_multipliers',
  'usage_basis',
  'usage_basis_name',
  'usage_free_models',
  'pricing',
  'unavailable_models',
  'free_tier',
  'warning'
] as const

const isPendingNous = (row: ModelOptionProvider) =>
  row.slug === 'nous' && Boolean(row.pricing_pending || row.free_tier_pending)

// A merged result keeps its pending flags, so its own row no longer reads as warm: remember which warm row
// it was built from, or a second pending reply in a row would drop the chips again.
const warmSource = new WeakMap<object, ModelOptionProvider>()

export function keepWarmNousRow(oldData: unknown, newData: unknown): unknown {
  const prev = oldData as ModelOptionsResult | undefined
  const next = newData as ModelOptionsResult | undefined

  const warm =
    (prev && warmSource.get(prev)) ??
    prev?.providers?.find(row => row.slug === 'nous' && row.usage_multipliers && !isPendingNous(row))

  if (!warm || !next?.providers?.some(isPendingNous)) {
    return replaceEqualDeep(oldData, newData)
  }

  const providers = next.providers.map(row => {
    if (!isPendingNous(row)) {
      return row
    }

    // The pending flags stay, so the menu's bounded re-read still picks up the warm row.
    const kept: Record<string, unknown> = {}

    for (const field of WARM_NOUS_FIELDS) {
      kept[field] = warm[field]
    }

    // The kept `usage_free_models` still list subscription-billed rows; the ids that keep the
    // "Free" chip off them ride on `plan_usage` (whose gauges stay fresh), so carry them too.
    const subscribed = warm.plan_usage?.subscription_model_ids

    if (row.plan_usage && subscribed?.length) {
      kept.plan_usage = { ...row.plan_usage, subscription_model_ids: subscribed }
    }

    return { ...row, ...kept } as ModelOptionProvider
  })

  const merged = replaceEqualDeep(oldData, { ...next, providers })

  warmSource.set(merged, warm)

  return merged
}

queryClient.setQueryDefaults(['model-options'], { structuralSharing: keepWarmNousRow })

// Curried, setState-shaped cache writer for optimistic write-through: keeps
// mutation sites terse (`setX(next)` or `setX(prev => …)`) over one query key.
export const writeCache =
  <T>(key: QueryKey) =>
  (next: T | undefined | ((prev: T | undefined) => T | undefined)): void =>
    void queryClient.setQueryData<T>(key, next)

// Query-key roots that are NOT profile-scoped: account/billing, the theme
// marketplace, onboarding, and contrib log tails all read global or
// account-level state, so a profile/gateway swap must not refetch them. Any
// other key is treated as profile-scoped and invalidated -- a denylist is
// correctness-safe here: a root we forget to list just gets refetched (a small
// cost), whereas an allowlist that misses a profile-scoped key would paint the
// previous profile's data (a bug).
const PROFILE_INDEPENDENT_QUERY_ROOTS = new Set<string>([
  'billing',
  'marketplace-themes',
  'marketplace-themes-settings',
  'onboarding-model-options',
  'contrib-logs-tail'
])

// Query roots whose cache keys already include the exact owning scope
// (connection + profile, or connection for connection-wide rosters). On a
// same-connection profile switch these stay separate per agent instead of
// forcing every visited agent to refetch on return; connection switches and
// reconnects still call invalidateProfileScopedQueries() with no options and
// clear them.
function isScopedForSameConnectionSwitch(key: readonly unknown[]): boolean {
  const root = key[0]

  if (root === 'model-options') {
    // modelOptionsQueryKey is ['model-options', profileKey, sessionId|'global', ...].
    // Keep the legacy 2-element ['model-options', 'global'] key invalidated.
    return key.length >= 3 && typeof key[1] === 'string' && key[1] !== 'global'
  }

  if (root === 'slash-completions') {
    return typeof key[1] === 'string' && key[1].includes('::')
  }

  if (root === 'hermes-bots') {
    return key[1] === 'roster' && key.length >= 3
  }

  return false
}

// Invalidate profile-scoped query caches on a profile / gateway switch, leaving
// account/global caches intact. Replaces a keyless invalidateQueries() that
// refetched everything (billing, marketplace, onboarding) on every switch.
export function invalidateProfileScopedQueries(options?: { profileOnly?: boolean }): void {
  const profileOnly = options?.profileOnly === true

  void queryClient.invalidateQueries({
    predicate: query => {
      const root = query.queryKey[0]

      if (typeof root === 'string' && PROFILE_INDEPENDENT_QUERY_ROOTS.has(root)) {
        return false
      }

      if (profileOnly && isScopedForSameConnectionSwitch(query.queryKey)) {
        return false
      }

      return true
    }
  })
}
