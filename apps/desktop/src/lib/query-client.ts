import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared'
import { focusManager, type Query, QueryClient, type QueryKey, replaceEqualDeep } from '@tanstack/react-query'

// Shared React Query client. Lives in its own module (not main.tsx) so non-React
// code — e.g. the profile store on a gateway swap — can invalidate cached,
// profile-scoped settings without importing the app entry point.
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      staleTime: 60_000
    }
  }
})

// Pause timed polling while this window isn't the one the user is using.
// React Query skips a `refetchInterval` tick only when focusManager reports the
// app unfocused, and its default listener watches `visibilitychange` alone. On
// macOS a window that is merely behind another app (or another Hermes window)
// stays `visible`, so every poll (Kanban, plugins, contrib panes) kept hitting
// the backend from background windows. A window now counts as focused only
// while it is visible and has not been blurred. Focus is tracked from
// blur/focus events and starts true, so a window that never reports focus
// (tests, an odd launch path) fails open and keeps polling as before. Queries
// that opt into `refetchIntervalInBackground` (local-runtime jobs) keep
// polling by design.
export function isWindowActive(visibility: DocumentVisibilityState, windowFocused: boolean): boolean {
  return visibility === 'visible' && windowFocused
}

function hasPolling(query: Query): boolean {
  return query.observers.some(observer => {
    const interval = observer.options.refetchInterval

    return typeof interval === 'function' || (typeof interval === 'number' && interval > 0)
  })
}

// Polled data was frozen while the window was in the background; refresh it
// as soon as the user comes back instead of waiting up to a full interval
// (Kanban polls every 60 s). Non-polling queries keep refetchOnWindowFocus=false.
export function refreshPolledQueries(client: QueryClient = queryClient): Promise<void> {
  return client.refetchQueries({ type: 'active', predicate: query => hasPolling(query) && query.isStale() })
}

export function installWindowFocusPolling(client: QueryClient = queryClient): void {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return
  }

  let windowFocused = true
  let active = isWindowActive(document.visibilityState, windowFocused)

  focusManager.setEventListener(handleFocus => {
    const update = (event: Event) => {
      if (event.type === 'blur') {
        // Moving focus into an embedded iframe (e.g. a plugin's embedded page)
        // blurs the top window too, but the user is still in this window.
        windowFocused = document.activeElement?.tagName === 'IFRAME' && document.hasFocus()
      } else if (event.type === 'focus') {
        windowFocused = true
      }

      const next = isWindowActive(document.visibilityState, windowFocused)
      const regained = next && !active

      active = next
      handleFocus(next)

      if (regained) {
        void refreshPolledQueries(client)
      }
    }

    window.addEventListener('focus', update)
    window.addEventListener('blur', update)
    document.addEventListener('visibilitychange', update)
    handleFocus(active)

    return () => {
      window.removeEventListener('focus', update)
      window.removeEventListener('blur', update)
      document.removeEventListener('visibilitychange', update)
    }
  })
}

installWindowFocusPolling()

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

// Invalidate profile-scoped query caches on a profile / gateway switch, leaving
// account/global caches intact. Replaces a keyless invalidateQueries() that
// refetched everything (billing, marketplace, onboarding) on every switch.
export function invalidateProfileScopedQueries(): void {
  void queryClient.invalidateQueries({
    predicate: query => {
      const root = query.queryKey[0]

      return typeof root !== 'string' || !PROFILE_INDEPENDENT_QUERY_ROOTS.has(root)
    }
  })
}
