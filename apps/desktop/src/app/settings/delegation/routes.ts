import type { ModelOptionProvider } from '@hermes/shared'

import type { DelegationModelMap, DelegationModelRoute, DelegationProfileRoutes } from '@/hermes'
import { CONTEXT_VARIANT_SUFFIX, contextBudgetLabel } from '@/lib/context-variant'

/** The fields the route dialog edits; every other key of a stored route round-trips untouched. */
export interface ModelRouteDraft {
  name: string
  description: string
  provider: string
  model: string
  reasoning_effort: string
  service_tier: string
  /** OpenAI Daybreak for this route only (advanced-delegation's `daybreak: true`); false is not stored. */
  daybreak: boolean
  /** The route's own `fallback_providers`, set only once the user edits them. */
  fallbacks?: Record<string, unknown>[]
  /** An edited fallback row has only one of provider and model. */
  fallbacksIncomplete?: boolean
}

export type RouteField = Exclude<keyof ModelRouteDraft, 'daybreak' | 'fallbacks' | 'fallbacksIncomplete'>
type TextField = RouteField
export type RouteError = 'duplicate' | 'required' | 'spaces'

/** Saved as written: an explicit `normal` turns a provider's own Fast setting off; no tier leaves it alone. */
export const SERVICE_TIERS = ['normal', 'fast', 'ultrafast'] as const

export const emptyRouteDraft = (): ModelRouteDraft => ({
  name: '',
  description: '',
  provider: '',
  model: '',
  reasoning_effort: '',
  service_tier: '',
  daybreak: false
})

export const draftFromRoute = (route: DelegationModelRoute): ModelRouteDraft => ({
  name: route.name ?? '',
  description: route.description ?? '',
  provider: route.provider ?? '',
  model: route.model ?? '',
  reasoning_effort: route.reasoning_effort ?? '',
  service_tier: route.service_tier ?? '',
  daybreak: route.daybreak === true
})

/** How a route's model shows in the dialog: the provider's models with `…-900k` siblings folded into their base
 *  (the main picker's collapse), the base row for `model`, and its large-context sibling when there is one. */
export interface RouteModelChoice {
  baseId: string
  contextId: null | string
  extended: boolean
  models: string[]
  /** The sibling's budget label (`872K`, else `900K`). */
  size: string
}

/** The route stores the `…-900k` id itself, what the child agent runs, exactly as the main picker's toggle would.
 *  Only the context sibling folds: a `…-fast` or dated id is a model the route may name, so it stays listed. */
export function routeModelChoice(provider: ModelOptionProvider | undefined, model: string): RouteModelChoice {
  const models = provider?.models ?? []
  const present = new Set(models)

  const baseOf = (id: string) =>
    id.toLowerCase().endsWith(CONTEXT_VARIANT_SUFFIX) && present.has(id.slice(0, -CONTEXT_VARIANT_SUFFIX.length))
      ? id.slice(0, -CONTEXT_VARIANT_SUFFIX.length)
      : null

  const baseId = baseOf(model) ?? model
  const contextId = present.has(`${baseId}${CONTEXT_VARIANT_SUFFIX}`) ? `${baseId}${CONTEXT_VARIANT_SUFFIX}` : null

  return {
    baseId,
    contextId,
    extended: contextId !== null && model === contextId,
    models: models.filter(id => baseOf(id) === null),
    size: contextBudgetLabel(contextId ? provider?.capabilities?.[contextId]?.context_window : null)
  }
}

/** The model alias a stored route keeps following: until the draft picks a provider or model of its own. */
export const followedAlias = (draft: ModelRouteDraft, route?: DelegationModelRoute | null): string =>
  draft.provider.trim() || draft.model.trim() ? '' : (route?.model_alias ?? '')

/** Field → problem, empty when the draft can be saved. `taken` = names of the OTHER routes.
 *  A stored route with only a base_url (hand-written YAML) keeps it and needs no provider; one that follows a
 *  model alias needs neither provider nor model. */
export function validateRouteDraft(
  draft: ModelRouteDraft,
  taken: readonly string[],
  hasBaseUrl = false,
  followsAlias = false
): Partial<Record<RouteField | 'fallbacks', RouteError>> {
  const errors: Partial<Record<RouteField | 'fallbacks', RouteError>> = {}
  const name = draft.name.trim()

  if (!name) {
    errors.name = 'required'
  } else if (/\s/.test(name)) {
    errors.name = 'spaces'
  } else if (taken.includes(name)) {
    errors.name = 'duplicate'
  }

  if (!draft.description.trim()) {
    errors.description = 'required'
  }

  if (!draft.model.trim() && !followsAlias) {
    errors.model = 'required'
  }

  if (!draft.provider.trim() && !hasBaseUrl && !followsAlias) {
    errors.provider = 'required'
  }

  if (draft.fallbacksIncomplete) {
    errors.fallbacks = 'required'
  }

  return errors
}

const TEXT_FIELDS: readonly TextField[] = [
  'name',
  'description',
  'provider',
  'model',
  'reasoning_effort',
  'service_tier'
]

/** Normalize a route's `fallback_providers` (list, or a legacy single non-empty mapping) to a list. */
export function routeFallbackList(value: DelegationModelRoute['fallback_providers']): unknown[] {
  if (Array.isArray(value)) {
    return value
  }

  if (value && Object.keys(value).length > 0) {
    return [value]
  }

  return []
}

/** The stored route for `draft`: edited fields replace, blank optional fields drop, unknown keys stay. An edited
 *  route names the route it came from (`original_name`), so the server keeps its stored key through a rename. */
export function routeFromDraft(draft: ModelRouteDraft, previous?: DelegationModelRoute): DelegationModelRoute {
  const next: Record<string, unknown> = { ...previous, ...(previous ? { original_name: previous.name } : {}) }

  for (const field of TEXT_FIELDS) {
    const value = draft[field].trim()

    if (value) {
      next[field] = value
    } else {
      delete next[field]
    }
  }

  if (!followedAlias(draft, previous)) {
    delete next.model_alias
  }

  if (draft.daybreak) {
    next.daybreak = true
  } else {
    delete next.daybreak
  }

  // Unedited, the stored value is already in `next`. Emptying a chain writes `[]`; emptying nothing changes nothing.
  const stored = routeFallbackList(previous?.fallback_providers)

  if (draft.fallbacks && (draft.fallbacks.length > 0 || stored.length > 0)) {
    next.fallback_providers = draft.fallbacks
  }

  return next as DelegationModelRoute
}

/** A default route always exists while routes do, so the subagent model below is plainly unused. */
function withDefault(options: DelegationModelRoute[], preferred: null | string): DelegationModelMap {
  const names = options.map(option => option.name)

  return { options, default: preferred && names.includes(preferred) ? preferred : (names[0] ?? null) }
}

/** Insert (`original` null) or replace the route called `original`; a rename carries the default along. */
export function upsertRoute(map: DelegationModelMap, original: null | string, route: DelegationModelRoute) {
  const index = original === null ? -1 : map.options.findIndex(option => option.name === original)
  const options = index < 0 ? [...map.options, route] : map.options.map((o, i) => (i === index ? route : o))
  const preferred = original !== null && map.default === original ? route.name : map.default

  return withDefault(options, preferred)
}

export const removeRoute = (map: DelegationModelMap, name: string) =>
  withDefault(
    map.options.filter(option => option.name !== name),
    map.default === name ? null : map.default
  )

export const setDefaultRoute = (map: DelegationModelMap, name: string) => withDefault(map.options, name)

/** Check or uncheck a profile; the first checked profile becomes the default when none is. */
export function toggleProfileRoute(
  routes: DelegationProfileRoutes,
  name: string,
  on: boolean
): DelegationProfileRoutes {
  const profiles = on
    ? routes.profiles.some(p => p.name === name)
      ? routes.profiles
      : [...routes.profiles, { name }]
    : routes.profiles.filter(p => p.name !== name)

  const names = profiles.map(p => p.name)
  const preferred = routes.default && names.includes(routes.default) ? routes.default : null

  return { profiles, default: preferred ?? names[0] ?? null }
}

export function describeProfileRoute(
  routes: DelegationProfileRoutes,
  name: string,
  description: string
): DelegationProfileRoutes {
  return {
    ...routes,
    profiles: routes.profiles.map(p => {
      if (p.name !== name) {
        return p
      }

      const text = description.trim()

      return text ? { name, description: text } : { name }
    })
  }
}

export const setDefaultProfileRoute = (routes: DelegationProfileRoutes, name: string): DelegationProfileRoutes => ({
  ...routes,
  default: name
})
