import type { DelegationModelMap, DelegationModelRoute, DelegationProfileRoutes } from '@/hermes'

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
  /** Worker terms (core route keys): the route's own model must see images (`requires: [vision]`), the most summary
   *  characters the parent receives (`result_chars`, blank = the shared cap) and the label its usage is reported under. */
  requires_vision: boolean
  result_chars: string
  usage_label: string
}

/** Core route keys a worker route writes; each is offered only where the backend forwards it to the child. */
export const WORKER_KEYS = ['requires', 'result_chars', 'usage_label'] as const
export type WorkerKey = (typeof WORKER_KEYS)[number]
export const MIN_RESULT_CHARS = 200

export type RouteField = Exclude<keyof ModelRouteDraft, 'daybreak' | 'requires_vision'>
type TextField = Exclude<RouteField, 'result_chars' | 'usage_label'>
export type RouteError = 'duplicate' | 'required' | 'resultChars' | 'spaces'

/** Saved as written: an explicit `normal` turns a provider's own Fast setting off; no tier leaves it alone. */
export const SERVICE_TIERS = ['normal', 'fast', 'ultrafast'] as const

export const emptyRouteDraft = (): ModelRouteDraft => ({
  name: '',
  description: '',
  provider: '',
  model: '',
  reasoning_effort: '',
  service_tier: '',
  daybreak: false,
  requires_vision: false,
  result_chars: '',
  usage_label: ''
})

export const draftFromRoute = (route: DelegationModelRoute): ModelRouteDraft => ({
  name: route.name ?? '',
  description: route.description ?? '',
  provider: route.provider ?? '',
  model: route.model ?? '',
  reasoning_effort: route.reasoning_effort ?? '',
  service_tier: route.service_tier ?? '',
  daybreak: route.daybreak === true,
  requires_vision: Array.isArray(route.requires) && route.requires.includes('vision'),
  result_chars: typeof route.result_chars === 'number' ? String(route.result_chars) : '',
  usage_label: typeof route.usage_label === 'string' ? route.usage_label : ''
})

/** The worker keys a draft sets (what the server checks against the backend's forwarded keys). */
export function draftWorkerKeys(draft: ModelRouteDraft): WorkerKey[] {
  const set: Record<WorkerKey, boolean> = {
    requires: draft.requires_vision,
    result_chars: Boolean(draft.result_chars.trim()),
    usage_label: Boolean(draft.usage_label.trim())
  }

  return WORKER_KEYS.filter(key => set[key])
}

/** Field → problem, empty when the draft can be saved. `taken` = names of the OTHER routes.
 *  A stored route with only a base_url (hand-written YAML) keeps it and needs no provider. */
export function validateRouteDraft(
  draft: ModelRouteDraft,
  taken: readonly string[],
  hasBaseUrl = false
): Partial<Record<RouteField, RouteError>> {
  const errors: Partial<Record<RouteField, RouteError>> = {}
  const name = draft.name.trim()

  if (!name) {
    errors.name = 'required'
  } else if (/\s/.test(name)) {
    errors.name = 'spaces'
  } else if (taken.includes(name)) {
    errors.name = 'duplicate'
  }

  for (const field of ['description', 'model'] as const) {
    if (!draft[field].trim()) {
      errors[field] = 'required'
    }
  }

  if (!draft.provider.trim() && !hasBaseUrl) {
    errors.provider = 'required'
  }

  const chars = draft.result_chars.trim()

  if (chars && (!/^\d+$/.test(chars) || Number(chars) < MIN_RESULT_CHARS)) {
    errors.result_chars = 'resultChars'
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

  if (draft.daybreak) {
    next.daybreak = true
  } else {
    delete next.daybreak
  }

  // `requires` keeps any other capability a hand-written route lists; the toggle owns `vision` only.
  const others = (Array.isArray(previous?.requires) ? previous.requires : []).filter(c => c !== 'vision')
  const requires = draft.requires_vision ? [...others, 'vision'] : others

  if (requires.length) {
    next.requires = requires
  } else {
    delete next.requires
  }

  const chars = draft.result_chars.trim()
  const label = draft.usage_label.trim()

  if (chars) {
    next.result_chars = Number(chars)
  } else {
    delete next.result_chars
  }

  if (label) {
    next.usage_label = label
  } else {
    delete next.usage_label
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
