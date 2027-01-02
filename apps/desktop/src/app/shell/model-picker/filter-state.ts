import type { ModelOptionProvider } from '@hermes/shared'
import { atom } from 'nanostores'

import { persistString, readJson, storedString, writeJson } from '@/lib/storage'

import type { ModelPickerCopy } from './copy'
import { formatModelPickerCopy } from './copy'

export type ModelPickerSort = 'alphabetical' | 'coding' | 'everyday' | 'recent'

export interface ModelPickerFilterState {
  providerId: string | null
  favoritesOnly: boolean
  sort: ModelPickerSort
}

export const DEFAULT_MODEL_PICKER_FILTER_STATE: ModelPickerFilterState = {
  favoritesOnly: false,
  providerId: null,
  sort: 'alphabetical'
}

/** The trigger's applied state covers the TASK filter only; the provider
 *  selector paints its own applied state beside it. */
export function isTaskFilterApplied(state: ModelPickerFilterState): boolean {
  return state.favoritesOnly || state.sort !== 'alphabetical'
}

export function isProviderFilterApplied(state: ModelPickerFilterState): boolean {
  return state.providerId !== null
}

/** One provider::model key, the same identity every model store uses. */
export function modelPickerKey(provider: string, model: string): string {
  return `${provider}::${model}`
}

/** Display bare lowercase `custom` provider names as `Custom` in the picker UI
 *  without touching backend payloads or deliberate provider casing. */
export function providerDisplayName(name: string): string {
  return name.trim() === 'custom' ? 'Custom' : name
}

const SORT_STORAGE_KEY = 'hermes.desktop.modelPicker.sort.v1'
const FILTER_STORAGE_KEY = 'hermes.desktop.modelPicker.filters.v1'
const SORTS: readonly ModelPickerSort[] = ['alphabetical', 'coding', 'everyday', 'recent']

/** What the picker opens with: the sort, provider and favorites filter the user last chose (#169504).
 *  Anything unreadable falls back to that field's default. */
export function initialModelPickerFilterState(): ModelPickerFilterState {
  const stored = storedString(SORT_STORAGE_KEY)
  const filters = readJson<Partial<Record<keyof ModelPickerFilterState, unknown>>>(FILTER_STORAGE_KEY)

  return {
    favoritesOnly: filters?.favoritesOnly === true,
    providerId: typeof filters?.providerId === 'string' && filters.providerId.trim() ? filters.providerId : null,
    sort: SORTS.find(sort => sort === stored) ?? 'alphabetical'
  }
}

/** What one control changes; the other fields keep what the person chose before. */
export type ModelPickerFilterChange = Partial<ModelPickerFilterState>

/**
 * The filter applied right now, which is not always the one the person chose. A field `set` in this opening does
 * what it says. A remembered one is ignored while it leaves nothing to pick, each on its own: the provider when it
 * can show no model at all, then the favorites when none is in that provider. A search whose matches the remembered
 * fields hide looks through the whole catalog. `hasRows` says whether a filter paints any model row.
 */
export function appliedFilterState(
  chosen: ModelPickerFilterState,
  set: ModelPickerFilterChange,
  hasRows: (state: ModelPickerFilterState, search: string) => boolean,
  search: string
): ModelPickerFilterState {
  const everyModel = { ...chosen, favoritesOnly: false, providerId: null, ...set }
  const applied = { ...chosen }

  if (set.providerId === undefined && !hasRows({ ...chosen, favoritesOnly: false }, '')) {
    applied.providerId = null
  }

  if (set.favoritesOnly === undefined && !hasRows(applied, '')) {
    applied.favoritesOnly = false
  }

  return search.trim() && !hasRows(applied, search) && hasRows(everyModel, search) ? everyModel : applied
}

export function rememberModelPickerFilters({ favoritesOnly, providerId, sort }: ModelPickerFilterState): void {
  persistString(SORT_STORAGE_KEY, sort)
  writeJson(FILTER_STORAGE_KEY, { favoritesOnly, providerId })
}

const RECENT_STORAGE_KEY = 'hermes.desktop.modelPicker.recents.v1'
const RECENT_LIMIT = 24

export interface RecentModelUse {
  at: number
  key: string
}

function readRecentModels(): RecentModelUse[] {
  const parsed = readJson<unknown>(RECENT_STORAGE_KEY)

  if (!Array.isArray(parsed)) {
    return []
  }

  const seen = new Set<string>()

  return parsed
    .filter(
      (entry): entry is RecentModelUse =>
        Boolean(entry) &&
        typeof entry === 'object' &&
        typeof (entry as RecentModelUse).key === 'string' &&
        typeof (entry as RecentModelUse).at === 'number' &&
        Number.isFinite((entry as RecentModelUse).at) &&
        !seen.has((entry as RecentModelUse).key) &&
        Boolean(seen.add((entry as RecentModelUse).key))
    )
    .sort((a, b) => b.at - a.at)
    .slice(0, RECENT_LIMIT)
}

/** Models accepted from this picker, most recently used first. A local
 *  presentation preference like favorites: it never reshapes the backend
 *  catalog and writes nothing until the user actually picks a model. */
export const $recentModels = atom<RecentModelUse[]>(readRecentModels())

/** Remember an accepted selection. Same-second picks keep the newest first;
 *  re-picking promotes the model without duplicating it. */
export function recordRecentModel(provider: string, model: string, now = Date.now()): void {
  const key = modelPickerKey(provider, model)
  const next = [{ at: now, key }, ...$recentModels.get().filter(entry => entry.key !== key && entry.at <= now)].slice(
    0,
    RECENT_LIMIT
  )

  $recentModels.set(next)
  writeJson(RECENT_STORAGE_KEY, next)
}

/** Test/teardown seam; never called by UI code. */
export function resetRecentModels(): void {
  $recentModels.set([])
  writeJson(RECENT_STORAGE_KEY, [])
}

export interface ModelTaskRank {
  coding?: number | null
  everyday?: number | null
}

/** Optional benchmark metadata a provider MAY carry. The picker never invents
 *  a score: an absent map simply falls back to the catalog's own order. */
export type ModelTaskRankMap = Record<string, ModelTaskRank>

interface ProviderWithTaskRanks extends ModelOptionProvider {
  taskRanks?: ModelTaskRankMap | null
}

function baseModelId(model: string): string {
  return /-fast$/i.test(model) ? model.replace(/-fast$/i, '') : model
}

function compareIds(a: string, b: string): number {
  const left = a.toLowerCase()
  const right = b.toLowerCase()

  return left < right ? -1 : left > right ? 1 : 0
}

function rankOf(provider: ModelOptionProvider, model: string, sort: 'coding' | 'everyday'): number | null {
  const ranks = (provider as ProviderWithTaskRanks).taskRanks
  const rank = ranks?.[model]?.[sort] ?? ranks?.[baseModelId(model)]?.[sort]

  return typeof rank === 'number' && Number.isFinite(rank) ? rank : null
}

function sortModels(
  provider: ModelOptionProvider,
  models: readonly string[],
  state: ModelPickerFilterState,
  recentIndex: ReadonlyMap<string, number>
): string[] {
  const list = [...models]

  if (state.sort === 'alphabetical') {
    // The catalog's own order is already the curated/alphabetical listing,
    // and it carries plan-usage "Recommended" picks first. Preserve it.
    return list
  }

  if (state.sort === 'recent') {
    return list.sort((a, b) => {
      const left = recentIndex.get(modelPickerKey(provider.slug, a)) ?? Number.POSITIVE_INFINITY
      const right = recentIndex.get(modelPickerKey(provider.slug, b)) ?? Number.POSITIVE_INFINITY

      return left === right ? compareIds(a, b) : left - right
    })
  }

  const taskSort = state.sort === 'coding' ? 'coding' : 'everyday'
  const ranked = list.map(model => ({ model, rank: rankOf(provider, model, taskSort) }))

  // No benchmark metadata at all: curated order, never fabricated scores.
  if (ranked.every(entry => entry.rank === null)) {
    return list
  }

  return ranked
    .sort((a, b) => {
      if (a.rank !== null && b.rank !== null && a.rank !== b.rank) {
        return a.rank - b.rank
      }

      if (a.rank === null && b.rank !== null) {
        return 1
      }

      if (a.rank !== null && b.rank === null) {
        return -1
      }

      return compareIds(a.model, b.model)
    })
    .map(entry => entry.model)
}

export interface ApplyModelPickerFiltersInput {
  favoriteKeys: readonly string[]
  providers: readonly ModelOptionProvider[]
  recentUses?: readonly RecentModelUse[]
  state: ModelPickerFilterState
}

/**
 * Pure, deterministic provider-shaped view of the catalog. Providers keep
 * their catalog order; models are narrowed by provider/favorites and ordered
 * by the active sort. Every provider row is replaced, never mutated.
 */
export function applyModelPickerFilters({
  favoriteKeys,
  providers,
  recentUses = [],
  state
}: ApplyModelPickerFiltersInput): ModelOptionProvider[] {
  const favorites = new Set(favoriteKeys)
  const recentIndex = new Map(recentUses.map((entry, index) => [entry.key, index]))
  const scoped =
    state.providerId === null ? providers : providers.filter(provider => provider.slug === state.providerId)

  return scoped.map(provider => {
    let models = [...(provider.models ?? [])]

    if (state.favoritesOnly) {
      models = models.filter(model => {
        const key = modelPickerKey(provider.slug, model)

        return favorites.has(key) || favorites.has(modelPickerKey(provider.slug, baseModelId(model)))
      })
    }

    return {
      ...provider,
      models: sortModels(provider, models, state, recentIndex)
    }
  })
}

export const CONNECTED_PROVIDER_BUCKETS = ['0', '1', '2-3', '4+'] as const
export type ConnectedProviderCountBucket = (typeof CONNECTED_PROVIDER_BUCKETS)[number]

export function connectedProviderCountBucket(count: number): ConnectedProviderCountBucket {
  if (count <= 0) {
    return '0'
  }

  if (count === 1) {
    return '1'
  }

  return count <= 3 ? '2-3' : '4+'
}

export function describeProviderFilter(
  state: ModelPickerFilterState,
  providers: readonly Pick<ModelOptionProvider, 'name' | 'slug'>[],
  copy: ModelPickerCopy
): string {
  if (state.providerId === null) {
    return copy.providerFilterAll
  }

  return formatModelPickerCopy(copy.providerFilterActive, {
    provider: providerDisplayName(
      providers.find(provider => provider.slug === state.providerId)?.name ?? state.providerId
    )
  })
}

/** Which filters leave models out of the list, '' when none does. */
export function describeHidingFilters(
  state: ModelPickerFilterState,
  providers: readonly ModelOptionProvider[],
  shown: readonly ModelOptionProvider[],
  copy: ModelPickerCopy
): string {
  const count = (rows: readonly ModelOptionProvider[]) => rows.reduce((sum, row) => sum + (row.models?.length ?? 0), 0)

  if (count(shown) >= count(providers)) {
    return ''
  }

  return [
    isProviderFilterApplied(state) ? describeProviderFilter(state, providers, copy) : '',
    state.favoritesOnly ? copy.favoritesOnly : ''
  ]
    .filter(Boolean)
    .join(' · ')
}

export function sortLabel(sort: ModelPickerSort, copy: ModelPickerCopy): string {
  switch (sort) {
    case 'recent':
      return copy.mostRecentlyUsed
    case 'coding':
      return copy.codingTasks
    case 'everyday':
      return copy.everydayTasks
    default:
      return copy.alphabetical
  }
}

export function describeTaskFilter(state: ModelPickerFilterState, copy: ModelPickerCopy): string {
  const sorted = state.sort !== 'alphabetical'

  if (state.favoritesOnly) {
    return sorted
      ? formatModelPickerCopy(copy.taskFilterFavoritesAndSort, { sort: sortLabel(state.sort, copy) })
      : copy.taskFilterFavorites
  }

  return sorted
    ? formatModelPickerCopy(copy.taskFilterSort, { sort: sortLabel(state.sort, copy) })
    : copy.taskFilterNone
}
