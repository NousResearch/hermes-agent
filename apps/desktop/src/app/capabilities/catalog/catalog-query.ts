import { sortCatalogPlugins } from '@hermes/shared'

import type { CatalogTranslations } from '@/i18n/types_catalog'
import { memoArgs } from '@/lib/memo-args'

import { PLUGIN_TIER_ORDER, pluginTier } from './catalog-curation'
import { type CatalogEntry, type CatalogKind, searchText } from './catalog-data'
import type { FacetRow } from './catalog-filters'

export type CatalogSort = 'relevance' | 'discover' | 'usage' | 'stars' | 'newest' | 'updated' | 'name'

/** The toolbar's sort value: `auto` follows the query — Relevance while searching, the kind's
 *  browse default otherwise — so no effect has to reset it when the search starts or clears. */
export type CatalogSortChoice = CatalogSort | 'auto'

/** Browse default when the user has not picked a sort: curated feed order for skills, the
 *  pre-sorted (stars) feed for plugins. Searching amends this to `relevance`. */
export const catalogDefaultSort = (kind: CatalogKind): CatalogSort => (kind === 'plugins' ? 'stars' : 'discover')

/** The concrete order `choice` means for this kind and query. */
export const resolveCatalogSort = (choice: CatalogSortChoice, kind: CatalogKind, query: string): CatalogSort =>
  choice === 'auto' || (!query && choice === 'relevance') ? (query ? 'relevance' : catalogDefaultSort(kind)) : choice

export interface CatalogFacets {
  sources: string[]
  categories: string[]
  tags: string[]
  installedOnly: boolean
  updatesOnly: boolean
}

export const EMPTY_FACETS: CatalogFacets = { sources: [], categories: [], tags: [], installedOnly: false, updatesOnly: false }

/** Facet value an entry files under: the normalized tier for plugins, the registry for skills. */
export const facetSource = (entry: CatalogEntry, kind: CatalogKind) => (kind === 'plugins' ? pluginTier(entry) : entry.source)

// The facet rows below each walk the whole feed (~100k skills). They are memoized on the arguments'
// identities, so a revisit, or a render that changes nothing they read, reuses the last rows.

/** Source facet rows; for plugins, the tiers present, in trust order. */
export const catalogSources = memoArgs((entries: CatalogEntry[], kind: CatalogKind) => {
  const present = new Set(entries.map(entry => facetSource(entry, kind)))

  return kind === 'plugins' ? PLUGIN_TIER_ORDER.filter(tier => present.has(tier)) : [...present]
})

export function sourceFacetValues(entries: CatalogEntry[], kind: CatalogKind, sources: Record<string, string> = {}) {
  return [...new Set([...catalogSources(entries, kind), ...Object.keys(sources)])]
}

/** Category facet rows with counts, A–Z with "Other" last. */
export const catalogCategories = memoArgs((entries: CatalogEntry[]) => {
  const values = new Map<string, { label: string; count: number }>()

  for (const entry of entries) {
    values.set(entry.category, { label: entry.categoryLabel, count: (values.get(entry.category)?.count ?? 0) + 1 })
  }

  return [...values].sort((a, b) => categoryRank(a) - categoryRank(b) || a[1].label.localeCompare(b[1].label))
})

const categoryRank = (row: [string, { label: string }]) => (row[0] === 'other' || row[1].label.toLowerCase() === 'other' ? 1 : 0)

/** The most common tags plus whatever is selected; search covers the long tail. */
export const catalogTags = memoArgs((entries: CatalogEntry[], selected: string[], limit: number): FacetRow[] => {
  const counts = new Map<string, number>()

  for (const entry of entries) {
    for (const value of new Set(entry.tags)) {
      counts.set(value, (counts.get(value) ?? 0) + 1)
    }
  }

  const ranked = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
  const shown = new Set([...ranked.slice(0, limit).map(([value]) => value), ...selected])

  return ranked.filter(([value]) => shown.has(value)).map(([value, count]) => ({ value, label: value, count }))
})

/** Search terms in `searchText` form, so `kanban-gantt` finds `kanban gantt`. */
const catalogQueryWords = (query: string) => {
  const normalized = searchText(query)

  return normalized ? normalized.split(' ') : []
}

/** Facets combine as AND across groups and OR within one. */
export function filterCatalog(
  entries: CatalogEntry[],
  facets: CatalogFacets,
  query: string,
  isInstalled: (entry: CatalogEntry) => boolean,
  kind: CatalogKind,
  pluginCategories?: CatalogTranslations['pluginCategories']
) {
  const { sources, categories, tags, installedOnly, updatesOnly } = facets

  // Nothing narrows: the same list, so what derives from it downstream stays memoized.
  if (!sources.length && !categories.length && !tags.length && !installedOnly && !updatesOnly && !query) {
    return entries
  }

  const words = catalogQueryWords(query)

  return entries.filter(
    entry =>
      (!sources.length || sources.includes(facetSource(entry, kind))) &&
      (!categories.length || categories.includes(entry.category)) &&
      (!tags.length || tags.some(tag => entry.tags.includes(tag))) &&
      (!installedOnly || isInstalled(entry)) &&
      (!updatesOnly || Boolean(entry.updateAvailable)) &&
      (!query || words.every(word =>
        entry.search.includes(word) ||
        (kind === 'plugins' && pluginCategories?.[entry.category]?.label?.toLowerCase().includes(word))
      ))
  )
}

/** Returns a new array; `discover` keeps the feed's curated order. `relevance` is most starred
 *  first, keeping feed order among equal or unknown stars; rankCatalogMatches puts the name-first
 *  search tiers on top of whichever order is chosen. */
export function sortCatalog(entries: CatalogEntry[], sort: CatalogSort, kind: CatalogKind) {
  if (sort === 'discover') {
    return entries
  }

  if (sort === 'relevance') {
    return [...entries].sort((a, b) => (b.stars ?? -1) - (a.stars ?? -1))
  }

  if (kind === 'plugins' && sort !== 'name' && sort !== 'usage') {
    return sortCatalogPlugins(entries, sort)
  }

  if (sort === 'usage') {
    return [...entries].sort((a, b) => (b.usage ?? -1) - (a.usage ?? -1) || a.name.localeCompare(b.name))
  }

  if (sort === 'name') {
    return [...entries].sort((a, b) => a.name.localeCompare(b.name))
  }

  if (sort === 'stars') {
    return [...entries].sort((a, b) => (b.stars ?? -1) - (a.stars ?? -1) || a.name.localeCompare(b.name))
  }

  const field = sort === 'newest' ? 'addedAt' : 'updatedAt'
  const time = new Map(entries.map(entry => [entry.id, Date.parse(entry[field] ?? '') || 0]))

  return [...entries].sort((a, b) => time.get(b.id)! - time.get(a.id)! || a.name.localeCompare(b.name))
}

// Relevance tiers, best first. A displayed name beats metadata; free-text mentions come last.
const TIER_EXACT = 0
const TIER_PREFIX = 1
const TIER_NAME = 2
const TIER_METADATA = 3
const TIER_DESCRIPTION = 4
const TIER_NONE = 5

function fieldRank(normalized: string, phrase: string, tokens: string[]): number {
  if (!normalized) {
    return TIER_NONE
  }

  if (normalized === phrase) {
    return TIER_EXACT
  }

  if (normalized.startsWith(phrase)) {
    return TIER_PREFIX
  }

  if (normalized.includes(phrase) || (tokens.length > 1 && tokens.every(token => normalized.includes(token)))) {
    return TIER_NAME
  }

  return TIER_NONE
}

const groupMatches = (haystack: string, phrase: string, tokens: string[]) =>
  Boolean(haystack) &&
  (haystack.includes(phrase) || (tokens.length > 1 && tokens.every(token => haystack.includes(token))))

function relevanceRank(entry: CatalogEntry, phrase: string, tokens: string[]): number {
  const nameRank = Math.min(...entry.searchNames.map(name => fieldRank(name, phrase, tokens)))

  if (nameRank !== TIER_NONE) {
    return nameRank
  }

  if (groupMatches(entry.searchMetadata, phrase, tokens)) {
    return TIER_METADATA
  }

  // Description, overview, hooks, env and the other `search` fields: every token is somewhere in prose.
  return tokens.every(token => entry.search.includes(token)) ? TIER_DESCRIPTION : TIER_NONE
}

/** Best-first relevance tier for a non-empty query: 0 exact name/id/label, 1 name/id/label
 *  prefix, 2 name/id/label contains, 3 metadata, 4 description/hooks/middleware/env prose. */
export function catalogRelevanceTier(entry: CatalogEntry, query: string): number {
  const phrase = searchText(query)

  return phrase ? relevanceRank(entry, phrase, phrase.split(' ')) : TIER_EXACT
}

/** Stable relevance order for a non-empty query. Within a tier the caller's sort order stays;
 *  exact name matches put installed/bundled rows first so the library copy is never buried. */
export function rankCatalogMatches(
  entries: CatalogEntry[],
  query: string,
  isInstalled: (entry: CatalogEntry) => boolean = () => false
): CatalogEntry[] {
  const phrase = searchText(query)

  if (!phrase) {
    return entries
  }

  const tokens = phrase.split(' ')
  // One bucket per tier, filled in caller order: a stable O(n) pass instead of a 100k-row sort.
  const tiers: CatalogEntry[][] = Array.from({ length: TIER_NONE + 1 }, () => [])
  const installedExact: CatalogEntry[] = []

  for (const entry of entries) {
    const tier = relevanceRank(entry, phrase, tokens)
    const bucket = tier === TIER_EXACT && isInstalled(entry) ? installedExact : tiers[tier]!

    bucket.push(entry)
  }

  return installedExact.concat(...tiers)
}

/** First `limit` entries sharing a category or tag with `entry`; stops early on large feeds. */
export function relatedEntries(entries: CatalogEntry[], entry: CatalogEntry, limit: number) {
  const matches: CatalogEntry[] = []

  for (const candidate of entries) {
    if (matches.length === limit) {
      break
    }

    if (
      candidate.id !== entry.id &&
      (candidate.category === entry.category || candidate.tags.some(tag => entry.tags.includes(tag)))
    ) {
      matches.push(candidate)
    }
  }

  return matches
}

/** Sort orders this catalog can actually offer, best-fit first: each is backed by a real field
 *  (usage, stars, dates) or by the catalog itself (skills' curated `discover`, `name`). */
export function catalogSortValues(entries: CatalogEntry[], kind: CatalogKind, query?: string): CatalogSort[] {
  const available: Record<CatalogSort, boolean> = {
    // Relevance exists only while a search is active: it is what the query defaults to and what
    // "switch back to the search ranking" means after picking another order.
    relevance: Boolean(query),
    discover: kind === 'skills',
    usage: entries.some(entry => (entry.usage ?? 0) > 0),
    stars: entries.some(entry => entry.stars !== null),
    newest: entries.some(entry => entry.addedAt),
    updated: entries.some(entry => entry.updatedAt),
    name: true
  }

  return (Object.keys(available) as CatalogSort[]).filter(value => available[value])
}

/** The option a sort control shows as checked: `value` when it is offered, else the first one
 *  that is (a sparse local feed can lack `stars`/dates, but never `name`). */
export const checkedCatalogSort = (values: CatalogSort[], value: CatalogSort): CatalogSort => {
  const fallback = values[0]

  return !fallback || values.includes(value) ? value : fallback
}

export function catalogSortOptions(
  entries: CatalogEntry[],
  kind: CatalogKind,
  labels: Record<CatalogSort, string>,
  query?: string
) {
  return catalogSortValues(entries, kind, query).map(value => ({ value, label: labels[value] }))
}
