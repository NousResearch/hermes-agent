import { sortCatalogPlugins } from '@hermes/shared'

import { memoArgs } from '@/lib/memo-args'

import { PLUGIN_TIER_ORDER, pluginTier } from './catalog-curation'
import { type CatalogEntry, type CatalogKind, catalogLabel } from './catalog-data'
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

/** Search terms: lowercase, with separators read as spaces so `kanban-gantt` finds `kanban gantt`. */
const catalogQueryWords = (query: string) => {
  const normalized = query.toLowerCase().replace(/[-_]+/g, ' ').replace(/\s+/g, ' ').trim()

  return normalized ? normalized.split(' ') : []
}

/** Facets combine as AND across groups and OR within one. */
export function filterCatalog(
  entries: CatalogEntry[],
  facets: CatalogFacets,
  query: string,
  isInstalled: (entry: CatalogEntry) => boolean,
  kind: CatalogKind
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
      (!query || words.every(word => entry.search.includes(word)))
  )
}

/** Returns a new array; `discover` keeps the feed's curated order and `relevance` keeps the
 *  caller's order (rankCatalogMatches applies the search tiers on top of it). */
export function sortCatalog(entries: CatalogEntry[], sort: CatalogSort, kind: CatalogKind) {
  if (sort === 'discover' || sort === 'relevance') {
    return entries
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

const normalizeSearchText = (value: string) =>
  value.toLowerCase().replace(/[-_]+/g, ' ').replace(/\s+/g, ' ').trim()

function fieldRank(value: string, phrase: string, tokens: string[]): number {
  const normalized = normalizeSearchText(value)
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

function groupRank(values: Array<string | undefined>, phrase: string, tokens: string[], tier: number): number {
  const haystack = normalizeSearchText(values.filter(Boolean).join(' '))

  if (!haystack) {
    return TIER_NONE
  }

  return haystack.includes(phrase) || (tokens.length > 1 && tokens.every(token => haystack.includes(token)))
    ? tier
    : TIER_NONE
}

function relevanceRank(entry: CatalogEntry, phrase: string, tokens: string[]): number {
  const nameRank = Math.min(
    fieldRank(entry.name, phrase, tokens),
    fieldRank(entry.identifier, phrase, tokens),
    fieldRank(catalogLabel(entry.name), phrase, tokens)
  )

  if (nameRank !== TIER_NONE) {
    return nameRank
  }

  const metadataRank = groupRank(
    [...entry.tools, ...(entry.commands ?? []), entry.category, entry.categoryLabel, entry.author, ...entry.tags],
    phrase,
    tokens,
    TIER_METADATA
  )

  if (metadataRank !== TIER_NONE) {
    return metadataRank
  }

  const descriptionRank = groupRank(
    [
      entry.description,
      entry.overview,
      ...entry.hooks,
      ...(entry.middleware ?? []),
      ...entry.requirements,
      ...entry.platforms,
      entry.source
    ],
    phrase,
    tokens,
    TIER_DESCRIPTION
  )

  if (descriptionRank !== TIER_NONE) {
    return descriptionRank
  }

  // `search` also carries fields the groups above do not name; it still only matched on prose.
  return tokens.every(token => entry.search.includes(token)) ? TIER_DESCRIPTION : TIER_NONE
}

/** Best-first relevance tier for a non-empty query: 0 exact name/id/label, 1 name/id/label
 *  prefix, 2 name/id/label contains, 3 metadata, 4 description/hooks/middleware/env prose. */
export function catalogRelevanceTier(entry: CatalogEntry, query: string): number {
  const phrase = normalizeSearchText(query)

  return phrase ? relevanceRank(entry, phrase, phrase.split(' ')) : TIER_EXACT
}

/** Stable relevance order for a non-empty query. Within a tier the caller's sort order stays;
 *  exact name matches put installed/bundled rows first so the library copy is never buried. */
export function rankCatalogMatches(
  entries: CatalogEntry[],
  query: string,
  isInstalled: (entry: CatalogEntry) => boolean = () => false
): CatalogEntry[] {
  const phrase = normalizeSearchText(query)

  if (!phrase) {
    return entries
  }

  const tokens = phrase.split(' ')

  return entries
    .map((entry, index) => ({ entry, index, tier: relevanceRank(entry, phrase, tokens) }))
    .sort(
      (a, b) =>
        a.tier - b.tier ||
        (a.tier === TIER_EXACT ? Number(isInstalled(b.entry)) - Number(isInstalled(a.entry)) : 0) ||
        a.index - b.index
    )
    .map(({ entry }) => entry)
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
