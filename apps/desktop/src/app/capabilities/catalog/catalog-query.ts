import { sortCatalogPlugins } from '@hermes/shared'

import { memoArgs } from '@/lib/memo-args'

import { PLUGIN_TIER_ORDER, pluginTier } from './catalog-curation'
import type { CatalogEntry, CatalogKind } from './catalog-data'
import type { FacetRow } from './catalog-filters'

export type CatalogSort = 'discover' | 'usage' | 'stars' | 'newest' | 'updated' | 'name'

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

/** Query words, split where catalog ids separate them, so 'make plain' and 'make-plain' both become
 *  ['make', 'plain'] and match 'hermes-make-plain'. */
const queryTerms = (query: string) => query.toLowerCase().split(/[\s\-_/.,:;]+/).filter(Boolean)

/** Every word must appear somewhere in the entry's search blob, in any order. */
const matchesQuery = (search: string, terms: string[]) => terms.every(term => search.includes(term))

/** Facets combine as AND across groups and OR within one. */
export function filterCatalog(
  entries: CatalogEntry[],
  facets: CatalogFacets,
  query: string,
  isInstalled: (entry: CatalogEntry) => boolean,
  kind: CatalogKind
) {
  const { sources, categories, tags, installedOnly, updatesOnly } = facets
  const terms = query ? queryTerms(query) : []

  // Nothing narrows: the same list, so what derives from it downstream stays memoized.
  if (!sources.length && !categories.length && !tags.length && !installedOnly && !updatesOnly && !query) {
    return entries
  }

  return entries.filter(
    entry =>
      (!sources.length || sources.includes(facetSource(entry, kind))) &&
      (!categories.length || categories.includes(entry.category)) &&
      (!tags.length || tags.some(tag => entry.tags.includes(tag))) &&
      (!installedOnly || isInstalled(entry)) &&
      (!updatesOnly || Boolean(entry.updateAvailable)) &&
      (!terms.length || matchesQuery(entry.search, terms))
  )
}

/** Returns a new array; `discover` keeps the feed's curated order. */
export function sortCatalog(entries: CatalogEntry[], sort: CatalogSort, kind: CatalogKind) {
  if (sort === 'discover') {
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

export function catalogSortOptions(entries: CatalogEntry[], kind: CatalogKind, labels: Record<CatalogSort, string>) {
  const available: Record<CatalogSort, boolean> = {
    discover: kind === 'skills',
    usage: entries.some(entry => (entry.usage ?? 0) > 0),
    stars: entries.some(entry => entry.stars !== null),
    newest: entries.some(entry => entry.addedAt),
    updated: entries.some(entry => entry.updatedAt),
    name: kind === 'skills'
  }

  return (Object.keys(available) as CatalogSort[])
    .filter(value => available[value])
    .map(value => ({ value, label: labels[value] }))
}
