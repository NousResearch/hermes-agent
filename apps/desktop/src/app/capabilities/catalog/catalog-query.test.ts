import { describe, expect, it } from 'vitest'

import { type CatalogEntry, parseCatalog } from './catalog-data'
import {
  type CatalogFacets,
  catalogSortOptions,
  catalogSortValues,
  catalogSources,
  checkedCatalogSort,
  EMPTY_FACETS,
  filterCatalog,
  rankCatalogMatches,
  sortCatalog
} from './catalog-query'

const entry = (name: string, source: string) => ({ id: name, name, source, category: 'tools', tags: [], search: name }) as unknown as CatalogEntry

const facets = (sources: string[]): CatalogFacets => ({ sources, categories: [], tags: [], installedOnly: false, updatesOnly: false })

const plugins = [entry('a', 'community'), entry('b', 'user'), entry('c', 'verified'), entry('d', 'bundled'), entry('e', 'official')]

describe('plugin tier facet', () => {
  it('lists the tiers present in trust order and folds installed-only values in', () => {
    expect(catalogSources(plugins, 'plugins')).toEqual(['official', 'verified', 'community'])
    expect(catalogSources([entry('x', 'git'), entry('y', 'verified')], 'plugins')).toEqual(['verified', 'community'])
  })

  it('filters by the normalized tier', () => {
    const names = (sources: string[]) => filterCatalog(plugins, facets(sources), '', () => false, 'plugins').map(row => row.name)

    expect(names(['official'])).toEqual(['d', 'e'])
    expect(names(['community'])).toEqual(['a', 'b'])
    expect(names(['verified', 'official'])).toEqual(['c', 'd', 'e'])
  })

  it('keeps skills on their raw registry source', () => {
    const skills = [entry('s1', 'clawhub'), entry('s2', 'official'), entry('s3', 'clawhub')]

    expect(catalogSources(skills, 'skills')).toEqual(['clawhub', 'official'])
    expect(filterCatalog(skills, facets(['clawhub']), '', () => false, 'skills').map(row => row.name)).toEqual(['s1', 's3'])
  })
})

describe('installed-skill usage and updates', () => {
  const rows = [
    { ...entry('rare', 'local'), usage: 2 },
    { ...entry('feed', 'clawhub') },
    { ...entry('hot', 'hub'), usage: 40, updateAvailable: true },
    { ...entry('also', 'local'), usage: 2 }
  ] as CatalogEntry[]

  it('sorts by use count, most used first, ties A–Z, feed rows last', () => {
    expect(sortCatalog(rows, 'usage', 'skills').map(row => row.name)).toEqual(['hot', 'also', 'rare', 'feed'])
  })

  it('offers Most used only when something has been used', () => {
    const labels = { relevance: 'r', discover: 'd', usage: 'u', stars: 's', newest: 'n', updated: 'u2', name: 'a' }

    expect(catalogSortOptions(rows, 'skills', labels).map(o => o.value)).toContain('usage')
    expect(catalogSortOptions([entry('x', 'local')], 'skills', labels).map(o => o.value)).not.toContain('usage')
  })

  it('offers Relevance only while searching, and Name for both catalogs', () => {
    const labels = { relevance: 'r', discover: 'd', usage: 'u', stars: 's', newest: 'n', updated: 'u2', name: 'a' }
    const pluginRows = parseCatalog('plugins', [
      { name: 'charlie', tier: 'community', stars: 1, addedAt: '2024-01-01', updatedAt: '2024-01-01' },
      { name: 'alpha', tier: 'community', stars: 30, addedAt: '2024-03-01', updatedAt: '2024-02-01' }
    ])

    expect(catalogSortOptions(pluginRows, 'plugins', labels).map(o => o.value)).toEqual([
      'stars',
      'newest',
      'updated',
      'name'
    ])
    expect(catalogSortOptions(pluginRows, 'plugins', labels, 'kanban').map(o => o.value)).toEqual([
      'relevance',
      'stars',
      'newest',
      'updated',
      'name'
    ])
    expect(catalogSortOptions(pluginRows, 'plugins', labels, '').map(o => o.value)).not.toContain('relevance')
    expect(catalogSortOptions([], 'plugins', labels).map(o => o.value)).toEqual(['name'])
  })

  it('never offers an order without data, and always checks one', () => {
    const sparse = parseCatalog('plugins', [{ name: 'solo', tier: 'community' }])
    const rich = parseCatalog('plugins', [{ name: 'starred', tier: 'community', stars: 12 }])

    expect(catalogSortValues(sparse, 'plugins', '')).toEqual(['name'])
    expect(checkedCatalogSort(catalogSortValues(sparse, 'plugins', ''), 'stars')).toBe('name')
    expect(catalogSortValues(rich, 'plugins', '')).toEqual(['stars', 'name'])
    expect(checkedCatalogSort(catalogSortValues(rich, 'plugins', ''), 'stars')).toBe('stars')
  })

  it('narrows to entries with an update', () => {
    expect(filterCatalog(rows, { ...EMPTY_FACETS, updatesOnly: true }, '', () => true, 'skills').map(row => row.name)).toEqual(['hot'])
  })
})

describe('search relevance', () => {
  const search = (entries: CatalogEntry[], query: string, isInstalled: (entry: CatalogEntry) => boolean = () => false) =>
    rankCatalogMatches(
      sortCatalog(filterCatalog(entries, EMPTY_FACETS, query, isInstalled, 'plugins'), 'stars', 'plugins'),
      query,
      isInstalled
    ).map(entry => entry.name)

  it('ranks an appended installed Kanban first, then name matches, then prose mentions', () => {
    const prose = 'A long analytics overview of boards, charts and reports. '.repeat(200)
    const feed = parseCatalog('plugins', [
      { name: 'analytics-board', tier: 'community', stars: 9_000, description: `${prose}Teams can also mention kanban once here.` },
      { name: 'roadmap-suite', tier: 'community', stars: 7_000, description: `${prose}Kanban appears once in this long overview.` },
      { name: 'kanban-gantt', stars: 40, tier: 'community', description: 'Gantt charts for boards.' },
      { name: 'kanban-graph', stars: 10, tier: 'community', description: 'Graph views for boards.' }
    ])
    // mergeInstalled appends the bundled copy after the public feed; the ranker must not leave it there.
    const installedKanban = parseCatalog('plugins', [
      { name: 'Kanban', tier: 'bundled', category: 'desktop', description: 'The built-in board.' }
    ])[0]!

    expect(search([...feed, installedKanban], 'kanban')).toEqual([
      'Kanban',
      'kanban-gantt',
      'kanban-graph',
      'analytics-board',
      'roadmap-suite'
    ])
  })

  it('scores multi-word name matches above metadata and prose mentions', () => {
    const entries = parseCatalog('plugins', [
      { name: 'workspace', tier: 'community', stars: 5_000, description: 'Find a memory graph of related notes.' },
      {
        name: 'recall',
        tier: 'community',
        stars: 100,
        description: 'Reusable context tools.',
        capabilities: { providesTools: ['memory_graph'] }
      },
      { name: 'memory-graph', tier: 'community', stars: 2, description: 'Visualize relationships between memories.' }
    ])

    expect(search(entries, 'memory graph')).toEqual(['memory-graph', 'recall', 'workspace'])
  })

  it('ranks a plugin tag above prose without outranking a name match', () => {
    const entries = parseCatalog('plugins', [
      { name: 'workspace', tier: 'community', stars: 5000, description: 'A video editing workspace.' },
      { name: 'cutroom', tier: 'community', tags: ['video-editor'] },
      { name: 'video-editor', tier: 'community' }
    ])

    expect(search(entries, 'video edit')).toEqual(['video-editor', 'cutroom', 'workspace'])
  })

  it('leaves browse order untouched when the query is empty', () => {
    const entries = parseCatalog('plugins', [
      { name: 'charlie', tier: 'community', stars: 1, addedAt: '2024-01-01', updatedAt: '2024-01-01' },
      { name: 'alpha', tier: 'community', stars: 30, addedAt: '2024-03-01', updatedAt: '2024-02-01' },
      { name: 'bravo', tier: 'community', stars: 10, addedAt: '2024-02-01', updatedAt: '2024-03-01' }
    ])

    expect(filterCatalog(entries, EMPTY_FACETS, '', () => false, 'plugins')).toBe(entries)
    expect(rankCatalogMatches(entries, '')).toBe(entries)
    expect(sortCatalog(entries, 'stars', 'plugins').map(row => row.name)).toEqual(['charlie', 'alpha', 'bravo'])
    expect(sortCatalog(entries, 'newest', 'plugins').map(row => row.name)).toEqual(['alpha', 'bravo', 'charlie'])
    expect(sortCatalog(entries, 'updated', 'plugins').map(row => row.name)).toEqual(['bravo', 'alpha', 'charlie'])
    expect(sortCatalog(entries, 'name', 'plugins').map(row => row.name)).toEqual(['alpha', 'bravo', 'charlie'])
    expect(sortCatalog(entries, 'relevance', 'plugins').map(row => row.name)).toEqual(['alpha', 'bravo', 'charlie'])
  })

  it('keeps name matches first under any order; the order only sorts inside a tier', () => {
    const entries = parseCatalog('plugins', [
      { name: 'zebra-prose', tier: 'community', stars: 900, description: 'A kanban mention in prose.' },
      { name: 'kanban-board', tier: 'community', stars: 5, description: 'Boards.' },
      { name: 'alpha-kanban', tier: 'community', stars: 10, description: 'Boards.' },
      { name: 'kanban-gantt', tier: 'community', stars: 40, description: 'Gantt charts.' }
    ])

    // Mirrors catalogResults: filter, the chosen order, then the name-first tiers.
    const ordered = (sort: 'name' | 'relevance') =>
      rankCatalogMatches(sortCatalog(filterCatalog(entries, EMPTY_FACETS, 'kanban', () => false, 'plugins'), sort, 'plugins'), 'kanban').map(
        row => row.name
      )

    // Relevance: most starred first inside each tier (name prefix, name contains, prose).
    expect(ordered('relevance')).toEqual(['kanban-gantt', 'kanban-board', 'alpha-kanban', 'zebra-prose'])
    // Name: A–Z inside each tier, never A–Z across them.
    expect(ordered('name')).toEqual(['kanban-board', 'kanban-gantt', 'alpha-kanban', 'zebra-prose'])
  })
})
