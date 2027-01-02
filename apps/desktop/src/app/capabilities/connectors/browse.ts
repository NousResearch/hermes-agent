import { groupIdOf } from './derive-page'
import {
  browseCategoryOfCard,
  type ConnectionCategoryKey,
  SIMPLE_CATEGORY_ORDER
} from './redesign/taxonomy'
import type { ConnectorCardModel, ConnectorGroupId, ConnectorsFilter, ConnectorSourceId } from './types'

/**
 * The classic Connectors page as a marketplace: category chips and a Filters popover like the
 * Plugins catalog. Pure functions, so the page and its tests share one source of truth.
 */

/** Category order on the classic page; unmapped apps read last. */
export const BROWSE_CATEGORY_ORDER: readonly ConnectionCategoryKey[] = [...SIMPLE_CATEGORY_ORDER, 'other']

export const BROWSE_SOURCES: readonly ConnectorSourceId[] = ['managed', 'device']

/** The page's status choices, in the old segmented control's order. */
export const BROWSE_STATUSES = ['all', 'connected', 'local', 'available', 'off'] as const

export type BrowseStatus = (typeof BROWSE_STATUSES)[number]

export interface BrowseSection {
  /** 'yours' heads the landing view: apps connected or on this device. 'off' ends it: turned-off ones. */
  id: 'off' | 'yours' | ConnectionCategoryKey
  cards: ConnectorCardModel[]
}

export interface BrowseFacets {
  categories: Array<{ id: ConnectionCategoryKey; count: number }>
  sources: Array<{ id: ConnectorSourceId; count: number }>
  statuses: Array<{ id: BrowseStatus; count: number }>
}

export interface BrowseModel {
  facets: BrowseFacets
  sections: BrowseSection[]
  /** Cards shown on the page after every filter. */
  total: number
  /** Number of active filters, for the Filters button badge. */
  active: number
}

export function sourceOf(card: ConnectorCardModel): ConnectorSourceId {
  return card.residency === 'hosted' ? 'managed' : 'device'
}

export function statusOf(card: ConnectorCardModel): ConnectorGroupId {
  return groupIdOf(card)
}

const STATE_ORDER: Record<ConnectorCardModel['state'], number> = {
  broken: 0,
  expired: 1,
  unknown: 2,
  connecting: 3,
  connected: 4,
  available: 5,
  off: 6
}

function byStateThenName(a: ConnectorCardModel, b: ConnectorCardModel): number {
  return STATE_ORDER[a.state] - STATE_ORDER[b.state] || a.name.localeCompare(b.name)
}

/** Search matches the name, the slug, the description and the category name. */
export function matchesBrowseQuery(card: ConnectorCardModel, query: string, categoryName = ''): boolean {
  const needle = query.trim().toLowerCase()

  if (needle.length === 0) {
    return true
  }

  return [card.name, card.slug, card.description ?? '', categoryName].some(value => value.toLowerCase().includes(needle))
}

function count<T extends string>(ids: readonly T[], values: readonly T[]): Array<{ id: T; count: number }> {
  return ids.map(id => ({ id, count: values.filter(value => value === id).length }))
}

export function browseConnectors(
  cards: readonly ConnectorCardModel[],
  filter: ConnectorsFilter,
  categoryName: (id: ConnectionCategoryKey) => string = id => id
): BrowseModel {
  const picked = new Set(filter.categories ?? [])
  const sources = new Set(filter.sources ?? [])
  const status: BrowseStatus = (BROWSE_STATUSES as readonly string[]).includes(filter.segment) ? filter.segment : 'all'
  const searching = filter.query.trim().length > 0

  const rows = cards.map(card => ({ card, category: browseCategoryOfCard(card), source: sourceOf(card), status: statusOf(card) }))
  const searched = rows.filter(row => matchesBrowseQuery(row.card, filter.query, categoryName(row.category)))

  // Each facet counts what the other filters leave, so its chips show what a click would give. A
  // picked value stays listed at zero: it still filters, so it has to be there to take off.
  const bySource = (row: (typeof rows)[number]) => sources.size === 0 || sources.has(row.source)
  const byStatus = (row: (typeof rows)[number]) => status === 'all' || row.status === status
  const byCategory = (row: (typeof rows)[number]) => picked.size === 0 || picked.has(row.category)

  const facets: BrowseFacets = {
    categories: count(BROWSE_CATEGORY_ORDER, searched.filter(row => bySource(row) && byStatus(row)).map(row => row.category))
      .filter(entry => entry.count > 0 || picked.has(entry.id)),
    sources: count(BROWSE_SOURCES, searched.filter(row => byStatus(row) && byCategory(row)).map(row => row.source)),
    statuses: [
      { id: 'all', count: searched.filter(row => bySource(row) && byCategory(row)).length },
      ...count(
        BROWSE_STATUSES.filter(id => id !== 'all') as Array<Exclude<BrowseStatus, 'all'>>,
        searched.filter(row => bySource(row) && byCategory(row)).map(row => row.status)
      ).filter(entry => entry.count > 0 || entry.id === status)
    ]
  }

  const shown = searched.filter(row => bySource(row) && byStatus(row) && byCategory(row))
  // The plain landing view leads with your apps, lists what's left by category and ends with the
  // turned-off ones. Once any filter or search is on, every match sits in its category, connected
  // ones first.
  const landing = !searching && status === 'all' && picked.size === 0 && sources.size === 0
  // By state, not status: a disabled local server's status is still 'local'.
  const isOff = (row: (typeof rows)[number]) => row.card.state === 'off'
  const sections: BrowseSection[] = []

  if (landing) {
    const yours = shown.filter(row => row.status !== 'available' && !isOff(row)).map(row => row.card)

    if (yours.length > 0) {
      sections.push({ id: 'yours', cards: [...yours].sort(byStateThenName) })
    }
  }

  for (const id of BROWSE_CATEGORY_ORDER) {
    const inCategory = shown.filter(row => row.category === id && (!landing || row.status === 'available'))

    if (inCategory.length > 0) {
      sections.push({ id, cards: inCategory.map(row => row.card).sort(byStateThenName) })
    }
  }

  if (landing) {
    const off = shown.filter(isOff).map(row => row.card)

    if (off.length > 0) {
      sections.push({ id: 'off', cards: off.sort(byStateThenName) })
    }
  }

  return {
    facets,
    sections,
    total: shown.length,
    active: picked.size + sources.size + Number(status !== 'all')
  }
}
