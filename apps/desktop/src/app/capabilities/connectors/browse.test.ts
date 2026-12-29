import { describe, expect, it } from 'vitest'

import { browseConnectors, type BrowseModel, sourceOf } from './browse'
import { browseCategoryOfCard } from './redesign/taxonomy'
import type { ConnectorCardModel, ConnectorsFilter } from './types'

interface Options {
  connected?: boolean
  description?: string
  local?: boolean
  name?: string
  /** Turned off: a hosted app that is off for you, or a disabled local server. */
  off?: boolean
}

function card(slug: string, options: Options = {}): ConnectorCardModel {
  const name = options.name ?? slug
  const description = options.description

  if (options.local) {
    const state = options.off ? 'off' : 'connected'

    return {
      description,
      inCatalog: false,
      name,
      residency: 'local',
      slug,
      state,
      stateWord: options.off ? 'serverOff' : 'serverOn',
      ways: { hosted: null, local: { state } }
    }
  }

  const connected = options.connected ?? false
  const state = options.off ? 'off' : connected ? 'connected' : 'available'

  return {
    description,
    inCatalog: true,
    name,
    residency: 'hosted',
    slug,
    state,
    stateWord: options.off ? 'offForYou' : connected ? 'connected' : 'available',
    ways: { hosted: { accounts: [], connected, retiredAccounts: [], state }, local: null }
  }
}

const filter = (patch: Partial<ConnectorsFilter> = {}): ConnectorsFilter => ({ query: '', segment: 'all', ...patch })

const sectionIds = (model: BrowseModel) => model.sections.map(section => section.id)

const slugsIn = (model: BrowseModel, id: string) =>
  model.sections.find(section => section.id === id)?.cards.map(entry => entry.slug)

const CARDS: ConnectorCardModel[] = [
  card('notion', { connected: true, name: 'Notion' }),
  card('quickbooks', { name: 'QuickBooks' }),
  card('hubspot', { name: 'HubSpot' }),
  card('instagram', { name: 'Instagram' }),
  card('twitch', { name: 'Twitch' }),
  card('stripe_mcp', { name: 'Stripe' }),
  card('alltrails', { description: 'AllTrails: find hikes and trails with reviews and ratings.', name: 'Alltrails' }),
  card('my-server', { local: true, name: 'my-server' })
]

describe('classic Connectors page categories', () => {
  it('files business and social apps under their own categories', () => {
    expect(browseCategoryOfCard(card('quickbooks'))).toBe('business')
    expect(browseCategoryOfCard(card('outlook', { name: 'Outlook' }))).toBe('business')
    expect(browseCategoryOfCard(card('twitter', { name: 'X' }))).toBe('social')
    expect(browseCategoryOfCard(card('youtube'))).toBe('social')
  })

  it('files Gmail and Google Calendar under Google, ahead of Business', () => {
    const model = browseConnectors(
      [card('outlook'), card('googlecalendar', { name: 'Google Calendar' }), card('gmail', { name: 'Gmail' })],
      filter()
    )

    expect(sectionIds(model)).toEqual(['google', 'business'])
    expect(slugsIn(model, 'google')).toEqual(['gmail', 'googlecalendar'])
    expect(slugsIn(model, 'business')).toEqual(['outlook'])
  })

  it('places an app outside the taxonomy by the words in its description', () => {
    expect(browseCategoryOfCard(CARDS[6]!)).toBe('travel-fitness')
    expect(browseCategoryOfCard(card('mystery', { description: 'Product analytics: dashboards and experiments.' }))).toBe(
      'data-analytics'
    )
    expect(browseCategoryOfCard(card('blank-server'))).toBe('other')
  })
})

describe('browseConnectors', () => {
  it('leads with your apps, then lists the rest by category in page order', () => {
    const model = browseConnectors(CARDS, filter())

    expect(model.sections.map(section => section.id)).toEqual([
      'yours',
      'business',
      'social',
      'money',
      'travel-fitness'
    ])
    expect(model.sections[0]!.cards.map(entry => entry.slug)).toEqual(['my-server', 'notion'])
    expect(model.sections.find(section => section.id === 'business')!.cards.map(entry => entry.slug)).toEqual([
      'hubspot',
      'quickbooks'
    ])
    expect(model.total).toBe(CARDS.length)
  })

  it('keeps connected apps inside their category once a category is picked', () => {
    const model = browseConnectors(CARDS, filter({ categories: ['work-productivity', 'business'] }))

    expect(model.sections.map(section => section.id)).toEqual(['work-productivity', 'business'])
    expect(model.total).toBe(3)
    expect(model.active).toBe(2)
  })

  it('filters by source and by status', () => {
    expect(browseConnectors(CARDS, filter({ sources: ['device'] })).total).toBe(1)
    expect(browseConnectors(CARDS, filter({ sources: ['managed'] })).total).toBe(CARDS.length - 1)
    expect(sourceOf(CARDS[7]!)).toBe('device')

    const connected = browseConnectors(CARDS, filter({ segment: 'connected' }))

    expect(connected.sections.flatMap(section => section.cards.map(entry => entry.slug))).toEqual(['notion'])
  })

  it('groups a source-only filter by category instead of the landing layout', () => {
    const managed = browseConnectors(CARDS, filter({ sources: ['managed'] }))

    expect(sectionIds(managed)).toEqual(['work-productivity', 'business', 'social', 'money', 'travel-fitness'])
    expect(slugsIn(managed, 'work-productivity')).toEqual(['notion'])
    expect(sectionIds(browseConnectors(CARDS, filter({ sources: ['device'] })))).toEqual(['other'])
  })

  it('keeps turned-off apps out of your connected ones, in their own last section', () => {
    const cards = [...CARDS, card('linear', { off: true }), card('old-server', { local: true, off: true })]
    const landing = browseConnectors(cards, filter())

    expect(slugsIn(landing, 'yours')).toEqual(['my-server', 'notion'])
    expect(sectionIds(landing).at(-1)).toBe('off')
    expect(slugsIn(landing, 'off')).toEqual(['linear', 'old-server'])
    expect(landing.sections.flatMap(section => section.cards)).toHaveLength(cards.length)

    // Under a filter they sit in their category, after the apps that are on.
    const work = browseConnectors(cards, filter({ categories: ['work-productivity'] }))

    expect(sectionIds(work)).toEqual(['work-productivity'])
    expect(slugsIn(work, 'work-productivity')).toEqual(['notion', 'linear'])
  })

  it('keeps picked categories and the picked status listed when nothing matches them', () => {
    const picked = browseConnectors(CARDS, filter({ categories: ['money'], query: 'hikes', segment: 'connected' }))

    expect(picked.total).toBe(0)
    expect(picked.facets.categories).toEqual([{ count: 0, id: 'money' }])
    expect(picked.facets.statuses).toEqual([
      { count: 0, id: 'all' },
      { count: 0, id: 'connected' }
    ])
  })

  it('applies a changed search on top of the picked filters', () => {
    const picks = { categories: ['business'], sources: ['managed'] } as const
    const first = browseConnectors(CARDS, filter({ ...picks, query: 'quick' }))
    const second = browseConnectors(CARDS, filter({ ...picks, query: 'insta' }))
    const cleared = browseConnectors(CARDS, filter(picks))

    expect(slugsIn(first, 'business')).toEqual(['quickbooks'])

    // Instagram matches the words but not the picked category, which stays listed so it can be dropped.
    expect(second.sections).toEqual([])
    expect(second.facets.categories).toEqual([
      { count: 0, id: 'business' },
      { count: 1, id: 'social' }
    ])
    expect(second.active).toBe(2)

    expect(slugsIn(cleared, 'business')).toEqual(['hubspot', 'quickbooks'])
  })

  it('counts each facet from what the other filters leave', () => {
    const model = browseConnectors(CARDS, filter({ categories: ['business'] }))
    const categories = Object.fromEntries(model.facets.categories.map(entry => [entry.id, entry.count]))
    const statuses = Object.fromEntries(model.facets.statuses.map(entry => [entry.id, entry.count]))

    // Picking Business leaves every category chip countable, so a second pick shows its real size.
    expect(categories).toMatchObject({ business: 2, social: 2, 'travel-fitness': 1 })
    // Status counts follow the category pick.
    expect(statuses).toEqual({ all: 2, available: 2 })
  })

  it('searches names, descriptions and category names', () => {
    expect(browseConnectors(CARDS, filter({ query: 'hikes' })).total).toBe(1)
    expect(
      browseConnectors(CARDS, filter({ query: 'social' }), id => (id === 'social' ? 'Social media' : id)).total
    ).toBe(2)
  })
})
