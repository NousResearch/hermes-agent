import { describe, expect, it } from 'vitest'

import { browseConnectors, sourceOf } from './browse'
import { browseCategoryOfCard } from './redesign/taxonomy'
import type { ConnectorCardModel, ConnectorsFilter } from './types'

interface Options {
  connected?: boolean
  description?: string
  local?: boolean
  name?: string
}

function card(slug: string, options: Options = {}): ConnectorCardModel {
  const name = options.name ?? slug
  const description = options.description

  if (options.local) {
    return {
      description,
      inCatalog: false,
      name,
      residency: 'local',
      slug,
      state: 'connected',
      stateWord: 'serverOn',
      ways: { hosted: null, local: { state: 'connected' } }
    }
  }

  const connected = options.connected ?? false
  const state = connected ? 'connected' : 'available'

  return {
    description,
    inCatalog: true,
    name,
    residency: 'hosted',
    slug,
    state,
    stateWord: connected ? 'connected' : 'available',
    ways: { hosted: { accounts: [], connected, retiredAccounts: [], state }, local: null }
  }
}

const filter = (patch: Partial<ConnectorsFilter> = {}): ConnectorsFilter => ({ query: '', segment: 'all', ...patch })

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
    expect(browseCategoryOfCard(card('googlecalendar', { name: 'Google Calendar' }))).toBe('business')
    expect(browseCategoryOfCard(card('twitter', { name: 'X' }))).toBe('social')
    expect(browseCategoryOfCard(card('youtube'))).toBe('social')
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
