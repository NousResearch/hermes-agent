import { describe, expect, it } from 'vitest'

import type { ConnectorAuthType, ConnectorCardModel } from '../types'

import {
  type ConnectionCardSection,
  EMPTY_CONNECTIONS_FILTER,
  groupCardsBySubgroup,
  groupCardsForCategory,
  groupCardsForMainPage
} from './filter-logic'
import {
  ADVANCED_CATEGORY_ORDER,
  cardCtaKind,
  categoryOfCard,
  categoryPreviewLimit,
  CONNECTION_TAXONOMY,
  CONNECTION_TAXONOMY_APPS,
  type ConnectionCategoryId,
  type ConnectionTaxonomyApp,
  isConnectedCard,
  SIMPLE_CATEGORY_ORDER,
  suggestedCardsForMode,
  taxonomyAppForCard
} from './taxonomy'

interface CardOptions {
  authType?: ConnectorAuthType
  bundledAuthType?: ConnectorAuthType
  connected?: boolean
  installed?: boolean
  local?: boolean
  name?: string
}

function card(slug: string, options: CardOptions = {}): ConnectorCardModel {
  const name = options.name ?? slug

  if (options.local) {
    return {
      inCatalog: false,
      name,
      residency: 'local',
      slug,
      state: 'connected',
      stateWord: 'serverOn',
      ways: {
        hosted: null,
        local: {
          authType: options.authType,
          state: 'connected'
        }
      }
    }
  }

  const connected = options.connected ?? false
  const state = connected ? 'connected' : 'available'

  return {
    inCatalog: true,
    name,
    residency: 'hosted',
    slug,
    state,
    stateWord: connected ? 'connected' : 'available',
    ways: {
      hosted: {
        accounts: [],
        connected,
        retiredAccounts: [],
        state
      },
      local: null
    }
  }
}

function taxonomyCard(entry: ConnectionTaxonomyApp, options: CardOptions = {}): ConnectorCardModel {
  return card(entry.slug, { name: entry.name, ...options })
}

function allCards(connectedSlugs: readonly string[] = []): ConnectorCardModel[] {
  return CONNECTION_TAXONOMY_APPS.map(entry =>
    taxonomyCard(entry, { connected: connectedSlugs.includes(entry.slug) })
  )
}

const appsIn = (category: ConnectionTaxonomyApp['category']) =>
  CONNECTION_TAXONOMY_APPS.filter(entry => entry.category === category).length

const section = (sections: readonly ConnectionCardSection[], id: string) =>
  sections.find(candidate => candidate.id === id)

describe('connection taxonomy', () => {
  it('gives every category a place in both interface orders, so none drops off the page', () => {
    const categories = CONNECTION_TAXONOMY.map(category => category.id).sort()

    expect([...SIMPLE_CATEGORY_ORDER].sort()).toEqual(categories)
    expect([...ADVANCED_CATEGORY_ORDER].sort()).toEqual(categories)
  })

  it('leads both orders with Google and reads Business after Work and Social after Design', () => {
    for (const order of [SIMPLE_CATEGORY_ORDER, ADVANCED_CATEGORY_ORDER]) {
      const after = (category: ConnectionCategoryId) => order[order.findIndex(id => id === category) + 1]

      expect(order[0]).toBe('google')
      expect(after('work-productivity')).toBe('business')
      expect(after('design-content')).toBe('social')
    }
  })

  it('maps every app once, so an earlier category never shadows a later entry', () => {
    for (const entry of CONNECTION_TAXONOMY_APPS) {
      for (const value of [entry.slug, entry.name, ...entry.aliases]) {
        expect(taxonomyAppForCard(card(value))).toBe(entry)
      }
    }
  })

  it('matches normalized slugs, aliases and display names', () => {
    expect(taxonomyAppForCard(card('stripe_mcp', { name: 'Stripe' }))).toMatchObject({
      category: 'money',
      name: 'Stripe',
      subgroup: 'payments-commerce'
    })
    expect(taxonomyAppForCard(card('hugging_face', { name: 'Hugging Face' }))).toMatchObject({
      category: 'engineering',
      name: 'Hugging Face',
      subgroup: 'automation-ai-apis'
    })
    expect(taxonomyAppForCard(card('unrecognised', { name: 'monday.com' }))).toMatchObject({
      category: 'work-productivity',
      name: 'monday.com',
      subgroup: 'projects-tasks'
    })
    expect(taxonomyAppForCard(card('atlassian'))).toMatchObject({ name: 'Jira', subgroup: 'projects-tasks' })
    expect(taxonomyAppForCard(card('wordpress', { name: 'WordPress.com' }))).toMatchObject({
      category: 'design-content',
      subgroup: 'websites-assets'
    })
  })

  it('falls back to "other" for an unmapped local server', () => {
    const custom = card('my-private-server', { local: true, name: 'My Private Server' })

    expect(taxonomyAppForCard(custom)).toBeUndefined()
    expect(categoryOfCard(custom)).toBe('other')
  })
})

describe('connection call to action', () => {
  it('treats a connected hosted account or an installed local server as connected', () => {
    expect(isConnectedCard(card('notion', { connected: true }))).toBe(true)
    expect(isConnectedCard(card('notion', { installed: true, local: true }))).toBe(true)
    expect(isConnectedCard(card('notion'))).toBe(false)
    expect(cardCtaKind(card('notion', { connected: true }))).toBe('manage')
    expect(cardCtaKind(card('notion', { installed: true, local: true }))).toBe('manage')
  })

  it('adds apps that need no sign-in and connects the rest', () => {
    expect(cardCtaKind(card('notion'))).toBe('connect')
    expect(cardCtaKind(card('kiwi'))).toBe('add')
    expect(cardCtaKind(card('trivago'))).toBe('add')
  })
})

describe('suggested cards', () => {
  it('drops a connected suggestion without replacing it', () => {
    expect(suggestedCardsForMode(allCards(['notion']), 'simple').map(entry => entry.slug)).toEqual([
      'canva',
      'higgsfield',
      'slack'
    ])
    expect(suggestedCardsForMode(allCards(['cloudflare', 'vercel']), 'advanced').map(entry => entry.slug)).toEqual([
      'supabase',
      'notion'
    ])
  })

  it('returns nothing when none of the suggested apps are present', () => {
    expect(suggestedCardsForMode([card('stripe'), card('kiwi')], 'simple')).toEqual([])
  })
})

describe('main page grouping', () => {
  it('puts Connected first, then Google, then Suggested, then capped category previews', () => {
    const sections = groupCardsForMainPage(
      allCards(['notion', 'linear', 'cloudflare']),
      'simple',
      EMPTY_CONNECTIONS_FILTER
    )

    expect(sections.map(entry => entry.id)).toEqual([
      'connected',
      'google',
      'suggested',
      'model-providers',
      'work-productivity',
      'business',
      'design-content',
      'social',
      'money',
      'customers-growth',
      'data-analytics',
      'engineering',
      'travel-fitness',
      'reference'
    ])
    expect(section(sections, 'connected')?.cards.map(entry => entry.slug)).toEqual([
      'notion',
      'linear',
      'cloudflare'
    ])
    expect(section(sections, 'connected')?.totalCount).toBe(3)
    expect(section(sections, 'suggested')?.cards.map(entry => entry.slug)).toEqual([
      'canva',
      'higgsfield',
      'slack'
    ])
  })

  it('files Gmail and Google Calendar under Google, never Business, in both modes', () => {
    const cards = [card('outlook'), card('googlecalendar', { name: 'Google Calendar' }), card('gmail')]

    for (const mode of ['simple', 'advanced'] as const) {
      const sections = groupCardsForMainPage(cards, mode, EMPTY_CONNECTIONS_FILTER)

      expect(sections.map(entry => entry.id)).toEqual(['google', 'business'])
      expect(section(sections, 'google')?.cards.map(entry => entry.slug)).toEqual(['gmail', 'googlecalendar'])
      expect(section(sections, 'business')?.cards.map(entry => entry.slug)).toEqual(['outlook'])
    }
  })

  it('caps previews, omits already-shown cards and keeps the full total count', () => {
    const sections = groupCardsForMainPage(
      allCards(['notion', 'linear', 'cloudflare']),
      'simple',
      EMPTY_CONNECTIONS_FILTER
    )

    for (const category of ['work-productivity', 'design-content', 'engineering', 'money'] as const) {
      const preview = section(sections, category)

      expect(preview?.cards).toHaveLength(categoryPreviewLimit(category))
      expect(preview?.totalCount).toBe(appsIn(category))
      expect(preview!.totalCount).toBeGreaterThan(preview!.cards.length)
    }

    // Notion and Linear sit in Connected and Slack in Suggested, so the preview starts below them.
    const work = section(sections, 'work-productivity')?.cards.map(entry => entry.slug)
    expect(work).not.toContain('notion')
    expect(work).not.toContain('linear')
    expect(work).not.toContain('slack')
  })

  it('shows every card only once across Connected, Suggested and category previews', () => {
    const sections = groupCardsForMainPage(
      allCards(['notion', 'linear', 'cloudflare']),
      'simple',
      EMPTY_CONNECTIONS_FILTER
    )
    const slugs = sections.flatMap(entry => entry.cards.map(current => current.slug))

    expect(new Set(slugs).size).toBe(slugs.length)
  })

  it('uses the Advanced category order and Advanced suggestions', () => {
    const sections = groupCardsForMainPage(allCards(['cloudflare']), 'advanced', EMPTY_CONNECTIONS_FILTER)

    expect(section(sections, 'suggested')?.cards.map(entry => entry.slug)).toEqual([
      'vercel',
      'supabase',
      'notion'
    ])
    expect(sections.map(entry => entry.id)).toEqual([
      'connected',
      'google',
      'suggested',
      ...ADVANCED_CATEGORY_ORDER.filter(category => category !== 'google')
    ])
  })

  it('drops Suggested and preview caps when filtering', () => {
    const sections = groupCardsForMainPage(allCards(['notion']), 'simple', {
      ...EMPTY_CONNECTIONS_FILTER,
      query: 'slack'
    })

    expect(sections.map(entry => entry.id)).toEqual(['work-productivity'])
    expect(section(sections, 'work-productivity')?.cards.map(entry => entry.slug)).toEqual(['slack'])
    expect(section(sections, 'work-productivity')?.totalCount).toBe(1)
    expect(section(sections, 'suggested')).toBeUndefined()
    expect(section(sections, 'connected')).toBeUndefined()
  })

  it('groups a filtered page by category without a preview cap', () => {
    const sections = groupCardsForMainPage(allCards(['notion', 'linear', 'cloudflare']), 'simple', {
      ...EMPTY_CONNECTIONS_FILTER,
      status: 'connected'
    })

    expect(sections.map(entry => entry.id)).toEqual(['work-productivity', 'engineering'])
    expect(section(sections, 'work-productivity')?.cards.map(entry => entry.slug)).toEqual(['notion', 'linear'])
    expect(section(sections, 'engineering')?.cards.map(entry => entry.slug)).toEqual(['cloudflare'])
    expect(section(sections, 'suggested')).toBeUndefined()
  })

  it('combines categories and status with AND', () => {
    const sections = groupCardsForMainPage(allCards(['stripe']), 'simple', {
      ...EMPTY_CONNECTIONS_FILTER,
      categories: ['money', 'engineering'],
      status: 'not_connected'
    })

    expect(sections.map(entry => entry.id)).toEqual(['money', 'engineering'])
    expect(section(sections, 'money')?.cards).toHaveLength(appsIn('money') - 1)
    expect(section(sections, 'engineering')?.cards).toHaveLength(appsIn('engineering'))
    expect(section(sections, 'money')?.cards.some(entry => entry.slug === 'stripe')).toBe(false)
  })

  it('keeps a category searchable when every app is already connected or suggested', () => {
    const connectedOnly = [card('notion', { connected: true }), card('linear', { connected: true })]
    const sections = groupCardsForMainPage(connectedOnly, 'simple', EMPTY_CONNECTIONS_FILTER)
    const work = section(sections, 'work-productivity')

    expect(work?.cards).toEqual([])
    expect(work?.totalCount).toBe(2)
    expect(work?.kind).toBe('category')

    const suggestedOnly = [card('notion'), card('figma')]
    const suggestedSections = groupCardsForMainPage(suggestedOnly, 'simple', EMPTY_CONNECTIONS_FILTER)

    expect(section(suggestedSections, 'suggested')?.cards.map(entry => entry.slug)).toEqual(['notion'])
    expect(section(suggestedSections, 'work-productivity')?.cards).toEqual([])
    expect(section(suggestedSections, 'work-productivity')?.totalCount).toBe(1)

    const searched = groupCardsForMainPage(connectedOnly, 'simple', {
      ...EMPTY_CONNECTIONS_FILTER,
      query: 'linear'
    })

    expect(section(searched, 'work-productivity')?.cards.map(entry => entry.slug)).toEqual(['linear'])
  })

  it('places unmapped unconnected connectors in an Other section', () => {
    const custom = card('my-private-server', { name: 'My Private Server' })
    const sections = groupCardsForMainPage([card('stripe'), custom], 'simple', EMPTY_CONNECTIONS_FILTER)

    expect(isConnectedCard(custom)).toBe(false)
    expect(sections.map(entry => entry.id)).toEqual(['money', 'other'])
    expect(section(sections, 'other')?.cards).toEqual([custom])
    expect(section(sections, 'other')?.totalCount).toBe(1)
  })
})

describe('subgroup page grouping', () => {
  it('sorts every subgroup by static connectionRank', () => {
    const shuffled = [card('fireflies'), card('notion'), card('slack'), card('linear')]
    const groups = groupCardsBySubgroup(shuffled, 'work-productivity', EMPTY_CONNECTIONS_FILTER)

    expect(groups.map(group => group.id)).toEqual([
      'docs-files',
      'communication',
      'projects-tasks',
      'meetings-scheduling'
    ])
    expect(groups.flatMap(group => group.cards.map(entry => entry.slug))).toEqual([
      'notion',
      'slack',
      'linear',
      'fireflies'
    ])
  })

  it('applies the filter before grouping', () => {
    const groups = groupCardsBySubgroup(allCards(['slack']), 'work-productivity', {
      ...EMPTY_CONNECTIONS_FILTER,
      query: 'slack'
    })

    expect(groups.map(group => group.id)).toEqual(['communication'])
    expect(groups[0]?.cards.map(entry => entry.slug)).toEqual(['slack'])
  })

  it('returns nothing when the filter excludes every card in the category', () => {
    const groups = groupCardsBySubgroup(allCards(), 'work-productivity', {
      ...EMPTY_CONNECTIONS_FILTER,
      query: 'stripe'
    })

    expect(groups).toEqual([])
  })
})

describe('category page grouping', () => {
  it('returns every category card in subgroup and rank order', () => {
    const page = groupCardsForCategory(allCards(), 'work-productivity', EMPTY_CONNECTIONS_FILTER)

    expect(page.totalCount).toBe(appsIn('work-productivity'))
    expect(page.cards).toHaveLength(page.totalCount)
    expect(page.cards[0]?.slug).toBe('notion')
    expect(page.cards.at(-1)?.slug).toBe('fireflies')
  })

  it('applies the filter without a preview cap', () => {
    const page = groupCardsForCategory(allCards(), 'work-productivity', {
      ...EMPTY_CONNECTIONS_FILTER,
      query: 'slack'
    })

    expect(page.cards.map(entry => entry.slug)).toEqual(['slack'])
    expect(page.totalCount).toBe(1)
  })

  it('supports the Other category', () => {
    const custom = card('my-private-server', { local: true, name: 'My Private Server' })
    const page = groupCardsForCategory([custom], 'other', EMPTY_CONNECTIONS_FILTER)

    expect(page.id).toBe('other')
    expect(page.cards).toEqual([custom])
    expect(page.totalCount).toBe(1)
  })
})
