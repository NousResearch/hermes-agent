import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { CatalogEntry } from './catalog-data'
import { CatalogDiscovery } from './catalog-discovery'

const entry = (name: string, category: string, source = 'community') =>
  ({
    id: name,
    name,
    source,
    category,
    categoryLabel: category,
    tags: [],
    search: name,
    stars: 1,
    imageUrl: null
  }) as unknown as CatalogEntry

const sections = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-catalog-section]')]
    .map(node => node.getAttribute('data-catalog-section'))
    .filter(id => id !== 'developer')

const renderDiscovery = (entries: CatalogEntry[], byCategory: boolean) =>
  render(
    <CatalogDiscovery
      byCategory={byCategory}
      card={item => <article key={item.id}>{item.name}</article>}
      entries={entries}
      kind="plugins"
      narrowed={byCategory}
      onCategory={() => {}}
    />
  ).container

describe('multi-category discovery', () => {
  const picked = [
    entry('m1', 'memory'),
    entry('t1', 'tools'),
    entry('o1', 'tools', 'official'),
    entry('o2', 'memory', 'official')
  ]

  it('gives every picked category its own shelf, small ones included, with no tier shelves', () => {
    expect(sections(renderDiscovery(picked, true)).sort()).toEqual(['memory', 'tools'])
  })

  it('keeps the default page folding small categories and splitting tiers', () => {
    // One official becomes the hero pick; the other keeps the Official shelf.
    expect(sections(renderDiscovery(picked, false))).toEqual(['featured', 'official', 'more'])
  })
})

describe('featured slider', () => {
  const curated = (name: string, featured: number) =>
    ({ ...entry(name, 'tools', 'official'), featured, imageUrl: 'x.png' }) as CatalogEntry

  it('shows one hero bare, and several as a slider with a dot per pick', () => {
    const one = renderDiscovery([curated('a', 1), entry('b', 'tools')], false)
    expect(one.querySelector('[aria-roledescription=carousel]')).toBeNull()

    const many = renderDiscovery([curated('a', 1), curated('b', 2), curated('c', 3)], false)
    expect(many.querySelectorAll('[aria-roledescription=slide]')).toHaveLength(3)
    expect(many.querySelectorAll('.catalog-featured-dot')).toHaveLength(3)
    expect(many.querySelectorAll('[aria-roledescription=slide]:not([inert])')).toHaveLength(1)
  })
})

describe('provider shelf paging', () => {
  const team = 'plugin.abc.team'
  const rows = [entry('t1', 'tools', team), entry('t2', 'tools', team), entry('p1', 'tools')].map((item, index) => ({
    ...item,
    ...(index < 2 ? { provider: { id: 'team', plugin_id: 'cw', label: 'Team skills', actions: [] } } : {})
  })) as CatalogEntry[]

  const renderShelf = (
    more: { sources: string[]; pending: string[]; onMore: (sources: string[]) => void } | undefined
  ) =>
    render(
      <CatalogDiscovery
        card={item => <article key={item.id}>{item.name}</article>}
        entries={rows}
        kind="skills"
        onCategory={() => {}}
        sourceMore={more}
        sources={{ [team]: 'Team skills' }}
      />
    ).container

  it('puts the provider load-more under its own shelf and nowhere else', () => {
    const asked: string[][] = []
    const container = renderShelf({
      sources: [team],
      pending: [],
      onMore: sources => {
        asked.push(sources)
      }
    })
    const shelf = container.querySelector(`[data-catalog-section="${team}"]`)!
    const button = shelf.querySelector('button.mt-4') as HTMLButtonElement
    expect(button.textContent).toBe('Load more Team skills')
    expect(button.disabled).toBe(false)
    button.click()
    // The shelf's button names only its own source.
    expect(asked).toEqual([[team]])
    expect(
      [...container.querySelectorAll('button')].filter(node => node.textContent === 'Load more Team skills')
    ).toHaveLength(1)
  })

  it('disables the shelf button while the next page is loading', () => {
    const container = renderShelf({ sources: [team], pending: [team], onMore: () => {} })
    const button = container.querySelector(`[data-catalog-section="${team}"] button.mt-4`) as HTMLButtonElement
    expect(button.disabled).toBe(true)
  })

  it('shows no load-more on a shelf whose source has no further page', () => {
    const exhausted = renderShelf({ sources: ['plugin.other.team'], pending: [], onMore: () => {} })
    expect([...exhausted.querySelectorAll('button')].some(node => node.textContent?.startsWith('Load more'))).toBe(
      false
    )
    const none = renderShelf(undefined)
    expect([...none.querySelectorAll('button')].some(node => node.textContent?.startsWith('Load more'))).toBe(false)
  })
})

describe('provider shelf expansion', () => {
  const team = 'plugin.abc.team'
  const other = 'plugin.abc.other'
  const provided = (source: string, label: string, count: number, offset = 0) =>
    Array.from({ length: count }, (_, i) => ({
      ...entry(`${source.slice(-5)}-${String(offset + i).padStart(2, '0')}`, 'tools', source),
      provider: { id: source.slice(-5), plugin_id: 'cw', label, actions: [] }
    })) as unknown as CatalogEntry[]

  const labels = { [team]: 'Team skills', [other]: 'Other skills' }
  const view = (
    entries: CatalogEntry[],
    more: { sources: string[]; pending: string[]; onMore: (sources: string[]) => void }
  ) => (
    <CatalogDiscovery
      card={item => <article key={item.id}>{item.name}</article>}
      entries={entries}
      kind="skills"
      onCategory={() => {}}
      sourceMore={more}
      sources={labels}
    />
  )

  const shown = (container: HTMLElement, source: string) =>
    container.querySelectorAll(`[data-catalog-section="${source}"] article`).length

  it('reveals the next page on the shelf whose Load more was used, leaving other shelves capped', () => {
    const asked: string[][] = []
    const more = {
      sources: [team, other],
      pending: [],
      onMore: (sources: string[]) => {
        asked.push(sources)
      }
    }
    const firstPages = [...provided(team, 'Team skills', 20), ...provided(other, 'Other skills', 20)]
    const { container, rerender } = render(view(firstPages, more))

    expect(shown(container, team)).toBe(12)
    expect(shown(container, other)).toBe(12)

    const button = [...container.querySelectorAll('button')].find(node => node.textContent === 'Load more Team skills')!
    fireEvent.click(button)
    expect(asked).toEqual([[team]])

    // The team source's second page arrives; it has no further page.
    rerender(view([...firstPages, ...provided(team, 'Team skills', 5, 20)], { ...more, sources: [other] }))

    expect(shown(container, team)).toBe(25)
    expect(container.querySelector(`[data-catalog-section="${team}"]`)!.textContent).toContain('.team-24')
    expect(shown(container, other)).toBe(12)
  })
})

describe('Show more', () => {
  // The only way past a shelf's first rows. As muted inline text with no box (the `text` variant) it
  // read as a caption on the page background and went unnoticed; it is a soft-fill button now.
  it('reads as a button, not muted inline text', () => {
    const official = Array.from({ length: 60 }, (_, i) => entry(`p${i}`, 'tools', 'official'))

    renderDiscovery(official, false)

    const more = screen.getByRole('button', { name: 'Show more' })

    expect(more.getAttribute('data-variant')).toBe('secondary')
  })
})
