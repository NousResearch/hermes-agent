import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { $shellChoice } from '@/store/shell-variant'

import { PageSearchShell } from '../../page-search-shell'

import { CatalogBrowser } from './catalog-browser'
import { type CatalogEntry, type CatalogKind, parseCatalog } from './catalog-data'
import { $catalogCardView } from './store'

beforeEach(() => {
  $shellChoice.set(false)
  $catalogCardView.set(true)
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  $shellChoice.set(null)
  $catalogCardView.set(true)
})

function setup(kind: CatalogKind, agentLayout = false, portal = false, rows?: CatalogEntry[], locale: 'en' | 'ru' = 'en') {
  const entries =
    rows ??
    parseCatalog(
      kind,
      ['alpha', 'beta'].map(name => ({
        name,
        identifier: `official/${name}`,
        installIdentifier: `official/${name}`,
        source: 'official',
        tier: 'official',
        category: name === 'alpha' ? 'memory' : 'voice',
        description: `${name} workflow`,
        tags: [`${name}-tag`],
        repo: `https://github.com/example/${name}`,
        sourceUrl: `https://github.com/example/${name}`,
        docsUrl: `https://example.com/${name}`
      }))
    )

  queryClient.setQueryData(['public-catalog', kind], entries)
  const onInstall = vi.fn()

  function Harness() {
    const [query, setQuery] = useState('')
    const [drilldown, setDrilldown] = useState(false)

    return (
      <QueryClientProvider client={queryClient}>
        <PageSearchShell
          hideHeader={drilldown}
          onSearchChange={portal ? undefined : setQuery}
          pageTitle={portal ? 'Plugins & skills' : undefined}
          searchHidden={portal}
          searchPlaceholder={portal ? undefined : 'Search catalog'}
          searchValue={portal ? undefined : query}
          secondaryAction={portal ? <span /> : undefined}
        >
          <CatalogBrowser
            agentLayout={agentLayout}
            drilldownActive={drilldown}
            isInstalled={entry => entry.name === 'beta'}
            kind={kind}
            onDrilldownChange={setDrilldown}
            onInstall={onInstall}
            onQueryChange={setQuery}
            query={query}
          />
        </PageSearchShell>
      </QueryClientProvider>
    )
  }

  return {
    entries,
    onInstall,
    ...render(
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale={locale}><Harness /></I18nProvider>
      </MemoryRouter>
    )
  }
}

const card = (name: string) =>
  screen.getAllByRole('article').find(article => within(article).queryByRole('button', { name }))!

describe.each(['skills', 'plugins'] as const)('%s catalog layouts', kind => {
  it('defaults to cards, with installed entries marked added', () => {
    const { container } = setup(kind)

    expect(screen.getAllByRole('article')).toHaveLength(2)
    expect(container.querySelector('[data-catalog-list]')).toBeNull()
    expect(screen.getByRole('button', { name: 'List view' })).toBeTruthy()
    expect(within(card('beta')).getByRole<HTMLButtonElement>('button', { name: 'Added beta' }).disabled).toBe(true)
  })

  it('installs from the card + without opening its details', () => {
    const { entries, onInstall } = setup(kind)

    fireEvent.click(within(card('alpha')).getByRole('button', { name: 'Install alpha' }))

    expect(onInstall).toHaveBeenCalledExactlyOnceWith(entries[0])
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('opens the shared detail dialog with source links and the same install target', async () => {
    const { entries, onInstall } = setup(kind)
    fireEvent.click(screen.getByRole('button', { name: 'alpha' }))
    const dialog = screen.getByRole('dialog', { name: 'alpha' })

    expect(within(dialog).getByRole('link', { name: 'Repository' }).getAttribute('href')).toBe(entries[0].sourceUrl)
    expect(within(dialog).getByRole('link', { name: 'Documentation' }).getAttribute('href')).toBe(entries[0].docsUrl)
    fireEvent.click(within(dialog).getByRole('button', { name: 'Install alpha' }))
    expect(onInstall).toHaveBeenCalledExactlyOnceWith(entries[0])

    if (kind === 'plugins') {
      // Release the inspector before the existing plugin installation dialog opens.
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    } else {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }))
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    }
  })

  it('preserves the parent search and filter when switching to list and back', async () => {
    const { container } = setup(kind)
    const search = screen.getByRole<HTMLInputElement>('textbox', { name: 'Search catalog' })
    fireEvent.change(search, { target: { value: 'workflow' } })
    fireEvent.click(screen.getByRole('button', { name: /^Memory/, pressed: false }))
    await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))

    fireEvent.click(screen.getByRole('button', { name: 'List view' }))

    expect(container.querySelector(`[data-catalog-list="${kind}"]`)).not.toBeNull()
    expect(screen.queryByRole('article')).toBeNull()
    expect(screen.getByRole('heading', { name: 'alpha' })).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'beta' })).toBeNull()
    expect(screen.getByRole('button', { name: /^Memory/, pressed: true })).toBeTruthy()
    expect(screen.getByRole('textbox', { name: 'Search catalog' })).toBe(search)
    expect(search.value).toBe('workflow')

    fireEvent.click(screen.getByRole('button', { name: 'Card view' }))
    expect(screen.getAllByRole('article')).toHaveLength(1)
    expect(screen.getByRole('button', { name: /^Memory/, pressed: true })).toBeTruthy()
    expect(screen.queryByRole('dialog')).toBeNull()
  })
})

describe.each(['skills', 'plugins'] as const)('%s catalog on the redesigned page', kind => {
  it('stays on cards with no view toggle when the saved preference is list', () => {
    $shellChoice.set(true)
    $catalogCardView.set(false)

    const { container } = setup(kind, false, true)

    expect(screen.getAllByRole('article')).toHaveLength(2)
    expect(container.querySelector(`[data-catalog-list="${kind}"]`)).toBeNull()
    expect(screen.queryByRole('button', { name: 'List view' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Card view' })).toBeNull()
    // The stored classic choice is left for the classic shell, not rewritten by the redesign.
    expect($catalogCardView.get()).toBe(false)
  })

  it('keeps row 1 empty and puts the tab tools in the second row', () => {
    $shellChoice.set(true)

    setup(kind, false, true)

    const row = document.querySelector<HTMLElement>('[data-slot="page-sticky-row"]')!
    const tools = document.querySelector<HTMLElement>('[data-slot="page-sticky-row-secondary"]')!
    expect(row.querySelector('.portal-page-sticky-controls')?.textContent).toBe('')
    expect(within(tools).getByRole('textbox', { name: /^Search / })).toBeTruthy()
    expect(within(row).queryByRole('button', { name: /view$/ })).toBeNull()
  })
})

it('shares the saved layout choice when moving between Skills and Plugins', () => {
  setup('skills')
  fireEvent.click(screen.getByRole('button', { name: 'List view' }))
  expect($catalogCardView.get()).toBe(false)
  cleanup()

  const { container } = setup('plugins')
  expect(container.querySelector('[data-catalog-list="plugins"]')).not.toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Card view' }))
  expect($catalogCardView.get()).toBe(true)
})

it('searches localized plugin categories and installs the original catalog entry', async () => {
  const { entries, onInstall } = setup('plugins', false, false, undefined, 'ru')
  fireEvent.change(screen.getByRole('textbox', { name: 'Search catalog' }), { target: { value: 'память' } })
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))
  fireEvent.click(within(card('alpha')).getByRole('button', { name: 'Добавить alpha' }))
  expect(onInstall).toHaveBeenCalledExactlyOnceWith(entries[0])
})

const community = (rows: [name: string, category: string][]) =>
  parseCatalog(
    'skills',
    rows.map(([name, category]) => ({
      name,
      identifier: `community/${name}`,
      source: 'community',
      category,
      description: `${name} workflow`,
      tags: []
    }))
  )

const memoryShelf = () => community(Array.from({ length: 13 }, (_, index) => [`memory-${index}`, 'memory'] as [string, string]))
const mixedShelves = () => [
  ...memoryShelf(),
  ...community(Array.from({ length: 3 }, (_, index) => [`tool-${index}`, 'tools'] as [string, string])),
  ...community(Array.from({ length: 3 }, (_, index) => [`web-${index}`, 'web'] as [string, string]))
]

const ecommerceShelf = () => [
  ...community(Array.from({ length: 14 }, (_, index) => [`shop-${index}`, 'ecommerce'] as [string, string])),
  ...community(Array.from({ length: 7 }, (_, index) => [`commerce-${index}`, 'e-commerce'] as [string, string])),
  ...community(Array.from({ length: 2 }, (_, index) => [`tool-${index}`, 'tools'] as [string, string]))
]

const labeledCommunity = (rows: [name: string, category: string, categoryLabel: string][]) =>
  parseCatalog(
    'skills',
    rows.map(([name, category, categoryLabel]) => ({
      name,
      identifier: `community/${name}`,
      source: 'community',
      category,
      categoryLabel,
      description: `${name} workflow`,
      tags: []
    }))
  )

const aiAgentsShelf = () => [
  ...labeledCommunity(
    Array.from(
      { length: 14 },
      (_, index) => [`auto-${index}`, 'autonomous-ai-agents', 'AI Agents'] as [string, string, string]
    )
  ),
  ...labeledCommunity(
    Array.from({ length: 7 }, (_, index) => [`agent-${index}`, 'ai-agents', 'ai-agents'] as [string, string, string])
  ),
  ...community(Array.from({ length: 2 }, (_, index) => [`tool-${index}`, 'tools'] as [string, string]))
]

const breadcrumb = () => screen.queryByRole('navigation', { name: 'Hermes Market' })

async function drillIntoMemory() {
  fireEvent.click(screen.getByRole('button', { name: 'See all' }))

  const trail = breadcrumb()!

  expect(within(trail).getByRole('button', { name: 'Hermes Market' })).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'Memory', level: 1 })).toBeTruthy()
  // The shell gives up its own title for the category page (no duplicate Hermes Market header).
  expect(screen.queryByRole('heading', { name: 'Plugins & skills' })).toBeNull()
  await waitFor(() => expect(screen.getAllByRole('article').length).toBeGreaterThan(0))

  return trail
}

// The issue's whole path: a shelf overflows into "See all", the category's own page opens, and Back
// puts the caller under the same shelf at the same offset instead of at a filtered top.
it('drills a shelf into its category and Back restores the exact scroll offset', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, memoryShelf())

  const page = container.querySelector<HTMLElement>('.page-scroll')!
  page.scrollTop = 640
  const trail = await drillIntoMemory()

  // The category page opens at its own head, so its trail is visible; the old offset is kept for it.
  expect(page.scrollTop).toBe(0)
  expect(container.querySelector('.catalog-grid')).not.toBeNull()
  expect(container.querySelector('.masonry')).toBeNull()
  expect(screen.getAllByRole('article')).toHaveLength(13)

  fireEvent.click(within(trail).getByRole('button', { name: 'Hermes Market' }))

  await waitFor(() => expect(screen.getByRole('button', { name: 'See all' })).toBeTruthy())
  expect(breadcrumb()).toBeNull()
  await waitFor(() => expect(page.scrollTop).toBe(640))
})

it('Back restores the query, the rank and the scroll offset after searching and sorting inside', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, memoryShelf())

  const page = container.querySelector<HTMLElement>('.page-scroll')!
  page.scrollTop = 500
  const trail = await drillIntoMemory()

  fireEvent.change(screen.getByRole<HTMLInputElement>('textbox', { name: /^Search / }), {
    target: { value: 'memory-10' }
  })
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))

  fireEvent.pointerDown(screen.getByRole('button', { name: 'Sort by' }), { button: 0, pointerType: 'mouse' })
  fireEvent.click(await screen.findByRole('menuitemradio', { name: 'Name' }))
  await waitFor(() => expect(screen.queryByRole('menuitemradio', { name: 'Name' })).toBeNull())

  fireEvent.click(within(trail).getByRole('button', { name: 'Hermes Market' }))

  await waitFor(() => expect(screen.getByRole('button', { name: 'See all' })).toBeTruthy())
  expect(screen.getByRole<HTMLInputElement>('textbox', { name: /^Search / }).value).toBe('')
  // The discovery packs 12 of the 13 into its shelf and keeps the last behind See all.
  expect(screen.getAllByRole('article')).toHaveLength(12)
  await waitFor(() => expect(page.scrollTop).toBe(500))

  fireEvent.pointerDown(screen.getByRole('button', { name: 'Sort by' }), { button: 0, pointerType: 'mouse' })
  expect((await screen.findByRole('menuitemradio', { name: 'Featured' })).getAttribute('aria-checked')).toBe('true')
})

it('keeps the category trail and Back when the category page has no results', async () => {
  $shellChoice.set(true)
  setup('skills', false, true, memoryShelf())
  const trail = await drillIntoMemory()

  fireEvent.change(screen.getByRole<HTMLInputElement>('textbox', { name: /^Search / }), {
    target: { value: 'nothing-matches-this' }
  })
  await waitFor(() => expect(screen.getByText('No matches')).toBeTruthy())

  expect(breadcrumb()).toBe(trail)
  fireEvent.click(within(trail).getByRole('button', { name: 'Hermes Market' }))
  await waitFor(() => expect(screen.getByRole('button', { name: 'See all' })).toBeTruthy())
})

it('leaves the drill-down through a filter chip without a ghost trail', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, memoryShelf())
  await drillIntoMemory()

  const chip = () => within(container.querySelector<HTMLElement>('[data-catalog-filters]')!).getByRole('button', { name: 'Memory' })

  expect(chip().getAttribute('aria-pressed')).toBe('true')
  fireEvent.click(chip())
  await waitFor(() => expect(breadcrumb()).toBeNull())

  // Selecting the same category again is now a plain filter, not the closed drill-down.
  fireEvent.click(chip())
  expect(breadcrumb()).toBeNull()
  expect(screen.queryByRole('heading', { name: 'Memory', level: 1 })).toBeNull()
})

it('keeps the whole feed in the hidden discovery while drilled', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, mixedShelves())
  await drillIntoMemory()

  const hidden = container.querySelector<HTMLElement>('[hidden] .catalog-discovery')!
  const visible = container.querySelector<HTMLElement>('.catalog-grid')!

  // The frozen shelves still hold the other category, so the memoized grouping is not rebuilt
  // against the narrowed rows and Back lands on the same discovery.
  expect(hidden.textContent).toContain('tool-0')
  expect(within(visible).queryByText('tool-0')).toBeNull()
})

it('keeps both shelves when Back leaves a multi-category drill-down', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, mixedShelves())

  const chip = (name: string) =>
    within(container.querySelector<HTMLElement>('[data-catalog-filters]')!).getByRole('button', { name })
  fireEvent.click(chip('Memory'))
  fireEvent.click(chip('Tools'))

  const page = container.querySelector<HTMLElement>('.page-scroll')!
  page.scrollTop = 420
  const trail = await drillIntoMemory()

  fireEvent.click(within(trail).getByRole('button', { name: 'Hermes Market' }))

  await waitFor(() => expect(chip('Memory').getAttribute('aria-pressed')).toBe('true'))
  expect(chip('Tools').getAttribute('aria-pressed')).toBe('true')
  await waitFor(() => expect(page.scrollTop).toBe(420))
})

it('treats a merged category as one flat view', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, ecommerceShelf())
  const filters = () => within(container.querySelector<HTMLElement>('[data-catalog-filters]')!)

  fireEvent.click(filters().getByRole('button', { name: 'E-commerce' }))

  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(21))
  expect(container.querySelector('.catalog-filtered-results')).not.toBeNull()
  expect(container.querySelector('[data-catalog-section]')).toBeNull()
  expect(screen.getByRole('button', { name: 'Filters · 1' })).toBeTruthy()
})

it('drills every folded key of a merged category and clears them in one click', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, ecommerceShelf())
  const filters = () => within(container.querySelector<HTMLElement>('[data-catalog-filters]')!)

  await waitFor(() => expect(screen.getAllByRole('button', { name: 'See all' }).length).toBeGreaterThan(0))
  fireEvent.click(screen.getAllByRole('button', { name: 'See all' })[0])

  const trail = breadcrumb()!
  expect(within(trail).getByRole('button', { name: 'Hermes Market' })).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'E-commerce', level: 1 })).toBeTruthy()
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(21))
  expect(screen.getByRole('button', { name: 'Filters · 1' })).toBeTruthy()

  fireEvent.click(filters().getByRole('button', { name: 'E-commerce' }))
  await waitFor(() => expect(breadcrumb()).toBeNull())
})

it('drills a label-aliased merged category as one canonical category', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, aiAgentsShelf())
  const filters = () => within(container.querySelector<HTMLElement>('[data-catalog-filters]')!)

  await waitFor(() => expect(screen.getAllByRole('button', { name: 'See all' }).length).toBeGreaterThan(0))
  fireEvent.click(screen.getAllByRole('button', { name: 'See all' })[0])

  const trail = breadcrumb()!
  expect(within(trail).getByRole('button', { name: 'Hermes Market' })).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'AI Agents', level: 1 })).toBeTruthy()
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(21))
  expect(container.querySelector('.catalog-filtered-results [data-catalog-section]')).toBeNull()
  expect(filters().getByRole('button', { name: 'AI Agents' }).getAttribute('aria-pressed')).toBe('true')
  expect(screen.getByRole('button', { name: 'Filters · 1' })).toBeTruthy()
})

it('returns focus to the visible drilled card, never the hidden shelf copy', async () => {
  $shellChoice.set(true)
  setup('skills', false, true, memoryShelf())
  await drillIntoMemory()

  const trigger = screen.getByRole('button', { name: 'memory-0' })
  fireEvent.click(trigger)
  const dialog = screen.getByRole('dialog', { name: 'memory-0' })
  fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }))

  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  await waitFor(() => expect(trigger.ownerDocument.activeElement).toBe(trigger))
})

it.each(['skills', 'plugins'] as const)('supports compact agent facet filtering and clearing for %s', async kind => {
  setup(kind, true)

  for (const facet of ['Memory', 'alpha-tag']) {
    expect(screen.getByRole('button', { name: 'beta' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'alpha' }))
    const dialog = screen.getByRole('dialog', { name: 'alpha' })
    fireEvent.click(within(dialog).getByRole('button', { name: facet }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    expect(screen.getByRole('button', { name: 'alpha' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'beta' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Clear filters' }))
    expect(screen.getByRole('button', { name: 'beta' })).toBeTruthy()
  }
})
