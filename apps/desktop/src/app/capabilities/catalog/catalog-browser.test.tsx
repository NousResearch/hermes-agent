import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { type ReactNode, useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { $shellChoice } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'

import { PageSearchShell } from '../../page-search-shell'

import { CatalogBrowser } from './catalog-browser'
import { type CatalogEntry, type CatalogKind, parseCatalog } from './catalog-data'
import { buildSkillCatalog } from './skill-catalog-data'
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

function setup(
  kind: CatalogKind,
  agentLayout = false,
  portal = false,
  rows?: CatalogEntry[],
  headerActions?: ReactNode,
  installedEntries?: CatalogEntry[],
  onUpdateAll?: () => void,
  locale: 'en' | 'ru' = 'en'
) {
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
            headerActions={headerActions}
            installedEntries={installedEntries}
            isInstalled={entry => entry.name === 'beta'}
            kind={kind}
            onDrilldownChange={setDrilldown}
            onInstall={onInstall}
            onQueryChange={setQuery}
            onUpdateAll={onUpdateAll}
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

  it('puts the tab actions on the tab row and the view/filter toolbar below them', () => {
    $shellChoice.set(true)
    setup(
      kind,
      false,
      true,
      undefined,
      <>
        <button type="button">Install from Git</button>
        <button aria-label="Plugin options" type="button">
          ···
        </button>
      </>
    )

    const row = globalThis.document.querySelector<HTMLElement>('[data-slot="page-sticky-row"]')!
    const tools = globalThis.document.querySelector<HTMLElement>('[data-slot="page-sticky-row-secondary"]')!

    // HADESK-624: the tab's own management actions end the tab row.
    const tabActions = row.querySelector<HTMLElement>('[data-slot="page-sticky-row-tab-trailing"]')!
    expect(within(tabActions).getByRole('button', { name: 'Install from Git' })).toBeTruthy()
    expect(within(tabActions).getByRole('button', { name: 'Plugin options' })).toBeTruthy()

    // Row 2 is the query toolbar: search, quick filters, Filters/Sort icons — never the tab's own
    // setup actions.
    expect(within(tools).getByRole('textbox', { name: /^Search / })).toBeTruthy()
    expect(within(tools).getByRole('button', { name: 'All' })).toBeTruthy()
    expect(within(tools).getByRole('button', { name: 'Filters' })).toBeTruthy()
    expect(within(tools).getByRole('button', { name: 'Sort by' })).toBeTruthy()
    expect(within(tools).queryByRole('button', { name: 'Install from Git' })).toBeNull()
  })

  it('defaults to Relevance while searching and keeps name matches first under an explicit order', async () => {
    $shellChoice.set(true)
    const rows = parseCatalog(
      kind,
      [
        { name: 'alpha', description: 'A kanban mention in prose.' },
        { name: 'zulu-kanban', description: 'Boards.' },
        { name: 'kanban-lanes', description: 'Lanes.' }
      ].map(row => ({
        ...row,
        category: 'memory',
        identifier: `official/${row.name}`,
        installIdentifier: `official/${row.name}`,
        source: 'official',
        stars: 5,
        tier: 'official'
      }))
    )
    const { container } = setup(kind, false, true, rows)
    const tools = container.querySelector<HTMLElement>('[data-slot="page-sticky-row-secondary"]')!
    const cardNames = () =>
      screen.getAllByRole('article').map(article => article.querySelector('.catalog-card-title')?.textContent)

    fireEvent.change(within(tools).getByRole<HTMLInputElement>('textbox', { name: /^Search / }), {
      target: { value: 'kanban' }
    })

    // Relevance puts the name matches above the prose mention, even though A–Z would not.
    await waitFor(() => expect(cardNames()).toEqual(['kanban-lanes', 'zulu-kanban', 'alpha']))
    fireEvent.pointerDown(within(tools).getByRole('button', { name: 'Sort by' }), { button: 0, pointerType: 'mouse' })
    expect((await screen.findByRole('menuitemradio', { name: 'Relevance' })).getAttribute('aria-checked')).toBe('true')
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Name' }))
    // Name sorts inside each tier: the prose-only `alpha` stays below both name matches.
    await waitFor(() => expect(cardNames()).toEqual(['kanban-lanes', 'zulu-kanban', 'alpha']))

    // Clearing the search returns the control to the kind's browse default and restores its order.
    fireEvent.change(within(tools).getByRole<HTMLInputElement>('textbox', { name: /^Search / }), { target: { value: '' } })
    await waitFor(() => expect(screen.queryByRole('menuitemradio', { name: 'Relevance' })).toBeNull())
    fireEvent.pointerDown(within(tools).getByRole('button', { name: 'Sort by' }), { button: 0, pointerType: 'mouse' })
    const fallback = kind === 'plugins' ? 'Most starred' : 'Featured'
    expect((await screen.findByRole('menuitemradio', { name: fallback })).getAttribute('aria-checked')).toBe('true')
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
  const { entries, onInstall } = setup('plugins', false, false, undefined, undefined, undefined, undefined, 'ru')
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

/** The redesigned toolbar's facet pickers live in its Filters popover. */
const openFiltersPanel = async () => {
  fireEvent.click(screen.getByRole('button', { name: /^Filters/ }))

  return within(await screen.findByRole('dialog', { name: 'Filters' }))
}

it('leaves the drill-down through a filter chip without a ghost trail', async () => {
  $shellChoice.set(true)
  setup('skills', false, true, memoryShelf())
  await drillIntoMemory()

  const filters = await openFiltersPanel()
  const chip = () => filters.getByRole('button', { name: 'Memory' })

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

  const filters = await openFiltersPanel()
  const chip = (name: string) => filters.getByRole('button', { name })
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
  const filters = await openFiltersPanel()

  fireEvent.click(filters.getByRole('button', { name: 'E-commerce' }))

  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(21))
  expect(container.querySelector('.catalog-filtered-results')).not.toBeNull()
  expect(container.querySelector('[data-catalog-section]')).toBeNull()
  expect(screen.getByRole('button', { name: 'Filters (1 active)' })).toBeTruthy()
})

it('drills every folded key of a merged category and clears them in one click', async () => {
  $shellChoice.set(true)
  setup('skills', false, true, ecommerceShelf())

  await waitFor(() => expect(screen.getAllByRole('button', { name: 'See all' }).length).toBeGreaterThan(0))
  fireEvent.click(screen.getAllByRole('button', { name: 'See all' })[0])

  const trail = breadcrumb()!
  expect(within(trail).getByRole('button', { name: 'Hermes Market' })).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'E-commerce', level: 1 })).toBeTruthy()
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(21))
  expect(screen.getByRole('button', { name: 'Filters (1 active)' })).toBeTruthy()

  const filters = await openFiltersPanel()
  fireEvent.click(filters.getByRole('button', { name: 'E-commerce' }))
  await waitFor(() => expect(breadcrumb()).toBeNull())
})

it('drills a label-aliased merged category as one canonical category', async () => {
  $shellChoice.set(true)
  setup('skills', false, true, aiAgentsShelf())

  await waitFor(() => expect(screen.getAllByRole('button', { name: 'See all' }).length).toBeGreaterThan(0))
  fireEvent.click(screen.getAllByRole('button', { name: 'See all' })[0])

  const trail = breadcrumb()!
  expect(within(trail).getByRole('button', { name: 'Hermes Market' })).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'AI Agents', level: 1 })).toBeTruthy()
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(21))
  expect(globalThis.document.querySelector('.catalog-filtered-results [data-catalog-section]')).toBeNull()
  const filters = await openFiltersPanel()
  expect(filters.getByRole('button', { name: 'AI Agents' }).getAttribute('aria-pressed')).toBe('true')
  expect(screen.getByRole('button', { name: 'Filters (1 active)' })).toBeTruthy()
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

const openSortMenu = () =>
  fireEvent.pointerDown(screen.getByRole('button', { name: /^Sort/ }), { button: 0, pointerType: 'mouse' })

// An explicit sort must leave the discovery shelves: their packBento re-sorts rows by stars, which
// would ignore the order the user just picked.
it('leaves the discovery shelves for a flat sorted grid on an explicit sort', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, mixedShelves())

  expect(container.querySelector('.catalog-discovery')).not.toBeNull()

  openSortMenu()
  fireEvent.click(await screen.findByRole('menuitemradio', { name: 'Name' }))

  await waitFor(() => expect(container.querySelector('.catalog-discovery')).toBeNull())
  expect(container.querySelector('.catalog-grid')).not.toBeNull()
  expect(screen.getAllByRole('article')[0]?.querySelector('.catalog-card-title')?.textContent).toBe('memory-0')
})

// Back must put the sort choice (`auto`) back, not the concrete order it resolved to, or a search
// after Back stops defaulting to Relevance.
it('keeps the automatic sort across a category drill-down Back', async () => {
  $shellChoice.set(true)
  setup('skills', false, true, memoryShelf())
  const trail = await drillIntoMemory()

  fireEvent.click(within(trail).getByRole('button', { name: 'Hermes Market' }))
  await waitFor(() => expect(screen.getByRole('button', { name: 'See all' })).toBeTruthy())

  fireEvent.change(screen.getByRole<HTMLInputElement>('textbox', { name: /^Search / }), {
    target: { value: 'memory-1' }
  })
  openSortMenu()
  expect((await screen.findByRole('menuitemradio', { name: 'Relevance' })).getAttribute('aria-checked')).toBe('true')
})

// Clearing a search resets the sort quietly; whitespace typed into an empty box is not a clear, and
// the Classic selection/detail must survive either way.
it('keeps a Classic selection when clearing the search resets the sort', async () => {
  setup('skills')

  const search = screen.getByRole<HTMLInputElement>('textbox', { name: 'Search catalog' })
  fireEvent.change(search, { target: { value: 'alpha' } })
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))

  fireEvent.click(screen.getByRole('button', { name: 'alpha' }))
  expect(screen.getByRole('dialog', { name: 'alpha' })).toBeTruthy()

  // Clearing the search must reset the sort quietly: the open detail survives.
  await act(async () => {
    fireEvent.change(search, { target: { value: '' } })
  })

  expect(search.value).toBe('')
  expect(screen.getByRole('dialog', { name: 'alpha' })).toBeTruthy()
})

it('never wipes an explicit browse sort for whitespace in an empty search box', async () => {
  $shellChoice.set(true)
  const { container } = setup('skills', false, true, mixedShelves())

  openSortMenu()
  fireEvent.click(await screen.findByRole('menuitemradio', { name: 'Name' }))
  await waitFor(() => expect(container.querySelector('.catalog-discovery')).toBeNull())

  fireEvent.change(screen.getByRole<HTMLInputElement>('textbox', { name: /^Search / }), { target: { value: ' ' } })

  openSortMenu()
  expect((await screen.findByRole('menuitemradio', { name: 'Name' })).getAttribute('aria-checked')).toBe('true')
  expect(container.querySelector('.catalog-discovery')).toBeNull()
})

// A local-only plugin feed has no stars; the resolved `stars` order is then not offered, so the menu
// falls back to the first order it can show (Name) instead of rendering with nothing checked.
it('checks the first available sort when a plugin feed has no stars', async () => {
  $shellChoice.set(true)
  setup('plugins', false, true)

  openSortMenu()

  expect(screen.queryByRole('menuitemradio', { name: 'Most starred' })).toBeNull()
  expect((await screen.findByRole('menuitemradio', { name: 'Name' })).getAttribute('aria-checked')).toBe('true')
})

// ── The redesigned toolbar's read-only query grammar (HADESK-624) ──

describe('redesigned toolbar (HADESK-624)', () => {
  const toolbar = () => globalThis.document.querySelector<HTMLElement>('[data-catalog-toolbar]')!

  it('toggles Installed from the quick filter group beside the search', async () => {
    $shellChoice.set(true)
    setup('skills', false, true)

    expect(screen.getAllByRole('article')).toHaveLength(2)
    fireEvent.click(within(toolbar()).getByRole('button', { name: /^Installed/ }))

    await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))
    expect(within(card('beta')).getByRole('button', { name: 'Added beta' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'alpha' })).toBeNull()
  })

  it('names the Filters control with its active count and chips every facet', async () => {
    $shellChoice.set(true)
    setup('skills', false, true)

    const filters = await openFiltersPanel()
    fireEvent.click(filters.getByRole('button', { name: 'Memory' }))
    fireEvent.keyDown(globalThis.document.body, { key: 'Escape' })

    expect(screen.getByRole('button', { name: 'Filters (1 active)' })).toBeTruthy()
    // A non-colour cue: the active constraints row carries the chip and a Clear control.
    const constraints = globalThis.document.querySelector<HTMLElement>('[data-catalog-constraints]')!
    expect(within(constraints).getByText('Memory')).toBeTruthy()
    expect(within(constraints).getByRole('button', { name: 'Clear filters' })).toBeTruthy()

    fireEvent.click(within(constraints).getByRole('button', { name: 'Remove: Memory' }))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Filters (1 active)' })).toBeNull())
    expect(globalThis.document.querySelector('[data-catalog-constraints]')).toBeNull()
  })

  it('marks a non-default sort with an active dot, a chip, and a reset through the chip', async () => {
    $shellChoice.set(true)
    setup('skills', false, true)

    openSortMenu()
    fireEvent.click(await screen.findByRole('menuitemradio', { name: 'Name' }))

    const sort = await screen.findByRole('button', { name: 'Sort: Name' })
    expect(sort.getAttribute('data-active')).toBe('true')

    const constraints = globalThis.document.querySelector<HTMLElement>('[data-catalog-constraints]')!
    expect(within(constraints).getByText('Sort: Name')).toBeTruthy()

    fireEvent.click(within(constraints).getByRole('button', { name: 'Remove: Sort: Name' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Sort by' })).toBeTruthy())
    expect(globalThis.document.querySelector('[data-catalog-constraints]')).toBeNull()
  })

  it('announces the filtered result count politely', async () => {
    $shellChoice.set(true)
    setup('skills', false, true)

    const live = toolbar().querySelector('[aria-live="polite"]')!
    expect(live.textContent).toBe('2 results')

    fireEvent.change(screen.getByRole<HTMLInputElement>('textbox', { name: /^Search / }), {
      target: { value: 'alpha workflow' }
    })

    await waitFor(() => expect(live.textContent).toBe('1 result'))
  })

  it('surfaces Update all in a contextual bar while Updates is filtered', async () => {
    $shellChoice.set(true)
    const installed = parseCatalog('plugins', [
      {
        name: 'alpha',
        category: 'memory',
        description: 'alpha workflow',
        identifier: 'official/alpha',
        source: 'official',
        tags: [],
        tier: 'official'
      }
    ]).map(entry => ({ ...entry, id: `installed:${entry.identifier}`, updateAvailable: true }))
    const onUpdateAll = vi.fn()
    setup('plugins', false, true, undefined, undefined, installed, onUpdateAll)

    fireEvent.click(await screen.findByRole('button', { name: 'Updates 1' }))

    const bar = await waitFor(() => globalThis.document.querySelector<HTMLElement>('[data-catalog-updates-bar]')!)
    fireEvent.click(within(bar).getByRole('button', { name: 'Update all (1)' }))

    expect(onUpdateAll).toHaveBeenCalledOnce()
  })
})

it.each(['skills', 'plugins'] as const)('the %s detail waits for a linked entry, then closes with it', async kind => {
  const [other, linked] = parseCatalog(
    kind,
    ['alpha', 'beta'].map(name => ({ category: 'memory', description: '', identifier: name, name, source: 'official' }))
  ).map(entry => ({ ...entry, id: `installed:${entry.name}` }))

  queryClient.setQueryData(['public-catalog', kind], [other])

  const view = (installedEntries: CatalogEntry[]) => (
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <PageSearchShell onSearchChange={() => {}} searchPlaceholder="Search catalog" searchValue="">
          <CatalogBrowser
            installedEntries={installedEntries}
            isInstalled={entry => entry.id === linked.id}
            kind={kind}
            onInstall={() => {}}
            selectedEntryId={linked.id}
          />
        </PageSearchShell>
      </QueryClientProvider>
    </MemoryRouter>
  )

  const { rerender } = render(view([]))
  rerender(view([linked]))
  expect(await screen.findByRole('dialog', { name: 'beta' })).toBeTruthy()

  rerender(view([]))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(screen.getByRole('button', { name: 'alpha' })).toBeTruthy()
})

describe('an open detail follows its entry', () => {
  const [other, linked] = parseCatalog(
    'skills',
    ['alpha', 'field-notes'].map(name => ({
      category: 'memory',
      description: '',
      identifier: `owner/${name}`,
      installIdentifier: `owner/${name}`,
      name,
      source: 'github'
    }))
  )

  const local = (name: string, hub_name: null | string): SkillInfo => ({
    category: 'memory',
    description: '',
    enabled: true,
    hub_name,
    name,
    provenance: hub_name ? 'hub' : 'agent'
  })

  const record = { 'owner/field-notes': { name: 'field-notes' } }

  function open(entryId: string, first: SkillInfo[], installed: Record<string, { name: string }> = {}) {
    queryClient.setQueryData(['public-catalog', 'skills'], [other, linked])

    const view = (skills: SkillInfo[], installed: Record<string, { name: string }>, pending = false) => {
      const catalog = buildSkillCatalog(skills, { installed } as never, { skills: [] }, { updates: [] }, [])

      return (
        <MemoryRouter>
          <QueryClientProvider client={queryClient}>
            <PageSearchShell onSearchChange={() => {}} searchPlaceholder="Search catalog" searchValue="">
              <CatalogBrowser
                installedEntries={catalog.entries}
                installedPending={pending}
                isInstalled={entry => catalog.skillsById.has(entry.id)}
                isSuperseded={entry => !entry.id.startsWith('installed:') && catalog.skillsByName.has(entry.name)}
                kind="skills"
                matchInstalled={catalog.matchInstalled}
                onInstall={() => {}}
                renderInstalledDetail={entry => <p>{`page of ${entry.id}`}</p>}
                selectedEntryId={entryId}
              />
            </PageSearchShell>
          </QueryClientProvider>
        </MemoryRouter>
      )
    }

    const { rerender } = render(view(first, installed))

    return (...args: Parameters<typeof view>) => rerender(view(...args))
  }

  const page = () => screen.queryByRole('dialog')?.textContent ?? ''

  it.each(['field-notes', 'Field Notes'])('stays on the skill an install lists as "%s"', async declared => {
    const show = open(linked.id, [])
    await waitFor(() => expect(page()).toContain(`page of ${linked.id}`))

    // The skill list answers before the lock map that ties the row to its library entry.
    show([local(declared, 'field-notes')], {})
    expect(page()).toContain('page of')
    expect(page()).toContain('field-notes')

    show([local(declared, 'field-notes')], record)
    await waitFor(() => expect(page()).toContain('page of installed:hub::field-notes'))

    // An update may change the declared name.
    show([local('Renamed Notes', 'field-notes')], record)
    expect(page()).toContain('page of installed:hub::field-notes')

    show([local('mine', null)], {})
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })

  it('outlives a list that is loading or empty for a moment, not one that stays empty', async () => {
    const show = open('installed:mine', [local('mine', null)])
    await waitFor(() => expect(page()).toContain('page of installed:mine'))

    show([], {}, true)
    expect(page()).toContain('page of installed:mine')
    show([], {})
    expect(page()).toContain('page of installed:mine')
    show([local('mine', null)], {})
    expect(page()).toContain('page of installed:mine')

    show([], {})
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull(), { timeout: 4000 })
  })

  it('stays on an installed skill whose hub record arrives later', async () => {
    const early = { ...local('Field Notes', null), path: '/skills/field-notes' }
    const show = open('installed:Field Notes', [local('mine', null), early])
    await waitFor(() => expect(page()).toContain('page of installed:Field Notes'))

    show([local('mine', null), { ...early, hub_name: 'field-notes', provenance: 'hub' }], record)
    await waitFor(() => expect(page()).toContain('page of installed:hub::field-notes'))
  })

  it('closes on a removed skill instead of moving to the install that has its name in the library', async () => {
    // `field-notes` is the user's own skill here; the hub install in the folder of that name declares `Journal`.
    const journal = { ...local('Journal', 'field-notes'), path: '/skills/field-notes' }
    const own = { ...local('owner/field-notes', null), path: '/project/field-notes' }
    const show = open('installed:owner/field-notes', [journal, own], record)
    await waitFor(() => expect(page()).toContain('page of installed:owner/field-notes'))

    show([journal], record)
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })
})
