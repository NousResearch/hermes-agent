import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'

import { PageSearchShell } from '../../page-search-shell'

import { CatalogBrowser } from './catalog-browser'
import { type CatalogKind, parseCatalog } from './catalog-data'
import type * as CatalogQuery from './catalog-query'
import { catalogCategories, filterCatalog } from './catalog-query'
import { $catalogCardView } from './store'

vi.mock('./catalog-query', async importOriginal => {
  const actual = await importOriginal<typeof CatalogQuery>()

  return {
    ...actual,
    catalogCategories: vi.fn(actual.catalogCategories),
    filterCatalog: vi.fn(actual.filterCatalog)
  }
})

beforeEach(() => {
  $catalogCardView.set(true)
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  $catalogCardView.set(true)
})

function setup(kind: CatalogKind, agentLayout = false) {
  const entries = parseCatalog(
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

    return (
      <QueryClientProvider client={queryClient}>
        <PageSearchShell onSearchChange={setQuery} searchPlaceholder="Search catalog" searchValue={query}>
          <CatalogBrowser
            agentLayout={agentLayout}
            isInstalled={entry => entry.name === 'beta'}
            kind={kind}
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
        <Harness />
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

const isBeta = (entry: { name: string }) => entry.name === 'beta'

const noop = () => {}

it('keeps catalog filtering and shelving off the urgent search render', async () => {
  queryClient.setQueryData(
    ['public-catalog', 'skills'],
    parseCatalog(
      'skills',
      ['alpha', 'beta', 'gamma'].map(name => ({
        name,
        identifier: `official/${name}`,
        source: 'official',
        category: 'memory'
      }))
    )
  )

  function Harness() {
    const [query, setQuery] = useState('')

    return (
      <QueryClientProvider client={queryClient}>
        <PageSearchShell onSearchChange={setQuery} searchPlaceholder="Search catalog" searchValue={query}>
          <CatalogBrowser isInstalled={isBeta} kind="skills" onInstall={noop} onQueryChange={setQuery} query={query} />
        </PageSearchShell>
      </QueryClientProvider>
    )
  }

  render(<Harness />)
  vi.mocked(filterCatalog).mockClear()
  vi.mocked(catalogCategories).mockClear()

  const search = screen.getByRole('textbox', { name: 'Search catalog' })

  for (const value of ['a', 'al', 'alp']) {
    fireEvent.change(search, { target: { value } })
  }

  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))

  // A typing burst settles into one filter pass, run off the urgent render with the final query.
  expect(vi.mocked(filterCatalog).mock.calls.map(([, , query]) => query)).toEqual(['alp'])
  // Facets and discovery shelves depend on the feed, not the query.
  expect(catalogCategories).not.toHaveBeenCalled()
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
