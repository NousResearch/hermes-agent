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
import { type CatalogKind, parseCatalog } from './catalog-data'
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

function setup(kind: CatalogKind, agentLayout = false, portal = false, locale: 'en' | 'ru' = 'en') {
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
        <PageSearchShell
          onSearchChange={portal ? undefined : setQuery}
          pageTitle={portal ? 'Plugins & skills' : undefined}
          searchHidden={portal}
          searchPlaceholder={portal ? undefined : 'Search catalog'}
          searchValue={portal ? undefined : query}
          secondaryAction={portal ? <span /> : undefined}
        >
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
  const { entries, onInstall } = setup('plugins', false, false, 'ru')
  fireEvent.change(screen.getByRole('textbox', { name: 'Search catalog' }), { target: { value: 'память' } })
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))
  fireEvent.click(within(card('alpha')).getByRole('button', { name: 'Добавить alpha' }))
  expect(onInstall).toHaveBeenCalledExactlyOnceWith(entries[0])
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
