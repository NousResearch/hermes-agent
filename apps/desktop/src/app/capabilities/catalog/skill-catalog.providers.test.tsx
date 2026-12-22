import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, configure, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import { $providerActions } from '@/store/provider-actions'
import { $shellChoice } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'

import { PageSearchShell } from '../../page-search-shell'

import { parseCatalog } from './catalog-data'
import completed from './provider-fixtures/confirm-completed.json'
import official from './provider-fixtures/official-ready.json'
import stock from './provider-fixtures/official-stock.json'
import preview from './provider-fixtures/preview-ready.json'
import review from './provider-fixtures/review-acknowledge.json'
import search from './provider-fixtures/search-first-page.json'
import pageTwo from './provider-fixtures/search-page-two.json'
import updatesFixture from './provider-fixtures/updates-ready.json'
import { SkillCatalog } from './skill-catalog'
import { $catalogCardView } from './store'

const source = official.provider_sources[0]
const identifier = search.results[0].identifier
// The mounted inventory calls its initial installation r1; the wire example calls it install-1.
const updatesReady = { updates: [{ ...updatesFixture.updates[0], installation_revision: 'r1' }] }
const api = vi.fn()
let reviewResponse: unknown
let confirmResponse: unknown
let searchResponse: unknown
const profile = { connectionId: 'local', profile: 'alice' }

beforeEach(() => {
  configure({ asyncUtilTimeout: 1000 })
  $catalogCardView.set(true)
  $providerActions.set({})
  queryClient.clear()
  queryClient.setQueryData(
    ['public-catalog', 'skills'],
    parseCatalog('skills', [
      {
        name: 'Example skill',
        description: 'Public lookalike',
        source: 'github',
        identifier: 'github:org/example',
        installIdentifier: 'github:org/example'
      }
    ])
  )
  reviewResponse = review
  confirmResponse = completed
  searchResponse = search
  api.mockReset().mockImplementation(async ({ path }: { path: string }) => {
    if (path === '/api/skills/hub/official') {
      return official
    }

    if (path === '/api/skills/hub/sources') {
      return { sources: [source], installed: {}, featured: [] }
    }

    if (path === '/api/skills/hub/updates') {
      return { updates: [] }
    }

    if (path.startsWith('/api/skills/hub/search')) {
      return new URL(path, 'http://fixture').searchParams.has('cursor') ? pageTwo : searchResponse
    }

    if (path.startsWith('/api/skills/hub/preview')) {
      return preview
    }

    if (path === '/api/skills/hub/review') {
      return reviewResponse
    }

    if (path === '/api/skills/hub/confirm') {
      return confirmResponse
    }
    throw new Error(`Unexpected request ${path}`)
  })
  window.hermesDesktop = { api } as unknown as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  $shellChoice.set(null)
})

function setup(skills: SkillInfo[] = [], scope = profile) {
  const props = {
    profile: scope,
    skills,
    renderInstalledDetail: (skill: SkillInfo) => <button>Local delete {skill.name}</button>
  }

  return render(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog {...props} />
    </QueryClientProvider>
  )
}

async function teamCard() {
  return waitFor(() => {
    const card = screen.getAllByRole('article').find(row => row.textContent?.includes('Team skills'))
    expect(card).toBeDefined()

    return card!
  })
}

async function confirmInstall() {
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  fireEvent.click(await screen.findByRole('checkbox'))
  fireEvent.click(screen.getByRole('button', { name: 'Confirm install' }))
}

const requests = (route: string) =>
  api.mock.calls.filter(([request]) => request.path.split('?')[0] === `/api/skills/hub/${route}`)

const expectNoStatusReads = () =>
  expect(api.mock.calls.some(([request]) => request.path.includes('/operation'))).toBe(false)

// A pending or unknown outcome resumes only through a fresh provider review the user confirms
// again; the provider binds that review to its own pending operation. No status read, no replay.
async function resumeThroughReview(token = 'fixture_token_resumed') {
  reviewResponse = { ...review, review_token: token }
  confirmResponse = completed
  fireEvent.click(await screen.findByRole('button', { name: 'Recover original operation' }))
  const confirm = await screen.findByRole<HTMLButtonElement>('button', { name: 'Confirm install' })
  expect(confirm.disabled).toBe(true)
  fireEvent.click(screen.getByRole('checkbox'))
  fireEvent.click(confirm)
  await screen.findByText('installed', { selector: '[role="status"]' })
}

it.each(['never-used', 'previously-used-disabled', 'flag-off', 'signed-out', 'failed-registration'])(
  'stock fixture: %s has identical rows/actions/requests',
  async () => {
    api.mockImplementation(async ({ path }: { path: string }) => {
      expect(path).toBe('/api/skills/hub/official')

      return stock
    })
    const { container } = setup()
    await waitFor(() => expect(api).toHaveBeenCalledTimes(1))
    expect(container.textContent).toMatchSnapshot()
    expect(api.mock.calls.map(([request]) => request)).toEqual([
      { path: '/api/skills/hub/official', connectionId: 'local', profile: 'alice', priority: 'foreground' }
    ])
  }
)

it.each([false, true])('stock local/empty fixture remains unchanged: local=%s', async local => {
  api.mockResolvedValue(stock)
  queryClient.setQueryData(['public-catalog', 'skills'], [])
  const { container } = setup(
    local
      ? [
          {
            name: 'Local remainder',
            description: 'Edited local bytes',
            category: '',
            enabled: true,
            provenance: 'agent'
          }
        ]
      : []
  )
  await waitFor(() => expect(api).toHaveBeenCalledTimes(1))
  expect(container.textContent).toMatchSnapshot()
  expect(
    Array.from(container.querySelectorAll('button')).map(
      button => button.getAttribute('aria-label') ?? button.textContent
    )
  ).toMatchSnapshot()
  expect(api.mock.calls.map(([request]) => request.path)).toEqual(['/api/skills/hub/official'])
  expect(screen.queryByText('Team skills')).toBeNull()
})

it('keeps provider discovery visible before paged public category shelves', async () => {
  queryClient.setQueryData(
    ['public-catalog', 'skills'],
    parseCatalog(
      'skills',
      Array.from({ length: 30 }, (_, index) => ({
        name: `Public ${index}`,
        source: 'github',
        category: `category-${Math.floor(index / 3)}`,
        stars: 100
      }))
    )
  )
  const { container } = setup()
  await waitFor(() => expect(api.mock.calls.some(([request]) => request.path.includes('/search'))).toBe(true))
  await waitFor(() => expect(container.querySelector(`article[data-entry-id="${identifier}"]`)).not.toBeNull())
  const shelf = container.querySelector(`article[data-entry-id="${identifier}"]`)!.closest('section')!
  expect(within(shelf).getByRole('heading', { name: source.label })).toBeTruthy()
  expect(shelf.querySelector('.catalog-bento')).not.toBeNull()
  fireEvent.click(within(shelf).getByRole('button', { name: source.label }))
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(1))
  fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  expect(screen.getByRole('button', { name: source.label, pressed: true })).toBeTruthy()
})

it.each([
  ['searched cards', true, 'example'],
  ['list rows', false, '']
] as const)('keeps provider rows ahead of the paged public feed in %s', async (_, cards, query) => {
  $catalogCardView.set(cards)
  queryClient.setQueryData(
    ['public-catalog', 'skills'],
    parseCatalog(
      'skills',
      Array.from({ length: 70 }, (_row, index) => ({
        name: `Example public ${index}`,
        source: 'github',
        category: 'work'
      }))
    )
  )
  const { container } = render(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog profile={profile} query={query} renderInstalledDetail={() => null} skills={[]} />
    </QueryClientProvider>
  )
  await waitFor(() => expect(api.mock.calls.some(([request]) => request.path.includes('/search'))).toBe(true))
  await waitFor(() => expect(container.querySelector(`[data-entry-id="${identifier}"]`)).not.toBeNull())
  expect(container.querySelectorAll('[data-entry-id]')).toHaveLength(24)

  if (!cards) {
    expect(container.querySelector('[data-entry-id]')!.getAttribute('data-entry-id')).toBe(identifier)
  }

  // Leading the cards never previews a provider row the user did not open.
  expect(api.mock.calls.some(([request]) => request.path.includes('/preview'))).toBe(!cards)
})

// Main ranks a search by name tier. A registered source's row still leads a Relevance search even
// when public rows match the query better by name, or the team row matches by description only.
it.each([
  ['cards', 'skill', true, (index: number) => `Skill pack ${index}`],
  ['cards', 'generic', true, (index: number) => `Generic tool ${index}`],
  ['list', 'skill', false, (index: number) => `Skill pack ${index}`],
  ['list', 'generic', false, (index: number) => `Generic tool ${index}`]
] as const)(
  'leads a %s search for %s with the provider row over better-named public rows',
  async (_, query, cards, name) => {
    $catalogCardView.set(cards)
    queryClient.setQueryData(
      ['public-catalog', 'skills'],
      parseCatalog(
        'skills',
        Array.from({ length: 70 }, (_row, index) => ({
          name: name(index),
          source: 'github',
          category: 'work'
        }))
      )
    )
    const { container } = render(
      <QueryClientProvider client={queryClient}>
        <SkillCatalog profile={profile} query={query} renderInstalledDetail={() => null} skills={[]} />
      </QueryClientProvider>
    )
    await waitFor(() => expect(api.mock.calls.some(([request]) => request.path.includes('/search'))).toBe(true))
    await waitFor(() =>
      expect(container.querySelector('[data-entry-id]')?.getAttribute('data-entry-id')).toBe(identifier)
    )
  }
)

it('keeps the public snapshot footer off a provider row in the list detail', async () => {
  $catalogCardView.set(false)
  const { container } = setup()
  const open = (id: string) =>
    fireEvent.click(container.querySelector(`[data-entry-id="${id}"] [data-slot="row-button"]`)!)
  await waitFor(() => expect(container.querySelector(`[data-entry-id="${identifier}"]`)).not.toBeNull())
  open('github:github:org/example')
  expect(screen.getByText(/Browsing never contacts source repositories/)).toBeTruthy()
  open(identifier)
  await screen.findByText('Skill preview')
  expect(screen.queryByText(/Browsing never contacts source repositories/)).toBeNull()
})

it('bootstraps descriptors without hub installs and keeps same-named public and provider cards distinct', async () => {
  setup()
  const card = await teamCard()
  expect(within(card).getByRole('button', { name: 'Install Example skill' })).toBeTruthy()
  expect(screen.getAllByRole('article')).toHaveLength(2)
  fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  fireEvent.click(screen.getByRole('button', { name: 'Team skills', pressed: false }))
  expect(screen.getAllByRole('article')).toHaveLength(1)
  expect(
    api.mock.calls
      .filter(([request]) => request.path.startsWith('/api/skills/hub/search'))
      .every(([request]) => request.connectionId === 'local' && request.profile === 'alice')
  ).toBe(true)
})

it('keeps two owners with the same catalog name and item distinct', async () => {
  const secondSource = {
    ...source,
    id: source.id.replace(source.id.split('.')[1], 'a'.repeat(64)),
    provider: { ...source.provider, plugin_id: 'other-owner' }
  }
  const secondIdentifier = `${secondSource.id}:example-skill`
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) => {
    if (request.path.endsWith('/official')) {
      return Promise.resolve({ skills: [], provider_sources: [source, secondSource] })
    }

    if (
      request.path.includes('/search') &&
      new URL(request.path, 'http://fixture').searchParams.get('source') === secondSource.id
    ) {
      return Promise.resolve({
        results: [
          {
            ...search.results[0],
            source: secondSource.id,
            identifier: secondIdentifier,
            provider: { ...search.results[0].provider, plugin_id: 'other-owner' }
          }
        ],
        next_cursor: null
      })
    }

    return original(request)
  })
  setup()
  await waitFor(() =>
    expect(screen.getAllByRole('article').filter(article => article.textContent?.includes('Team skills'))).toHaveLength(
      2
    )
  )
  const teamRows = screen.getAllByRole('article').filter(article => article.textContent?.includes('Team skills'))
  expect(teamRows).toHaveLength(2)
  fireEvent.click(within(teamRows[1]).getByRole('button', { name: 'Install Example skill' }))
  await waitFor(() =>
    expect(api.mock.calls.find(([request]) => request.path.endsWith('/review'))?.[0].body.identifier).toBe(
      secondIdentifier
    )
  )
})

it('serializes two ready providers within a profile and shows both without a busy badge', async () => {
  const secondSource = {
    ...source,
    id: source.id.replace(source.id.split('.')[1], 'b'.repeat(64)),
    label: 'Other skills'
  }
  let release!: () => void
  const gate = new Promise<void>(resolve => {
    release = resolve
  })
  let active = false
  const searches: string[] = []
  const original = api.getMockImplementation()!
  api.mockImplementation(async (request: { path: string }) => {
    if (request.path.endsWith('/official')) {
      return { skills: [], provider_sources: [source, secondSource] }
    }

    if (request.path.includes('/search')) {
      const id = new URL(request.path, 'http://fixture').searchParams.get('source')!
      searches.push(id)

      if (active) {
        throw new Error('429 Catalog search is busy')
      }
      active = true

      if (id === source.id) {
        await gate
      }
      active = false

      return { results: [{ ...search.results[0], source: id, identifier: `${id}:example-skill` }], next_cursor: null }
    }

    return original(request)
  })
  setup()
  await waitFor(() => expect(searches.length).toBeGreaterThan(0))
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 20))
  })
  const beforeRelease = [...searches]
  await act(async () => release())
  await waitFor(() => expect(screen.getAllByRole('article')).toHaveLength(3))
  expect(beforeRelease).toEqual([source.id])
  expect(searches).toEqual([source.id, secondSource.id])
  expect(screen.queryByText(/429 Catalog search is busy/)).toBeNull()
})

it('skips queued searches superseded by the current search text', async () => {
  const searches: string[] = []
  let release!: () => void
  const gate = new Promise<void>(resolve => {
    release = resolve
  })
  const original = api.getMockImplementation()!
  api.mockImplementation(async (request: { path: string }) => {
    if (!request.path.includes('/search?')) {
      return original(request)
    }

    const query = new URL(request.path, 'http://fixture').searchParams.get('q')!
    searches.push(query)

    if (query === '') {
      await gate
    }

    return { results: [], next_cursor: null }
  })

  const renderQuery = (query: string) => (
    <QueryClientProvider client={queryClient}>
      <SkillCatalog profile={profile} query={query} renderInstalledDetail={() => null} skills={[]} />
    </QueryClientProvider>
  )

  const view = render(renderQuery(''))

  try {
    await waitFor(() => expect(searches).toEqual(['']))
    view.rerender(renderQuery('e'))
    view.rerender(renderQuery('ex'))
    view.rerender(renderQuery('example'))
  } finally {
    await act(async () => release())
  }

  await waitFor(() => expect(searches).toContain('example'))
  expect(searches).toEqual(['', 'example'])
})

it('surfaces a real provider search 429 without retrying it', async () => {
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) => {
    if (request.path.includes('/search')) {
      return Promise.reject(new Error('429 Catalog search is busy'))
    }

    return original(request)
  })
  setup()
  await screen.findByText('429 Catalog search is busy')
  expect(api.mock.calls.filter(([request]) => request.path.includes('/search'))).toHaveLength(1)
})

it('renders a refused operation without offering another confirmation', async () => {
  confirmResponse = { ...completed, state: 'failed', outcome: 'refused', message: 'Provider refused this operation.' }
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  fireEvent.click(await screen.findByRole('checkbox'))
  fireEvent.click(screen.getByRole('button', { name: 'Confirm install' }))
  await screen.findByText('Provider refused this operation.')
  expect(screen.queryByRole('button', { name: 'Confirm install' })).toBeNull()
  expect(api.mock.calls.filter(([request]) => request.path.endsWith('/confirm'))).toHaveLength(1)
})

it('renders the provider load-more under the Team skills shelf, not above the page', async () => {
  setup()
  await teamCard()
  const button = await screen.findByRole('button', { name: 'Load more Team skills' })
  expect(button.closest('[data-catalog-section]')?.getAttribute('data-catalog-section')).toBe(source.id)
  expect(screen.getAllByRole('button', { name: 'Load more Team skills' })).toHaveLength(1)
})

// The provider "Load more" follows its rows into every view: the filtered card views (a search, the
// Team source facet), the list column, and only for the provider sources the source facet keeps.
const providerMore = () => screen.queryAllByRole('button', { name: 'Load more Team skills' }) as HTMLButtonElement[]

const afterLastArticle = (button: HTMLElement) => {
  const articles = screen.getAllByRole('article')

  return Boolean(articles[articles.length - 1].compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING)
}

it('searched cards end with one provider load-more below the rows', async () => {
  render(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog profile={profile} query="example" renderInstalledDetail={() => null} skills={[]} />
    </QueryClientProvider>
  )
  await teamCard()
  await waitFor(() => expect(providerMore()).toHaveLength(1))
  expect(providerMore()[0].closest('[data-catalog-section]')).toBeNull()
  expect(providerMore()[0].closest('[data-catalog-cards]')).not.toBeNull()
  expect(afterLastArticle(providerMore()[0])).toBe(true)
})

it('the Team source facet ends with one provider load-more that leaves with the last page', async () => {
  const { container } = setup()
  await teamCard()
  const shelf = container.querySelector(`[data-catalog-section="${source.id}"]`)!
  fireEvent.click(within(shelf as HTMLElement).getByRole('button', { name: source.label }))
  await waitFor(() => expect(container.querySelector('[data-catalog-section]')).toBeNull())
  await waitFor(() => expect(providerMore()).toHaveLength(1))
  expect(afterLastArticle(providerMore()[0])).toBe(true)
  fireEvent.click(providerMore()[0])
  await screen.findByRole('button', { name: pageTwo.results[0].name })
  await waitFor(() => expect(providerMore()).toHaveLength(0))
})

it('the list view ends its list column with one provider load-more', async () => {
  $catalogCardView.set(false)
  setup()
  await waitFor(() => expect(providerMore()).toHaveLength(1))
  expect(providerMore()[0].closest('[data-catalog-list]')).not.toBeNull()
})

it('a held next page disables the shelf load-more and a second click sends no second cursor request', async () => {
  const original = api.getMockImplementation()!
  let release: (value: unknown) => void = () => undefined
  api.mockImplementation((request: { path: string }) =>
    request.path.startsWith('/api/skills/hub/search') && request.path.includes('cursor=')
      ? new Promise(resolve => {
          release = resolve
        })
      : original(request)
  )
  setup()
  await teamCard()
  await waitFor(() => expect(providerMore()).toHaveLength(1))
  fireEvent.click(providerMore()[0])
  const cursorRequests = () => api.mock.calls.filter(([request]) => request.path.includes('cursor=')).length
  await waitFor(() => expect(cursorRequests()).toBe(1))
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 20))
  })
  const held = providerMore()
  expect(held).toHaveLength(1)
  expect(held[0].disabled).toBe(true)
  held.forEach(button => fireEvent.click(button))
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 20))
  })
  expect(cursorRequests()).toBe(1)
  await act(async () => {
    release(pageTwo)
  })
  await screen.findByRole('button', { name: pageTwo.results[0].name })
})

it('a public-only source facet shows no provider load-more', async () => {
  setup()
  await teamCard()
  await waitFor(() => expect(providerMore()).toHaveLength(1))
  fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  fireEvent.click(screen.getByRole('button', { name: 'Github' }))
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 20))
  })
  expect(screen.getAllByRole('article').length).toBeGreaterThan(0)
  expect(providerMore()).toHaveLength(0)
})

it('browses subsequent provider pages without hiding the later rows', async () => {
  setup()
  await teamCard()
  fireEvent.click(await screen.findByRole('button', { name: 'Load more Team skills' }))
  await screen.findByRole('button', { name: pageTwo.results[0].name })
  expect(api.mock.calls.some(([request]) => request.path.includes(`cursor=${search.next_cursor}`))).toBe(true)
})

it('previews uninstalled bytes and confirms only the exact individually acknowledged findings', async () => {
  setup()
  const card = await teamCard()
  fireEvent.click(within(card).getByRole('button', { name: 'Example skill' }))
  await screen.findByText(/Follow the approved plan/)
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Install Example skill' }))
  const dialog = await screen.findByRole('dialog', { name: 'Review install' })
  const confirm = await within(dialog).findByRole<HTMLButtonElement>('button', { name: 'Confirm install' })
  expect(confirm.disabled).toBe(true)
  expect(within(dialog).getByText('SKILL.md')).toBeTruthy()
  fireEvent.click(within(dialog).getByRole('checkbox', { name: /This skill describes network access/ }))
  expect(confirm.disabled).toBe(false)
  fireEvent.click(confirm)
  await waitFor(() => expect(api.mock.calls.some(([request]) => request.path === '/api/skills/hub/confirm')).toBe(true))
  expect(api.mock.calls.find(([request]) => request.path === '/api/skills/hub/confirm')![0]).toMatchObject({
    connectionId: 'local',
    profile: 'alice',
    body: { identifier, action: 'install', review_token: review.review_token, acknowledgements: ['network-access'] }
  })
  await screen.findByText('installed', { selector: '[role="status"]' })
})

it.each(['block', 'unavailable'])(
  'never confirms %s policy even if a malformed response offers a token',
  async policy => {
    reviewResponse = { ...review, scan: { ...review.scan, policy } }
    setup()
    fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
    const dialog = await screen.findByRole('dialog', { name: 'Review install' })
    await within(dialog).findByText('Review the finding.')
    expect(within(dialog).queryByRole('button', { name: 'Confirm install' })).toBeNull()
  }
)

it.each(['installed', 'removed', 'unmanaged_local', 'pending', 'unavailable'] as const)(
  'shows %s management state without local delete or name-based merging',
  async managedState => {
    const managed = {
      name: 'Example skill',
      description: 'Managed bytes',
      category: 'uncategorized',
      enabled: true,
      provenance: 'provider',
      provider: { ...search.results[0].provider, managed_state: managedState, actions: ['update', 'uninstall'] },
      identifier,
      target_relative_path: 'team/example',
      installed_version: '1',
      latest_version: '2',
      managed_state: managedState,
      installation_revision: 'r1',
      actions: ['update', 'uninstall']
    } as SkillInfo
    setup([
      managed,
      { name: 'Example skill', description: 'Hub bytes', category: 'uncategorized', provenance: 'hub', enabled: true }
    ])
    const rows = await screen.findAllByRole('article')
    await waitFor(() => expect(screen.getAllByRole('article').length).toBeGreaterThanOrEqual(2))
    fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Example skill' }))
    const dialog = screen.getByRole('dialog')
    await within(dialog).findByText(
      managedState === 'installed'
        ? 'Installed'
        : {
            removed: 'Removed outside this source',
            unmanaged_local: 'Unmanaged local copy',
            pending: 'Operation pending',
            unavailable: 'Source unavailable'
          }[managedState]
    )
    expect(within(dialog).queryByText('Local delete Example skill')).toBeNull()
    expect(within(dialog).queryByText(/^Installed from this source\./) !== null).toBe(managedState === 'installed')
    expect(rows.length).toBeGreaterThan(0)
  }
)

it.each(['update', 'uninstall'] as const)('uses the same exact review flow for managed %s', async action => {
  reviewResponse = { ...review, action }
  confirmResponse = { ...completed, action, outcome: action === 'update' ? 'updated' : 'uninstalled' }
  // An update offer exists only while the provider check reports one; the uninstall case checks current.
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) =>
    request.path === '/api/skills/hub/updates'
      ? Promise.resolve(action === 'update' ? updatesReady : { updates: [] })
      : original(request)
  )
  const managed = {
    name: 'Example skill',
    description: 'Managed',
    category: 'uncategorized',
    enabled: true,
    provenance: 'provider',
    provider: { ...search.results[0].provider, managed_state: 'installed' },
    identifier,
    target_relative_path: 'example-skill',
    installed_version: '1',
    latest_version: null,
    managed_state: 'installed',
    installation_revision: 'r1',
    actions: ['update', 'uninstall']
  } as SkillInfo
  setup([managed])
  const card = await teamCard()

  if (action === 'update') {
    await within(card).findByText('Update')
  }
  fireEvent.click(within(card).getByRole('button', { name: `Review ${action}` }))
  const confirm = await screen.findByRole('button', { name: `Confirm ${action}` })
  fireEvent.click(screen.getByRole('checkbox'))
  fireEvent.click(confirm)
  await waitFor(() =>
    expect(api.mock.calls.find(([request]) => request.path === '/api/skills/hub/confirm')?.[0].body).toMatchObject({
      identifier,
      action,
      acknowledgements: ['network-access']
    })
  )
  expect(api.mock.calls.find(([request]) => request.path === '/api/skills/hub/review')?.[0].body).toEqual({
    identifier,
    action,
    ...(action === 'update' ? { version: '2' } : {})
  })
})

it.each(['sign_in_required', 'unavailable', 'hidden'] as const)(
  'source %s never masquerades as an empty ready library',
  async state => {
    api.mockImplementation(async () => ({ skills: [], provider_sources: [{ ...source, state }] }))
    setup()

    if (state === 'hidden') {
      await waitFor(() => expect(api).toHaveBeenCalledTimes(1))
      expect(screen.queryByText('Team skills')).toBeNull()
    } else {
      await screen.findByText(state === 'sign_in_required' ? /Sign in through/ : /This source is unavailable/)
    }

    expect(api.mock.calls.some(([request]) => request.path.includes('/search'))).toBe(false)
  }
)

it('resumes a lost confirm response through a fresh provider review, never replaying its token', async () => {
  confirmResponse = { ok: false, error: { code: 'outcome_unknown', message: 'Response lost' } }
  setup()
  await confirmInstall()
  await resumeThroughReview()
  const confirms = requests('confirm')
  expect(confirms).toHaveLength(2)
  expect(confirms[1][0]).toMatchObject({
    ...profile,
    body: { identifier, action: 'install', review_token: 'fixture_token_resumed', acknowledgements: ['network-access'] }
  })
  expect(requests('review')).toHaveLength(2)
  expectNoStatusReads()
})

it.each(['remount', 'profile', 'connectionId'] as const)(
  'after %s, an unknown outcome is reviewed again instead of replaying its confirmation',
  async transition => {
    confirmResponse = { ok: false, error: { code: 'outcome_unknown', message: 'Response lost' } }
    const view = setup()
    await confirmInstall()
    await screen.findByRole('button', { name: 'Recover original operation' })

    if (transition === 'remount') {
      view.unmount()
      setup()
    } else {
      const other = { ...profile, [transition]: 'other' }
      view.rerender(
        <QueryClientProvider client={queryClient}>
          <SkillCatalog profile={other} renderInstalledDetail={() => null} skills={[]} />
        </QueryClientProvider>
      )
      await teamCard()
      expect(screen.queryByRole('dialog', { name: 'Review install' })).toBeNull()
      view.rerender(
        <QueryClientProvider client={queryClient}>
          <SkillCatalog profile={profile} renderInstalledDetail={() => null} skills={[]} />
        </QueryClientProvider>
      )
    }

    fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
    await screen.findByRole('button', { name: 'Confirm install' })
    expect(requests('review')).toHaveLength(2)
    expect(requests('review')[1][0]).toMatchObject(profile)
    expect(requests('confirm')).toHaveLength(1)
    expectNoStatusReads()
  }
)

it.each(['pending', 'unknown'] as const)(
  'keeps a %s outcome visible without status polling and resumes it only through review',
  async state => {
    confirmResponse = { ...completed, state, outcome: null }
    setup()
    await confirmInstall()
    const dialog = await screen.findByRole('dialog', { name: 'Review install' })
    await within(dialog).findByText(state === 'pending' ? 'Operation pending' : 'Outcome unknown', {
      selector: '[role="status"]'
    })
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 50))
    })
    expect(within(dialog).queryByRole('button', { name: 'Confirm install' })).toBeNull()
    expectNoStatusReads()
    await resumeThroughReview()
    expect(requests('review')).toHaveLength(2)
    expect(requests('confirm')).toHaveLength(2)
    expectNoStatusReads()
  }
)

it('keeps a confirmation that settles after unmount bound to its original profile', async () => {
  let resolve!: (value: unknown) => void
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) =>
    request.path.endsWith('/confirm')
      ? new Promise(done => {
          resolve = done
        })
      : original(request)
  )
  const view = setup()
  await confirmInstall()
  await waitFor(() => expect(resolve).toBeTruthy())
  view.unmount()
  await act(async () => resolve({ ...completed, state: 'unknown', outcome: null }))
  expect(Object.entries($providerActions.get()).filter(([, value]) => value)).toEqual([
    [
      expect.stringContaining('alice'),
      expect.objectContaining({ busy: false, operation: expect.objectContaining({ state: 'unknown' }) })
    ]
  ])
  const [detached] = Object.values($providerActions.get())
  expect(detached?.review).toBeUndefined()
  expect(detached).not.toHaveProperty('acknowledgements')
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  await screen.findByRole('button', { name: 'Confirm install' })
  expect(requests('review')).toHaveLength(2)
  expect(requests('confirm')).toHaveLength(1)
  expect(requests('confirm')[0][0]).toMatchObject(profile)
  expectNoStatusReads()
})

it('shows a terminal outcome at once without reading operation status', async () => {
  setup()
  await confirmInstall()
  await screen.findByText('installed', { selector: '[role="status"]' })
  expect(screen.queryByRole('button', { name: 'Recover original operation' })).toBeNull()
  expect(requests('confirm')).toHaveLength(1)
  expectNoStatusReads()
})

it.each([
  { reason: 'preview incomplete', delta: { preview_complete: false } },
  { reason: 'scan incomplete', delta: { scan: { ...review.scan, complete: false } } },
  { reason: 'unshown acknowledgement', delta: { acknowledgements_required: ['unshown-finding'] } },
  { reason: 'duplicate required ids', delta: { acknowledgements_required: ['network-access', 'network-access'] } },
  {
    reason: 'duplicate finding ids',
    delta: { scan: { ...review.scan, findings: [...review.scan.findings, ...review.scan.findings] } }
  },
  {
    reason: 'duplicate finding hides a required id',
    delta: {
      acknowledgements_required: ['network-access', 'other-finding'],
      scan: { ...review.scan, findings: [...review.scan.findings, ...review.scan.findings] }
    }
  },
  {
    reason: 'duplicate ids in both sets',
    delta: {
      acknowledgements_required: ['network-access', 'network-access'],
      scan: { ...review.scan, findings: [...review.scan.findings, ...review.scan.findings] }
    }
  },
  { reason: 'missing token', delta: { review_token: null } },
  { reason: 'not confirmable', delta: { confirmable: false } },
  { reason: 'missing version', delta: { version: null } },
  { reason: 'missing digest', delta: { content_digest: null } },
  { reason: 'missing policy revision', delta: { policy_revision: null } },
  { reason: 'missing expiry', delta: { expires_at_ms: null } }
])('offers no confirmation for an incomplete plan: $reason', async ({ delta }) => {
  reviewResponse = { ...review, ...delta }
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  await screen.findByText('The review is incomplete or the provider policy does not allow confirmation.')
  expect(screen.queryByRole('button', { name: 'Confirm install' })).toBeNull()
  expect(api.mock.calls.some(([request]) => request.path.endsWith('/confirm'))).toBe(false)
})

it('keeps confirmation disabled after acknowledging an expired review', async () => {
  reviewResponse = { ...review, expires_at_ms: 1 }
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  fireEvent.click(await screen.findByRole('checkbox'))
  const confirm = screen.getByRole<HTMLButtonElement>('button', { name: 'Confirm install' })
  expect(confirm.disabled).toBe(true)
  fireEvent.click(confirm)
  expect(api.mock.calls.some(([request]) => request.path.endsWith('/confirm'))).toBe(false)
})

it('does not carry a foreign response into the requested review', async () => {
  reviewResponse = { ...review, identifier: 'foreign-source:item' }
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  await screen.findByRole('alert')
  expect(screen.queryByRole('button', { name: 'Confirm install' })).toBeNull()
})

it('replaces the inspector with the review instead of stacking two dialogs', async () => {
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Example skill' }))
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Install Example skill' }))
  await screen.findByRole('button', { name: 'Confirm install' })
  expect(window.document.querySelectorAll('[role="dialog"]')).toHaveLength(1)
})

it('keeps one working provider visible when another source fails', async () => {
  const other = { ...source, id: source.id.replace('team', 'other'), label: 'Other team' }
  api.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith('/official')) {
      return { skills: [], provider_sources: [source, other] }
    }

    if (path.includes('/search')) {
      if (new URL(path, 'http://fixture').searchParams.get('source') === other.id) {
        throw new Error('Other source offline')
      }

      return search
    }

    throw new Error('Unexpected request')
  })
  setup()
  await screen.findByText('Other source offline')
  expect(screen.getAllByRole('article').some(article => article.textContent?.includes('Team skills'))).toBe(true)
})

it('keeps a same-named public card visible beside a team install', async () => {
  setup([
    {
      name: 'Example skill',
      description: 'Managed',
      category: '',
      enabled: true,
      provenance: 'provider',
      provider: search.results[0].provider,
      identifier,
      target_relative_path: 'team/example',
      installed_version: '1',
      latest_version: '2',
      managed_state: 'installed',
      installation_revision: 'r1',
      actions: ['update', 'uninstall']
    } as SkillInfo
  ])
  await teamCard()
  expect(screen.getAllByRole('article')).toHaveLength(2)
})

it.each(['review_changed', 'review_expired', 'ownership_conflict'])(
  '%s clears all old consent and requests a new review',
  async code => {
    setup()
    fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
    fireEvent.click(await screen.findByRole('checkbox'))
    confirmResponse = { ok: false, error: { code, message: 'Review again' } }
    fireEvent.click(screen.getByRole('button', { name: 'Confirm install' }))
    await screen.findByText('This review is no longer current. Close it and request a new review.')
    expect(screen.queryByRole('checkbox')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Recover original operation' })).toBeNull()
  }
)

it('never accepts another item operation as the confirmation result', async () => {
  confirmResponse = { ...completed, identifier: 'other:item' }
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  fireEvent.click(await screen.findByRole('checkbox'))
  fireEvent.click(screen.getByRole('button', { name: 'Confirm install' }))
  await screen.findByRole('alert')
  expect(screen.queryByText('installed', { selector: '[role="status"]' })).toBeNull()
  expect(screen.getByRole('button', { name: 'Recover original operation' })).toBeTruthy()
})

it('never accepts a resumed confirmation for another item', async () => {
  confirmResponse = { ...completed, state: 'pending', outcome: null }
  setup()
  await confirmInstall()
  reviewResponse = { ...review, review_token: 'fixture_token_resumed' }
  fireEvent.click(await screen.findByRole('button', { name: 'Recover original operation' }))
  fireEvent.click(await screen.findByRole('checkbox'))
  confirmResponse = { ...completed, identifier: 'other:item' }
  fireEvent.click(screen.getByRole('button', { name: 'Confirm install' }))
  await screen.findByText('invalid_response')
  expect(screen.queryByText('installed', { selector: '[role="status"]' })).toBeNull()
})

it('reopening a closed unknown outcome asks the provider for a fresh review', async () => {
  confirmResponse = { ok: false, error: { code: 'outcome_unknown', message: 'Response lost' } }
  setup()
  await confirmInstall()
  await screen.findByRole('button', { name: 'Recover original operation' })
  fireEvent.click(screen.getAllByRole('button', { name: 'Close' })[0])
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  await screen.findByRole('button', { name: 'Confirm install' })
  expect(requests('review')).toHaveLength(2)
  expect(requests('confirm')).toHaveLength(1)
})

it('keeps local deletion unavailable while descriptor bootstrap is still pending', async () => {
  api.mockImplementation(() => new Promise(() => undefined))
  setup([
    {
      name: 'Managed',
      description: '',
      category: '',
      enabled: true,
      provenance: 'provider',
      provider: search.results[0].provider,
      identifier,
      target_relative_path: 'team/example',
      installed_version: '1',
      latest_version: '1',
      managed_state: 'installed',
      installation_revision: 'r1',
      actions: ['uninstall']
    } as SkillInfo
  ])
  fireEvent.click(screen.getByRole('button', { name: 'Managed' }))
  expect(screen.getByRole('status').textContent).toBe('Loading capabilities...')
  expect(screen.queryByText('Local delete Managed')).toBeNull()
})

it.each(['official', 'hub'] as const)(
  'waits for the pending %s bootstrap before settling managed details',
  async pending => {
    let release!: () => void
    const gate = new Promise<void>(resolve => {
      release = resolve
    })
    api.mockImplementation(async ({ path }: { path: string }) => {
      if (path.endsWith(pending === 'official' ? '/official' : '/sources')) {
        await gate
      }

      if (path.endsWith('/official')) {
        return stock
      }

      if (path.endsWith('/sources')) {
        return { sources: [], installed: {}, featured: [] }
      }

      if (path.endsWith('/updates')) {
        return { updates: [] }
      }
      throw new Error(`Unexpected request ${path}`)
    })
    const managed = {
      name: 'Managed',
      description: '',
      category: '',
      enabled: true,
      provenance: 'provider',
      provider: search.results[0].provider,
      identifier,
      target_relative_path: 'team/example',
      installed_version: '1',
      latest_version: '1',
      managed_state: 'installed',
      installation_revision: 'r1',
      actions: ['uninstall']
    } as SkillInfo
    setup([managed, { name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' }])
    fireEvent.click(screen.getByRole('button', { name: 'Managed' }))
    const dialog = screen.getByRole('dialog')
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 20))
    })
    expect(within(dialog).getByRole('status').textContent).toBe('Loading capabilities...')
    expect(within(dialog).queryByText('Local delete Managed')).toBeNull()
    await act(async () => release())
    await within(dialog).findByText('This source is unavailable. Your local skills are unchanged.')
    expect(within(dialog).queryByText('Local delete Managed')).toBeNull()
  }
)

it('keeps generic row actions unavailable during descriptor bootstrap', async () => {
  api.mockImplementation(() => new Promise(() => undefined))
  const managed = {
    name: 'Managed',
    description: '',
    category: '',
    enabled: true,
    provenance: 'provider',
    provider: search.results[0].provider,
    identifier,
    target_relative_path: 'team/example',
    installed_version: '1',
    latest_version: '1',
    managed_state: 'installed',
    installation_revision: 'r1',
    actions: ['uninstall']
  } as SkillInfo
  render(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog
        profile={profile}
        renderInstalledAction={() => <button>Generic row delete</button>}
        renderInstalledDetail={() => null}
        renderManagedToggle={skill => <button>Toggle {skill.name}</button>}
        skills={[managed]}
      />
    </QueryClientProvider>
  )
  expect(screen.queryByRole('button', { name: 'Generic row delete' })).toBeNull()
  // The agent's enable switch is a preference, not a source action: it does not wait for the descriptor.
  expect(screen.getByRole('button', { name: 'Toggle Managed' })).toBeTruthy()
})

it.each(['hidden', 'failed'] as const)('settles managed details when provider bootstrap is %s', async scenario => {
  api.mockImplementation(async ({ path }: { path: string }) => {
    expect(path).toBe('/api/skills/hub/official')

    if (scenario === 'failed') {
      throw new Error('Bootstrap offline')
    }

    // Core omits hidden descriptors but still projects installed managed rows.
    return stock
  })
  setup([
    {
      name: 'Managed',
      description: '',
      category: '',
      enabled: true,
      provenance: 'provider',
      provider: search.results[0].provider,
      identifier,
      target_relative_path: 'team/example',
      installed_version: '1',
      latest_version: '1',
      managed_state: 'installed',
      installation_revision: 'r1',
      actions: ['uninstall']
    } as SkillInfo
  ])
  fireEvent.click(screen.getByRole('button', { name: 'Managed' }))
  const dialog = screen.getByRole('dialog')
  await within(dialog).findByText('This source is unavailable. Your local skills are unchanged.')
  expect(within(dialog).queryByText('Loading capabilities...')).toBeNull()
  expect(within(dialog).queryByText('Local delete Managed')).toBeNull()
  expect(api.mock.calls.map(([request]) => request.path)).toEqual(['/api/skills/hub/official'])
})

it('treats a disabled provider install as a normal local skill with no provider requests', async () => {
  api.mockResolvedValue(stock)
  setup([{ name: 'Local remainder', description: '', category: '', enabled: true, provenance: 'agent' }])
  fireEvent.click(screen.getByRole('button', { name: 'Local remainder' }))
  expect(screen.getByText('Local delete Local remainder')).toBeTruthy()
  expect(api.mock.calls.map(([request]) => request.path)).toEqual(['/api/skills/hub/official'])
})

it('never mistakes a provider partial failure for an empty library', async () => {
  searchResponse = {
    ...search,
    results: [],
    provider_errors: [{ source: source.id, code: 'provider_unavailable', message: 'Source offline' }]
  }
  setup()
  await screen.findByText('Source offline')
  expect(screen.queryByText('This source has no matching skills.')).toBeNull()
})

it('bootstraps descriptors from an already requested hub response', async () => {
  api.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith('/official')) {
      return stock
    }

    if (path.endsWith('/sources')) {
      return { sources: [source], installed: {}, featured: [] }
    }

    if (path.endsWith('/updates')) {
      return { updates: [] }
    }

    if (path.includes('/search')) {
      return search
    }
    throw new Error(`Unexpected request ${path}`)
  })
  setup([{ name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' }])
  await teamCard()
  expect(api.mock.calls.filter(([request]) => request.path.endsWith('/sources'))).toHaveLength(1)
})

it('keeps hub identity when a same-named team row follows the local hub row', async () => {
  queryClient.setQueryData(
    ['public-catalog', 'skills'],
    parseCatalog('skills', [
      {
        name: 'Example skill',
        description: 'Hub catalog',
        source: 'github',
        identifier: 'github:org/example',
        installIdentifier: 'github:org/example'
      }
    ])
  )
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) =>
    request.path.endsWith('/sources')
      ? Promise.resolve({
          sources: [source],
          installed: { 'github:org/example': { name: 'Example skill' } },
          featured: []
        })
      : original(request)
  )
  setup([
    { name: 'Example skill', description: 'Hub bytes', category: '', enabled: true, provenance: 'hub' },
    {
      name: 'Example skill',
      description: 'Managed',
      category: '',
      enabled: true,
      provenance: 'provider',
      provider: search.results[0].provider,
      identifier,
      target_relative_path: 'team/example',
      installed_version: '1',
      latest_version: '2',
      managed_state: 'installed',
      installation_revision: 'r1',
      actions: ['update', 'uninstall']
    } as SkillInfo
  ])
  await teamCard()
  await waitFor(() => expect(api.mock.calls.some(([request]) => request.path.endsWith('/sources'))).toBe(true))
  expect(screen.getAllByRole('article')).toHaveLength(2)
  expect(screen.getAllByRole('article').some(article => article.textContent?.includes('Hub catalog'))).toBe(true)
})

it('shows an empty ready library without a failure alert', async () => {
  searchResponse = { results: [], next_cursor: null }
  setup()
  await screen.findByText('This source has no matching skills.')
  expect(screen.queryByRole('alert')).toBeNull()
})

it('keeps a pending confirmation on screen without reading operation status', async () => {
  confirmResponse = { ...completed, state: 'pending', outcome: null, message: 'Waiting for the provider.' }
  setup()
  await confirmInstall()
  await screen.findByText('Waiting for the provider.')
  expect(screen.getByRole('button', { name: 'Recover original operation' })).toBeTruthy()
  expect(requests('confirm')).toHaveLength(1)
  expect(requests('confirm')[0][0]).toMatchObject(profile)
  expectNoStatusReads()
})

it.each(['connectionId', 'profile'] as const)('drops a pending review on %s switch', async field => {
  let resolve!: (value: unknown) => void
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) =>
    request.path.endsWith('/review')
      ? new Promise(done => {
          resolve = done
        })
      : original(request)
  )
  const view = setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  await waitFor(() => expect(resolve).toBeTruthy())
  view.rerender(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog profile={{ ...profile, [field]: 'other' }} renderInstalledDetail={() => null} skills={[]} />
    </QueryClientProvider>
  )
  await act(async () => resolve(review))
  expect(screen.queryByRole('dialog', { name: 'Review install' })).toBeNull()
  expect(api.mock.calls.some(([request]) => request.path.endsWith('/confirm'))).toBe(false)
})

it('drops a late provider response when the connection changes', async () => {
  let resolve!: (value: unknown) => void
  api.mockImplementation(({ path, connectionId }: { path: string; connectionId: string }) => {
    if (path === '/api/skills/hub/official') {
      return connectionId === 'local'
        ? new Promise(done => {
            resolve = done
          })
        : Promise.resolve(stock)
    }
    throw new Error('Unexpected request')
  })
  const view = setup()
  await waitFor(() => expect(resolve).toBeTruthy())
  view.rerender(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog
        profile={{ connectionId: 'remote', profile: 'alice' }}
        renderInstalledDetail={() => null}
        skills={[]}
      />
    </QueryClientProvider>
  )
  await act(async () => resolve(official))
  expect(screen.queryByText('Team skills')).toBeNull()
  expect(api.mock.calls.filter(([request]) => request.path.includes('/search'))).toHaveLength(0)
})

it('providerless refresh removes cached hub descriptors after disable', async () => {
  setup([{ name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' }])
  await teamCard()
  await act(async () => {
    queryClient.setQueryData(['official-skills', 'local::alice'], stock)
  })
  await waitFor(() => expect(screen.queryByText('Team skills')).toBeNull())
  expect(screen.queryByRole('button', { name: 'Team skills' })).toBeNull()
})

it('a delayed pre-disable hub reply cannot resurrect a source the newer official reply retired', async () => {
  let resolveHub!: (value: unknown) => void
  let disabled = false
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) => {
    if (request.path.endsWith('/sources')) {
      return new Promise(done => {
        resolveHub = done
      })
    }

    if (request.path.endsWith('/official')) {
      return Promise.resolve(disabled ? stock : official)
    }

    return original(request)
  })
  setup([{ name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' }])
  await teamCard()
  await waitFor(() => expect(resolveHub).toBeTruthy())
  disabled = true
  await act(async () => {
    await queryClient.invalidateQueries({ queryKey: ['official-skills'] })
  })
  await waitFor(() => expect(screen.queryByText('Team skills')).toBeNull())
  const searches = api.mock.calls.filter(([request]) => request.path.includes('/search')).length
  await act(async () => resolveHub({ sources: [source], installed: {}, featured: [] }))
  await act(async () => {
    await new Promise(done => setTimeout(done, 20))
  })
  expect(screen.queryByText('Team skills')).toBeNull()
  expect(api.mock.calls.filter(([request]) => request.path.includes('/search'))).toHaveLength(searches)
})

it('retires the source facet selection together with the descriptor', async () => {
  setup([{ name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' }])
  await teamCard()
  fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  fireEvent.click(screen.getByRole('button', { name: 'Team skills', pressed: false }))
  expect(screen.getAllByRole('article')).toHaveLength(1)
  await act(async () => {
    queryClient.setQueryData(['official-skills', 'local::alice'], stock)
  })
  await waitFor(() => expect(screen.queryAllByText('Team skills')).toHaveLength(0))
  expect(screen.queryByText('No matches')).toBeNull()
  expect(screen.getAllByRole('article').some(article => article.textContent?.includes('Public lookalike'))).toBe(true)
})

const hubSkills: SkillInfo[] = [{ name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' }]

/** Both bootstraps advertise the provider until a refresh of `origin` retires it. */
const retireVia = async (origin: 'official' | 'hub') => {
  let disabled = false
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) => {
    if (request.path.endsWith('/official')) {
      return Promise.resolve(disabled ? stock : official)
    }

    if (request.path.endsWith('/sources')) {
      return Promise.resolve({ sources: disabled ? [] : [source], installed: {}, featured: [] })
    }

    return original(request)
  })
  const view = setup(hubSkills)
  await teamCard()
  disabled = true
  await act(async () => {
    await queryClient.invalidateQueries({
      queryKey: [origin === 'official' ? 'official-skills' : 'skill-hub-sources', 'local::alice']
    })
  })
  await waitFor(() => expect(screen.queryByText('Team skills')).toBeNull())

  return view
}

const settle = () =>
  act(async () => {
    await new Promise(done => setTimeout(done, 20))
  })

it.each(['official', 'hub'] as const)(
  'remount within freshness keeps a source retired by the %s refresh retired',
  async origin => {
    const view = await retireVia(origin)
    const requests = api.mock.calls.length
    view.unmount()
    setup(hubSkills)
    await settle()
    expect(api.mock.calls).toHaveLength(requests)
    expect(screen.queryByText('Team skills')).toBeNull()
  }
)

it.each(['official', 'hub'] as const)(
  'a connection round trip keeps a source retired by the %s refresh retired',
  async origin => {
    const view = await retireVia(origin)
    const remote = { connectionId: 'remote', profile: 'alice' }
    view.rerender(
      <QueryClientProvider client={queryClient}>
        <SkillCatalog profile={remote} renderInstalledDetail={() => null} skills={hubSkills} />
      </QueryClientProvider>
    )
    await waitFor(() =>
      expect(
        api.mock.calls.filter(([request]) => request.connectionId === 'remote' && request.path.endsWith('/sources'))
      ).toHaveLength(1)
    )
    await settle()
    const requests = api.mock.calls.length
    view.rerender(
      <QueryClientProvider client={queryClient}>
        <SkillCatalog profile={profile} renderInstalledDetail={() => null} skills={hubSkills} />
      </QueryClientProvider>
    )
    await settle()
    expect(api.mock.calls).toHaveLength(requests)
    expect(api.mock.calls.filter(([request]) => request.path.includes('/search'))).toHaveLength(1)
    expect(screen.queryByText('Team skills')).toBeNull()
  }
)

it.each(['official', 'hub'] as const)(
  'a pre-disable %s reply landing after a remount cannot resurrect the retired source',
  async delayed => {
    let land!: (body: unknown) => void
    let disabled = false
    const original = api.getMockImplementation()!
    api.mockImplementation((request: { path: string }) => {
      const origin = request.path.endsWith('/official')
        ? 'official'
        : request.path.endsWith('/sources')
          ? 'hub'
          : undefined

      if (origin === delayed && !disabled) {
        return new Promise(done => {
          land = done
        })
      }

      if (origin === 'official') {
        return Promise.resolve(disabled ? stock : official)
      }

      if (origin === 'hub') {
        return Promise.resolve({ sources: disabled ? [] : [source], installed: {}, featured: [] })
      }

      return original(request)
    })
    const view = setup(hubSkills)
    await teamCard()
    await waitFor(() => expect(land).toBeTruthy())
    disabled = true
    await act(async () => {
      await queryClient.invalidateQueries({
        queryKey: [delayed === 'official' ? 'skill-hub-sources' : 'official-skills', 'local::alice']
      })
    })
    await waitFor(() => expect(screen.queryByText('Team skills')).toBeNull())
    const requests = api.mock.calls.length
    view.unmount()
    await act(async () => land(delayed === 'official' ? official : { sources: [source], installed: {}, featured: [] }))
    setup(hubSkills)
    await settle()
    expect(api.mock.calls).toHaveLength(requests)
    expect(screen.queryByText('Team skills')).toBeNull()
  }
)

const disableThenEnable = async (enabled: unknown = official) => {
  await act(async () => {
    queryClient.setQueryData(['official-skills', 'local::alice'], stock)
  })
  await waitFor(() => expect(screen.queryAllByText('Team skills')).toHaveLength(0))
  await act(async () => {
    queryClient.setQueryData(['official-skills', 'local::alice'], enabled)
  })
}

const searchCalls = () => api.mock.calls.filter(([request]) => request.path.includes('/search'))

it('re-enable refetches a source instead of restoring its pre-disable pages', async () => {
  setup()
  await teamCard()
  const count = searchCalls().length
  searchResponse = { results: [], next_cursor: null }
  await disableThenEnable()
  await waitFor(() => expect(searchCalls().length).toBeGreaterThan(count))
  await screen.findByText('This source has no matching skills.')
  expect(screen.queryAllByText('Team skills')).toHaveLength(0)
})

it('re-enable after paging starts from a fresh first page', async () => {
  setup()
  await teamCard()
  fireEvent.click(await screen.findByRole('button', { name: 'Load more Team skills' }))
  await screen.findByRole('button', { name: pageTwo.results[0].name })
  const before = searchCalls().length
  await disableThenEnable()
  await waitFor(() => expect(searchCalls().length).toBe(before + 1))
  expect(new URL(searchCalls()[before][0].path, 'http://fixture').searchParams.has('cursor')).toBe(false)
  await teamCard()
  expect(screen.queryByRole('button', { name: pageTwo.results[0].name })).toBeNull()
  expect(screen.getByRole('button', { name: 'Load more Team skills' })).toBeTruthy()
})

it('re-enable refetches the preview instead of serving the pre-disable one', async () => {
  setup()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Example skill' }))
  await screen.findByText(/Follow the approved plan/)
  fireEvent.click(screen.getAllByRole('button', { name: 'Close' })[0])
  await disableThenEnable()
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Example skill' }))
  await screen.findByText(/Follow the approved plan/)
  expect(api.mock.calls.filter(([request]) => request.path.includes('/preview'))).toHaveLength(2)
})

it('a replacement owner never inherits the retired source pages', async () => {
  const replacement = {
    ...source,
    id: source.id.replace(source.id.split('.')[1], 'b'.repeat(64)),
    provider: { ...source.provider, plugin_id: 'replacement-owner' }
  }
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) => {
    if (
      request.path.includes('/search') &&
      new URL(request.path, 'http://fixture').searchParams.get('source') === replacement.id
    ) {
      return Promise.resolve({
        results: [
          {
            ...search.results[0],
            name: 'Replacement skill',
            source: replacement.id,
            identifier: `${replacement.id}:replacement-skill`,
            provider: { ...search.results[0].provider, plugin_id: 'replacement-owner' }
          }
        ],
        next_cursor: null
      })
    }

    return original(request)
  })
  setup()
  await teamCard()
  await disableThenEnable({ skills: [], provider_sources: [replacement] })
  await screen.findByRole('button', { name: 'Replacement skill' })
  expect(screen.getAllByRole('article').filter(article => article.textContent?.includes('Team skills'))).toHaveLength(1)
  expect(
    screen
      .getAllByRole('article')
      .some(article => article.textContent?.includes('Team skills') && article.textContent.includes('Example skill'))
  ).toBe(false)
  const searched = searchCalls().map(([request]) => new URL(request.path, 'http://fixture').searchParams.get('source'))
  expect(searched.filter(id => id === source.id)).toHaveLength(1)
  expect(searched.at(-1)).toBe(replacement.id)
})

it('retry refreshes an unavailable source discovered only through the hub response', async () => {
  let ready = false
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) => {
    if (request.path.endsWith('/official')) {
      return Promise.resolve(stock)
    }

    if (request.path.endsWith('/sources')) {
      return Promise.resolve({
        sources: [{ ...source, state: ready ? 'ready' : 'unavailable' }],
        installed: {},
        featured: []
      })
    }

    return original(request)
  })
  setup([{ name: 'Hub skill', description: '', category: '', enabled: true, provenance: 'hub' }])
  await screen.findByText(/This source is unavailable/)
  ready = true
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
  await waitFor(() => expect(api.mock.calls.filter(([request]) => request.path.endsWith('/sources'))).toHaveLength(2))
  await teamCard()
  expect(api.mock.calls.filter(([request]) => request.path.endsWith('/official'))).toHaveLength(1)
})

it('retry refreshes an unavailable source published by the official response', async () => {
  let ready = false
  api.mockImplementation(async () => ({
    skills: [],
    provider_sources: [{ ...source, state: ready ? 'ready' : 'unavailable' }]
  }))
  setup()
  await screen.findByText(/This source is unavailable/)
  ready = true
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
  await waitFor(() => expect(api.mock.calls.filter(([request]) => request.path.endsWith('/official'))).toHaveLength(2))
  expect(api.mock.calls.some(([request]) => request.path.endsWith('/sources'))).toBe(false)
})

it('lost response stays resumable across source disappearance and re-registration', async () => {
  confirmResponse = { ok: false, error: { code: 'outcome_unknown', message: 'Response lost' } }
  setup()
  await confirmInstall()
  await screen.findByRole('button', { name: 'Recover original operation' })
  await act(async () => {
    queryClient.setQueryData(['official-skills', 'local::alice'], stock)
  })
  await act(async () => {
    queryClient.setQueryData(['official-skills', 'local::alice'], official)
  })
  await resumeThroughReview()
  const confirms = requests('confirm')
  expect(confirms).toHaveLength(2)
  expect(confirms[1][0].body.review_token).toBe('fixture_token_resumed')
})

it('no-provider hub profile preserves the original local action and request payloads', async () => {
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) => {
    if (request.path.endsWith('/official')) {
      return Promise.resolve(stock)
    }

    if (request.path.endsWith('/sources')) {
      return Promise.resolve({ sources: [], installed: { 'github:org/local': { name: 'Local hub' } }, featured: [] })
    }

    return original(request)
  })
  setup([{ name: 'Local hub', description: '', category: '', enabled: true, provenance: 'hub' }])
  await waitFor(() => expect(api.mock.calls).toHaveLength(3))
  fireEvent.click(screen.getByRole('button', { name: 'Local hub' }))
  expect(screen.getByText('Local delete Local hub')).toBeTruthy()
  expect(api.mock.calls.map(([request]) => request.path).sort()).toEqual([
    '/api/skills/hub/official',
    '/api/skills/hub/sources',
    '/api/skills/hub/updates'
  ])
})

it('closing a pending operation then reviewing another item never shows the prior outcome', async () => {
  confirmResponse = { ...completed, state: 'pending', outcome: null }
  setup()
  await confirmInstall()
  await screen.findByRole('button', { name: 'Recover original operation' })
  fireEvent.click(screen.getAllByRole('button', { name: 'Close' })[0])
  fireEvent.click(screen.getByRole('button', { name: 'Load more Team skills' }))
  const second = await screen.findByRole('button', { name: pageTwo.results[0].name })
  const secondCard = second.closest('article')!
  reviewResponse = { ...review, identifier: pageTwo.results[0].identifier }
  fireEvent.click(within(secondCard).getByRole('button', { name: `Install ${pageTwo.results[0].name}` }))
  await screen.findByRole('button', { name: 'Confirm install' })
  expect(screen.queryByRole('alert')).toBeNull()
  expect(screen.queryByText('Operation pending')).toBeNull()
  expectNoStatusReads()
})

// The provider `installed` row is a bounded local read: `latest_version` is null and the
// generic `update` offer is present. Only the `/hub/updates` check rows know whether a
// newer version exists, so they decide the update offer and the Update badge.
function managedAtLatest(): SkillInfo {
  return {
    name: 'Example skill',
    description: 'Managed',
    category: 'uncategorized',
    enabled: true,
    provenance: 'provider',
    provider: { ...search.results[0].provider, managed_state: 'installed', actions: ['update', 'uninstall'] },
    identifier,
    target_relative_path: 'example-skill',
    installed_version: '1',
    latest_version: null,
    managed_state: 'installed',
    installation_revision: 'r1',
    actions: ['update', 'uninstall']
  } as SkillInfo
}

async function checkRequested() {
  await waitFor(() => expect(api.mock.calls.some(([request]) => request.path === '/api/skills/hub/updates')).toBe(true))
}

function expectUninstallOnly(surface: HTMLElement) {
  expect(within(surface).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
  expect(within(surface).queryByRole('button', { name: 'Review update' })).toBeNull()
  expect(within(surface).queryByText('Update')).toBeNull()
}

it.each(['unjoined', 'unsupported', 'positive'])(
  'waits for a checked update despite advertised search actions: %s',
  async scenario => {
    const item = search.results[0]
    searchResponse = {
      ...search,
      results: [
        { ...item, provider: { ...item.provider, managed_state: 'installed', actions: ['update', 'uninstall'] } }
      ]
    }
    const original = api.getMockImplementation()!
    let answer!: (result: unknown) => void
    api.mockImplementation(request =>
      request.path.endsWith('/updates')
        ? new Promise(resolve => {
            answer = resolve
          })
        : original(request)
    )
    const page = (pending: boolean, skills: SkillInfo[]) => (
      <QueryClientProvider client={queryClient}>
        <SkillCatalog installedPending={pending} profile={profile} renderInstalledDetail={() => null} skills={skills} />
      </QueryClientProvider>
    )
    const view = render(page(scenario !== 'unjoined', []))
    const card = await teamCard()
    expectUninstallOnly(card)
    fireEvent.click(within(card).getByRole('button', { name: 'Example skill' }))
    const detail = await screen.findByRole('dialog')
    expectUninstallOnly(detail)
    expect(requests('updates')).toHaveLength(0)
    expect(requests('review')).toHaveLength(0)

    if (scenario === 'unjoined') {
      return
    }

    view.rerender(page(false, [managedAtLatest()]))
    await checkRequested()
    expectUninstallOnly(detail)
    expect(requests('review')).toHaveLength(0)
    fireEvent.click(within(detail).getAllByRole('button', { name: 'Close' })[0])
    expectUninstallOnly(await teamCard())

    if (scenario === 'unsupported') {
      await act(async () =>
        answer({
          updates: [],
          provider_errors: [{ source: source.id, code: 'unsupported', message: 'Unsupported check.' }]
        })
      )
      await screen.findByText('Unsupported check.')
      expectUninstallOnly(await teamCard())
      expect(requests('review')).toHaveLength(0)
      return
    }

    reviewResponse = { ...review, action: 'update', version: '2' }
    await act(async () => answer(updatesReady))
    const joined = await teamCard()
    await within(joined).findByText('Update')
    expect(within(joined).getByRole('button', { name: 'Review update' })).toBeTruthy()
    fireEvent.click(within(joined).getByRole('button', { name: 'Example skill' }))
    fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Review update' }))
    await screen.findByRole('button', { name: 'Confirm update' })
    expect(requests('review').map(([request]) => request.body)).toEqual([
      { identifier, action: 'update', version: '2' }
    ])
  }
)

it('offers no update for a managed install the provider check reports current', async () => {
  setup([managedAtLatest()])
  const card = await teamCard()
  await checkRequested()
  await waitFor(() => expect(within(card).queryByRole('button', { name: 'Review update' })).toBeNull())
  expect(within(card).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
  expect(within(card).queryByText('Update')).toBeNull()
  fireEvent.click(within(card).getByRole('button', { name: 'Example skill' }))
  const dialog = screen.getByRole('dialog')
  await within(dialog).findByText('Installed')
  expect(within(dialog).queryByRole('button', { name: 'Review update' })).toBeNull()
  expect(within(dialog).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
  // Managed installs alone request the check: no hub skill was needed to start it.
  expect(api.mock.calls.filter(([request]) => request.path === '/api/skills/hub/updates')).toHaveLength(1)
})

it('offers the update the provider check reports and reviews its latest version', async () => {
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) =>
    request.path === '/api/skills/hub/updates' ? Promise.resolve(updatesReady) : original(request)
  )
  reviewResponse = { ...review, action: 'update' }
  setup([managedAtLatest()])
  const card = await teamCard()
  await within(card).findByText('Update')
  fireEvent.click(within(card).getByRole('button', { name: 'Review update' }))
  await screen.findByRole('dialog', { name: 'Review update' })
  expect(api.mock.calls.find(([request]) => request.path === '/api/skills/hub/review')?.[0].body).toEqual({
    identifier,
    action: 'update',
    version: '2'
  })
})

it('retires a nullable check on inventory revision change and accepts a fresh offer', async () => {
  const row = { ...updatesReady.updates[0], installed_version: null }
  answerUpdates({ updates: [row] })
  const view = setup([managedAtLatest()])
  await within(await teamCard()).findByText('Update')
  const updated = { ...managedAtLatest(), installed_version: '2', installation_revision: 'r2' }
  view.rerender(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog profile={profile} renderInstalledDetail={() => null} skills={[updated]} />
    </QueryClientProvider>
  )
  expectUninstallOnly(await teamCard())
  expect(requests('updates')).toHaveLength(1)
  expect(requests('confirm')).toHaveLength(0)

  answerUpdates({ updates: [{ ...row, installation_revision: 'r2', latest_version: '3' }] })
  await act(async () => {
    await queryClient.invalidateQueries({ queryKey: ['skill-hub-sources', 'updates'] })
  })
  reviewResponse = { ...review, action: 'update', version: '3' }
  fireEvent.click(await within(await teamCard()).findByRole('button', { name: 'Review update' }))
  await screen.findByRole('button', { name: 'Confirm update' })
  expect(requests('review')[0][0].body).toEqual({ identifier, action: 'update', version: '3' })
})

// After the update settles the installed list reads the new version while the cached check row
// still names the old one. That row is stale, and the re-check may be slow, fail, or repeat it.
it.each(
  ['1', null].flatMap(installed_version =>
    ['still in flight', 'rejected', 'answering the same row again'].map(scenario => ({ installed_version, scenario }))
  )
)(
  'offers no update at the new version after a completed update while the re-check is $scenario (installed_version=$installed_version)',
  async ({ installed_version, scenario }) => {
    const original = api.getMockImplementation()!
    const first = { updates: [{ ...updatesReady.updates[0], installed_version }] }
    api.mockImplementation(async request => {
      if (!request.path.endsWith('/updates')) {
        return original(request)
      }
      if (requests('updates').length === 1) {
        return first
      }
      if (scenario === 'still in flight') {
        return new Promise<never>(() => undefined)
      }
      if (scenario === 'rejected') {
        throw new Error('429: Catalog provider is busy.')
      }
      return first
    })
    reviewResponse = { ...review, action: 'update', version: '2', installation_revision: 'r1' }
    confirmResponse = { ...completed, action: 'update', outcome: 'updated', installation_revision: 'r2' }
    const view = setup([managedAtLatest()])
    const card = await teamCard()
    await within(card).findByText('Update')
    fireEvent.click(within(card).getByRole('button', { name: 'Review update' }))
    const confirm = await screen.findByRole('button', { name: 'Confirm update' })
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(confirm)
    await screen.findByText('updated', { selector: '[role="status"]' })
    expect(requests('confirm')).toHaveLength(1)
    await waitFor(() => expect(requests('updates')).toHaveLength(2))
    fireEvent.click(within(screen.getByRole('dialog')).getAllByRole('button', { name: 'Close' }).pop()!)
    // The installed list refetched after the settle: the row now reads the version the check offered.
    view.rerender(
      <QueryClientProvider client={queryClient}>
        <SkillCatalog
          profile={profile}
          renderInstalledDetail={() => null}
          skills={[{ ...managedAtLatest(), installed_version: '2', installation_revision: 'r2' }]}
        />
      </QueryClientProvider>
    )
    await settle()
    expectUninstallOnly(await teamCard())
  }
)

it.each(['still in flight', 'request failed', 'source check failed'])(
  'offers no update while the provider check is unknown: %s',
  async scenario => {
    const original = api.getMockImplementation()!
    api.mockImplementation((request: { path: string }) =>
      request.path === '/api/skills/hub/updates'
        ? scenario === 'still in flight'
          ? new Promise<never>(() => undefined)
          : scenario === 'request failed'
            ? Promise.reject(new Error('Check offline'))
            : Promise.resolve({
                updates: [],
                provider_errors: [{ source: source.id, code: 'timeout', message: 'Catalog request timed out.' }]
              })
        : original(request)
    )
    setup([managedAtLatest()])
    const card = await teamCard()
    await checkRequested()
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 20))
    })
    expect(within(card).queryByRole('button', { name: 'Review update' })).toBeNull()
    expect(within(card).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
    expect(within(card).queryByText('Update')).toBeNull()
    fireEvent.click(within(card).getByRole('button', { name: 'Example skill' }))
    const dialog = screen.getByRole('dialog')
    await within(dialog).findByText('Installed')
    expect(within(dialog).queryByRole('button', { name: 'Review update' })).toBeNull()
    expect(within(dialog).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
  }
)

// A source whose check failed leaves its installs without a verdict, so a real update stays hidden.
// The answer must say so where the source's other notices live, with a retry that re-asks the check.
const sourceCheckFailed = {
  updates: [],
  provider_errors: [{ source: source.id, code: 'timeout', message: 'Catalog request timed out.' }]
}

it.each([
  sourceCheckFailed.provider_errors[0],
  { source: source.id, code: 'unsupported', message: 'Method is unsupported.' }
])(
  'shows a failed source check ($code) with retry, and the retry recovers the update the failure hid',
  async failure => {
    const original = api.getMockImplementation()!
    let checks = 0
    api.mockImplementation((request: { path: string }) =>
      request.path === '/api/skills/hub/updates'
        ? Promise.resolve(checks++ === 0 ? { updates: [], provider_errors: [failure] } : updatesReady)
        : original(request)
    )
    setup([managedAtLatest()])
    const card = await teamCard()
    const alert = await screen.findByRole('alert')
    expect(within(alert).getByText(source.label)).toBeTruthy()
    expect(within(alert).getByText(failure.message)).toBeTruthy()
    expect(within(card).queryByRole('button', { name: 'Review update' })).toBeNull()
    fireEvent.click(within(alert).getByRole('button', { name: 'Try again' }))
    await within(card).findByRole('button', { name: 'Review update' })
    expect(requests('updates')).toHaveLength(2)
    expect(screen.queryByRole('alert')).toBeNull()
  }
)

it.each(['initial', 'after partial success'])(
  'recovers a rejected managed check with one manual retry: %s',
  async scenario => {
    const other = {
      ...source,
      id: source.id.replace(source.id.split('.')[1], 'b'.repeat(64)),
      label: 'Other skills',
      searchable: false
    }
    const partial = scenario === 'after partial success'
    const original = api.getMockImplementation()!
    let retry = false
    api.mockImplementation(async request => {
      if (request.path.endsWith('/official')) {
        return { skills: [], provider_sources: [source, other] }
      }
      if (!request.path.endsWith('/updates')) {
        return original(request)
      }
      if (retry) {
        return { updates: [{ ...updatesReady.updates[0], latest_version: '3' }] }
      }
      if (partial && requests('updates').length === 1) {
        return {
          ...updatesReady,
          provider_errors: [{ source: other.id, code: 'unsupported', message: 'Unsupported check.' }]
        }
      }
      throw new Error('Offline check')
    })
    const second = {
      ...managedAtLatest(),
      identifier: `${other.id}:other`,
      name: 'Other skill',
      provider: { ...managedAtLatest().provider!, label: other.label }
    }
    setup([managedAtLatest(), second])
    const card = await teamCard()

    if (partial) {
      await within(card).findByText('Update')
      const notice = screen.getByRole('alert')
      expect(within(notice).getByText('Unsupported check.')).toBeTruthy()
      fireEvent.click(within(notice).getByRole('button', { name: 'Try again' }))
    }

    await screen.findByText('Couldn’t check for updates')
    const alert = screen.getByRole('alert')
    expect(screen.queryByText('Unsupported check.')).toBeNull()
    expectUninstallOnly(card)
    expect(requests('updates')).toHaveLength(partial ? 2 : 1)
    retry = true
    fireEvent.click(within(alert).getByRole('button', { name: 'Try again' }))
    await within(card).findByText('Update')
    expect(screen.queryByRole('alert')).toBeNull()
    expect(requests('updates')).toHaveLength(partial ? 3 : 2)
    expect(requests('review')).toHaveLength(0)
    reviewResponse = { ...review, action: 'update', version: '3' }
    fireEvent.click(within(card).getByRole('button', { name: 'Review update' }))
    await screen.findByRole('button', { name: 'Confirm update' })
    expect(requests('review')[0][0].body).toEqual({ identifier, action: 'update', version: '3' })
  }
)

it('keeps a rejected check scoped to managed installs, not another profile or a stock hub check', async () => {
  const original = api.getMockImplementation()!
  api.mockImplementation(request =>
    request.path.endsWith('/updates') ? Promise.reject(new Error('Offline check')) : original(request)
  )
  const view = setup([managedAtLatest()])
  await screen.findByText('Couldn’t check for updates')
  view.unmount()
  const other = setup([], { ...profile, profile: 'other' })
  await teamCard()
  expect(screen.queryByRole('alert')).toBeNull()
  expect(requests('updates')).toHaveLength(1)
  other.unmount()
  setup(hubSkills)
  await teamCard()
  await waitFor(() => expect(requests('updates')).toHaveLength(2))
  await settle()
  expect(screen.queryByRole('alert')).toBeNull()
  expect(requests('updates')).toHaveLength(2)
})

it('does not keep a check answer naming a failed source for the stale time: the next mount asks again', async () => {
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) =>
    request.path === '/api/skills/hub/updates' ? Promise.resolve(sourceCheckFailed) : original(request)
  )
  const view = setup([managedAtLatest()])
  await teamCard()
  await screen.findByRole('alert')
  expect(requests('updates')).toHaveLength(1)
  view.unmount()
  setup([managedAtLatest()])
  await teamCard()
  await waitFor(() => expect(requests('updates')).toHaveLength(2))
  await screen.findByRole('alert')
})

// A fresh install lands in the installed list before or after the check answers for it; the
// update offer waits for the verdict either way and appears only on update_available.
it('the check answers after the install refresh: offers the update only once it reports one', async () => {
  const original = api.getMockImplementation()!
  let answer: (value: unknown) => void = () => undefined
  api.mockImplementation((request: { path: string }) =>
    request.path === '/api/skills/hub/updates'
      ? new Promise(resolve => {
          answer = resolve
        })
      : original(request)
  )
  setup([managedAtLatest()])
  const card = await teamCard()
  await checkRequested()
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 20))
  })
  expect(within(card).queryByRole('button', { name: 'Review update' })).toBeNull()
  expect(within(card).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
  await act(async () => {
    answer(updatesReady)
  })
  await within(card).findByRole('button', { name: 'Review update' })
  await within(card).findByText('Update')
})

it('the check answers before the install refresh: the row reads its verdict at once', async () => {
  const original = api.getMockImplementation()!
  const answers = [{ updates: [] }, updatesReady]
  api.mockImplementation((request: { path: string }) =>
    request.path === '/api/skills/hub/updates'
      ? Promise.resolve(answers.length > 1 ? answers.shift() : answers[0])
      : original(request)
  )
  const view = setup(hubSkills)
  await teamCard()
  await checkRequested()
  // The installed list refreshes with the new managed row; its source-keyed check already answered.
  view.rerender(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog profile={profile} renderInstalledDetail={() => null} skills={[...hubSkills, managedAtLatest()]} />
    </QueryClientProvider>
  )
  const card = await teamCard()
  await within(card).findByRole('button', { name: 'Review update' })
  expect(within(card).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
  expect(api.mock.calls.filter(([request]) => request.path === '/api/skills/hub/updates')).toHaveLength(2)
})

it('does not request the check for managed installs until a provider source is ready', async () => {
  api.mockImplementation(async ({ path }: { path: string }) => {
    if (path === '/api/skills/hub/official') {
      return stock
    }
    throw new Error(`Unexpected request ${path}`)
  })
  setup([managedAtLatest()])
  await waitFor(() => expect(api).toHaveBeenCalledTimes(1))
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 20))
  })
  expect(api.mock.calls.map(([request]) => request.path)).toEqual(['/api/skills/hub/official'])
})

// The failure filter in `useProviderUpdates` keeps the check-failure path to the sources whose
// installs it checked. A failed row naming any other source is not this profile's concern: no
// alert, and the answer is kept for the stale time like a clean one.
const failedRow = (id: string) => ({
  updates: [],
  provider_errors: [{ source: id, code: 'timeout', message: 'Catalog request timed out.' }]
})
const answerUpdates = (body: unknown) => {
  const original = api.getMockImplementation()!
  api.mockImplementation((request: { path: string }) =>
    request.path === '/api/skills/hub/updates' ? Promise.resolve(body) : original(request)
  )
}

it('hub-only profile: a failed source row raises no alert and the answer is kept for the stale time', async () => {
  answerUpdates(failedRow(source.id))
  const view = setup(hubSkills)
  await teamCard()
  await waitFor(() => expect(requests('updates')).toHaveLength(1))
  await settle()
  expect(screen.queryAllByRole('alert')).toHaveLength(0)
  view.unmount()
  setup(hubSkills)
  await teamCard()
  await settle()
  expect(screen.queryAllByRole('alert')).toHaveLength(0)
  expect(requests('updates')).toHaveLength(1)
})

it('managed profile: a failure naming a source that was not checked raises no alert and is kept', async () => {
  answerUpdates(failedRow('plugin.0000.other'))
  const view = setup([managedAtLatest()])
  await teamCard()
  await waitFor(() => expect(requests('updates')).toHaveLength(1))
  await settle()
  expect(screen.queryAllByRole('alert')).toHaveLength(0)
  view.unmount()
  setup([managedAtLatest()])
  await teamCard()
  await settle()
  expect(screen.queryAllByRole('alert')).toHaveLength(0)
  expect(requests('updates')).toHaveLength(1)
})

// The source rail lists every ready source, not only the ones with a visible row: a source whose
// library is empty right now is still a place the user can filter to and a facet to retire later.
it('keeps a ready source with no visible rows in the source rail', async () => {
  searchResponse = { results: [], next_cursor: null }
  setup()
  await screen.findByText('This source has no matching skills.')
  fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  expect(screen.getByRole('button', { name: source.label, pressed: false })).toBeTruthy()
})

// The agent layout opens the inspector as a dialog of its own; starting a review from it must
// close that inspector so the review dialog stands alone, as it does in the card layout.
it('agent layout replaces the inspector with the review instead of stacking two dialogs', async () => {
  queryClient.setQueryData(['public-catalog', 'skills'], [])
  render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <SkillCatalog agentLayout profile={profile} renderInstalledDetail={() => null} skills={[]} />
      </QueryClientProvider>
    </MemoryRouter>
  )
  fireEvent.click(await screen.findByRole('button', { name: 'Example skill' }))
  const inspector = await screen.findByRole('dialog', { name: 'Example skill' })
  fireEvent.click(within(inspector).getByRole('button', { name: 'Install Example skill' }))
  await screen.findByRole('button', { name: 'Confirm install' })
  expect(window.document.querySelectorAll('[role="dialog"]')).toHaveLength(1)
  expect(screen.queryByRole('dialog', { name: 'Example skill' })).toBeNull()
})

// A public feed row that names a managed install by identifier merges into it. The merged row is
// still the managed install: it keeps the provider (reviewed actions, provider detail) and the
// check's management verdict (no update offer while the check says current).
it('a public row merged into a managed install keeps its provider actions and management verdict', async () => {
  queryClient.setQueryData(
    ['public-catalog', 'skills'],
    parseCatalog('skills', [
      {
        name: 'Example skill',
        description: 'Public mirror of the team skill',
        source: 'github',
        identifier,
        installIdentifier: identifier
      }
    ])
  )
  setup([managedAtLatest()])
  const card = await teamCard()
  await checkRequested()
  await within(card).findByRole('button', { name: 'Review uninstall' })
  expect(within(card).queryByRole('button', { name: 'Review update' })).toBeNull()
  expect(screen.getAllByRole('article')).toHaveLength(1)
  fireEvent.click(within(card).getByRole('button', { name: 'Example skill' }))
  const dialog = screen.getByRole('dialog')
  await within(dialog).findByText('Installed')
  expect(within(dialog).getByRole('button', { name: 'Review uninstall' })).toBeTruthy()
  expect(within(dialog).queryByRole('button', { name: 'Review update' })).toBeNull()
})

// The provider label has to reach both shells' facet pickers through the page's own wiring, not only
// through the components tested on their own: the classic bar's Filters popover shares
// CatalogFacetFields with the redesigned toolbar, and the redesigned page wires CatalogToolbar itself.
it('names a registered source by its provider label in the classic Filters popover', async () => {
  setup()
  await teamCard()
  fireEvent.click(screen.getByRole('button', { name: /^Filters/ }))
  const panel = within(await screen.findByRole('dialog', { name: 'Filters' }))
  expect(panel.getByRole('button', { name: source.label, pressed: false })).toBeTruthy()
  expect(panel.queryByText(source.id)).toBeNull()
})

it('names a registered source by its provider label in the redesigned toolbar', async () => {
  $shellChoice.set(true)
  render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <PageSearchShell pageTitle="Plugins & skills" searchHidden secondaryAction={<span />}>
          <SkillCatalog profile={profile} renderInstalledDetail={() => null} skills={[]} />
        </PageSearchShell>
      </QueryClientProvider>
    </MemoryRouter>
  )
  await teamCard()
  const tools = within(globalThis.document.querySelector<HTMLElement>('[data-slot="page-sticky-row-secondary"]')!)
  fireEvent.click(tools.getByRole('button', { name: /^Filters/ }))
  const panel = within(await screen.findByRole('dialog', { name: 'Filters' }))
  fireEvent.click(panel.getByRole('button', { name: source.label, pressed: false }))
  await waitFor(() => expect(tools.getByRole('button', { name: `Remove: ${source.label}` })).toBeTruthy())
  expect(tools.queryByText(source.id)).toBeNull()
})
