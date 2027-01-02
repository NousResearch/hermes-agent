import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, configure, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import { $providerActions } from '@/store/provider-actions'
import { $shellChoice } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'

import { PageSearchShell } from '../../page-search-shell'
import { SkillsTab } from '../skills/skills-tab'

import { parseCatalog } from './catalog-data'
import completed from './provider-fixtures/confirm-completed.json'
import official from './provider-fixtures/official-ready.json'
import review from './provider-fixtures/review-acknowledge.json'
import search from './provider-fixtures/search-first-page.json'
import pageTwo from './provider-fixtures/search-page-two.json'
import updatesFixture from './provider-fixtures/updates-ready.json'
import { SkillCatalog } from './skill-catalog'
import { $catalogCardView } from './store'

const source = official.provider_sources[0]
const identifier = search.results[0].identifier
const updatesReady = { updates: [{ ...updatesFixture.updates[0], installation_revision: 'r1' }] }
const profile = { connectionId: 'local', profile: 'alice' }
const api = vi.fn()
let reviewResponse: unknown
let confirmResponse: unknown

type Request = { path: string }

beforeEach(() => {
  $shellChoice.set(true)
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
  api.mockReset().mockImplementation(async ({ path }: Request) => {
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
      return new URL(path, 'http://fixture').searchParams.has('cursor') ? pageTwo : search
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

function shell(skills: SkillInfo[]) {
  return (
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <PageSearchShell pageTitle="Plugins & skills" searchHidden secondaryAction={<span />}>
          <SkillCatalog profile={profile} renderInstalledDetail={() => null} skills={skills} />
        </PageSearchShell>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

async function teamCard() {
  return waitFor(() => {
    const card = screen.getAllByRole('article').find(row => row.textContent?.includes('Team skills'))
    expect(card).toBeDefined()

    return card!
  })
}

const requests = (route: string) =>
  api.mock.calls.filter(([request]) => request.path.split('?')[0] === `/api/skills/hub/${route}`)
const settle = () =>
  act(async () => {
    await new Promise(done => setTimeout(done, 45))
  })
const offered = () => ({
  checks: requests('updates').length,
  offer: !!screen.queryByRole('button', { name: 'Review update' })
})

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

it('re-checks updates when a source regains readiness instead of reading the old answer', async () => {
  let ready = true
  let newer = true
  const original = api.getMockImplementation()!

  api.mockImplementation(async (request: Request) => {
    if (request.path.endsWith('/updates')) {
      return newer ? updatesReady : { updates: [] }
    }

    if (request.path.endsWith('/official')) {
      return ready ? official : { skills: [], provider_sources: [{ ...source, state: 'unavailable' }] }
    }

    return original(request)
  })
  render(shell([managedAtLatest()]))
  await within(await teamCard()).findByRole('button', { name: 'Review update' })

  ready = false
  newer = false
  await act(async () => {
    await queryClient.invalidateQueries({ queryKey: ['official-skills'] })
  })
  await settle()
  expect(screen.queryByRole('button', { name: 'Review update' })).toBeNull()

  ready = true
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
  await settle()
  expect(requests('search')).toHaveLength(2)
  expect(offered()).toEqual({ checks: 2, offer: false })
})

it('re-checks when the ready source set returns to one it had before (A → AB → A)', async () => {
  const other = { ...source, id: source.id.replace(source.id.split('.')[1], 'b'.repeat(64)), label: 'Other skills' }
  let otherReady = false
  let newer = true
  const original = api.getMockImplementation()!

  api.mockImplementation(async (request: Request) => {
    if (request.path.endsWith('/updates')) {
      return newer ? updatesReady : { updates: [] }
    }

    if (request.path.endsWith('/official')) {
      return { skills: [], provider_sources: [source, { ...other, state: otherReady ? 'ready' : 'unavailable' }] }
    }

    return original(request)
  })
  render(shell([managedAtLatest()]))
  await within(await teamCard()).findByRole('button', { name: 'Review update' })

  // AB reports the install current; returning to A must not read A's first answer again.
  otherReady = true
  newer = false
  await act(async () => {
    await queryClient.invalidateQueries({ queryKey: ['official-skills'] })
  })
  await settle()
  expect(offered()).toEqual({ checks: 2, offer: false })

  otherReady = false
  await act(async () => {
    await queryClient.invalidateQueries({ queryKey: ['official-skills'] })
  })
  await settle()
  expect(offered()).toEqual({ checks: 3, offer: false })
})

it('does not offer a checked version the inventory already has when the row names neither version nor revision', async () => {
  const original = api.getMockImplementation()!

  api.mockImplementation(async (request: Request) =>
    request.path.endsWith('/updates')
      ? requests('updates').length > 1
        ? new Promise(() => undefined)
        : { updates: [{ ...updatesReady.updates[0], installed_version: null, installation_revision: null }] }
      : original(request)
  )
  reviewResponse = { ...review, action: 'update', version: '2', installation_revision: 'r1' }
  confirmResponse = { ...completed, action: 'update', outcome: 'updated', installation_revision: 'r2' }
  const view = render(shell([managedAtLatest()]))
  fireEvent.click(await within(await teamCard()).findByRole('button', { name: 'Review update' }))
  fireEvent.click(await screen.findByRole('checkbox'))
  fireEvent.click(screen.getByRole('button', { name: 'Confirm update' }))
  await screen.findByText('updated', { selector: '[role="status"]' })
  fireEvent.click(within(screen.getByRole('dialog')).getAllByRole('button', { name: 'Close' }).pop()!)

  // Inventory reaches 2/r2 while the re-check is still pending.
  view.rerender(shell([{ ...managedAtLatest(), installed_version: '2', installation_revision: 'r2' }]))
  await settle()
  expect(offered()).toEqual({ checks: 2, offer: false })
})

it('shows the review scan verdict apart from its summary', async () => {
  render(shell([]))
  fireEvent.click(within(await teamCard()).getByRole('button', { name: 'Install Example skill' }))
  await screen.findByRole('checkbox')
  const dialog = within(screen.getByRole('dialog'))
  expect(dialog.getByText(review.scan.verdict)).toBeTruthy()
  expect(dialog.getByText(review.scan.summary)).toBeTruthy()
})

it('pages only the named source from its shelf', async () => {
  const other = { ...source, id: source.id.replace(source.id.split('.')[1], 'b'.repeat(64)), label: 'Other skills' }
  const original = api.getMockImplementation()!

  api.mockImplementation(async (request: Request) => {
    if (request.path.endsWith('/official')) {
      return { skills: [], provider_sources: [source, other] }
    }

    if (request.path.includes('/search')) {
      const url = new URL(request.path, 'http://fixture')
      const id = url.searchParams.get('source')!
      const page = url.searchParams.has('cursor') ? pageTwo : search

      return {
        ...page,
        results: page.results.map(row => ({
          ...row,
          source: id,
          identifier: `${id}:${row.id}`,
          provider: { ...row.provider, label: id === source.id ? source.label : other.label }
        }))
      }
    }

    return original(request)
  })
  render(shell([]))
  await screen.findByRole('button', { name: 'Load more Other skills' })
  fireEvent.click(screen.getByRole('button', { name: 'Load more Team skills' }))
  await settle()
  const paged = () =>
    requests('search')
      .slice(2)
      .map(([request]) => new URL(request.path, 'http://fixture').searchParams.get('source'))
  expect(paged()).toEqual([source.id])

  // A refetch walks each source's own cursors to the depth that source reached: Team twice,
  // Other once. Other's second page is still its own shelf's to ask for.
  await act(async () => {
    await queryClient.invalidateQueries({ queryKey: ['skill-provider-catalog'] })
  })
  await settle()
  expect(paged()).toEqual([source.id, source.id, other.id, source.id])
  expect(screen.getByRole('button', { name: 'Load more Other skills' })).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Load more Other skills' }))
  await settle()
  expect(paged().slice(4)).toEqual([other.id])
})

it('keeps the agent enable switch beside a managed install’s reviewed actions', async () => {
  queryClient.setQueryData(['public-catalog', 'skills'], [])
  render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <SkillsTab
          agentControls
          agentLayout
          onRefresh={() => undefined}
          profile={profile}
          query=""
          skills={[
            {
              name: 'Local control',
              description: 'Local',
              enabled: true,
              category: 'uncategorized',
              provenance: 'agent'
            },
            managedAtLatest()
          ]}
        />
      </QueryClientProvider>
    </MemoryRouter>
  )
  await screen.findByRole('button', { name: 'Review uninstall' })
  expect(screen.getByRole('switch', { name: 'Local control' })).toBeTruthy()
  expect(screen.getByRole('switch', { name: 'Example skill' })).toBeTruthy()
})
