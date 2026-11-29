/**
 * Deep links into the board page: `/kanban?board=<slug>&task=<id>` picks the
 * board and opens the card's drawer once that board has loaded — the REAL
 * board page under a real router, with only the kanban REST layer mocked.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, type NavigateFunction, Route, Routes, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
// eslint-disable-next-line no-restricted-imports
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

const TASKS: Record<string, { id: string; status: string; title: string }> = {
  t_0a0a0a0a: { id: 't_0a0a0a0a', status: 'ready', title: 'Main board chore' },
  t_1b2c3d4e: { id: 't_1b2c3d4e', status: 'todo', title: 'Parked idea' }
}

// Which board each task lives on; `''` is the default (main) board.
const boardTasks = (slug: string) => (slug === 'parked' ? [TASKS.t_1b2c3d4e] : [TASKS.t_0a0a0a0a])

vi.mock('./api', async importOriginal => {
  const actual = await importOriginal<typeof KanbanApi>()

  return {
    ...actual,
    fetchBoards: vi.fn(async () => ({
      boards: [
        { name: 'Main', project_id: null, slug: 'main', total: 1 },
        { name: 'Parked', project_id: null, slug: 'parked', total: 1 }
      ],
      current: 'main'
    })),
    fetchBoard: vi.fn(async () => ({
      assignees: [],
      columns: [{ name: 'ready', tasks: boardTasks(actual.$boardSlug.get()) }],
      latest_event_id: 0,
      now: 0,
      tenants: []
    })),
    fetchLog: vi.fn(async () => ({ content: '', exists: false, size_bytes: 0, truncated: false })),
    fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
    fetchProfiles: vi.fn(async () => ({ profiles: [] })),
    fetchTask: vi.fn(async (id: string) => ({
      comments: [],
      events: [],
      links: { children: [], parents: [] },
      runs: [],
      task: TASKS[id]
    }))
  }
})

let disposeLocales: () => void = () => undefined
let navigate: NavigateFunction = () => undefined
let location = { pathname: '', search: '' }

beforeEach(() => {
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  disposeLocales()
  $boardSlug.set('')
  vi.clearAllMocks()
})

function RouterProbe() {
  navigate = useNavigate()
  location = useLocation()

  return null
}

const renderAt = (entry: string) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[entry]}>
        <RouterProbe />
        <Routes>
          <Route element={<KanbanBoardPage />} path="/kanban" />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  )

const drawer = () => screen.findByRole('dialog')

describe('kanban deep link: /kanban?board=&task=', () => {
  it('selects the linked board and opens the linked card once that board has loaded', async () => {
    renderAt('/kanban?board=parked&task=t_1b2c3d4e')

    expect(await within(await drawer()).findByText('Parked idea')).toBeTruthy()
    expect($boardSlug.get()).toBe('parked')
    // The board behind the drawer is the linked one, not the default.
    expect(screen.getAllByText('Parked idea').length).toBeGreaterThan(1)
    expect(screen.queryByText('Main board chore')).toBeNull()
  })

  it('clears the link params once applied, so closing the drawer and re-following the link reopens it', async () => {
    renderAt('/kanban?board=parked&task=t_1b2c3d4e')

    fireEvent.click(within(await drawer()).getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(location.search).toBe('')

    act(() => navigate('/kanban?board=parked&task=t_1b2c3d4e'))

    expect(await within(await drawer()).findByText('Parked idea')).toBeTruthy()
  })

  it('opens a task on the current board when only ?task= is given', async () => {
    renderAt('/kanban?task=t_0a0a0a0a')

    expect(await within(await drawer()).findByText('Main board chore')).toBeTruthy()
    expect($boardSlug.get()).toBe('')
  })

  it('ignores an unknown board and malformed params without crashing', async () => {
    renderAt('/kanban?board=nope&task=../../etc')

    await screen.findByText('Main board chore')
    await waitFor(() => expect(location.search).toBe(''))
    expect($boardSlug.get()).toBe('')
    expect(screen.queryByRole('dialog')).toBeNull()

    act(() => navigate('/kanban?board=Bad%20Slug!'))
    await waitFor(() => expect(location.search).toBe(''))
    expect($boardSlug.get()).toBe('')
  })
})
