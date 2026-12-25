/**
 * Notification "Open" deep links (`/kanban?task=<id>`) open that card's drawer
 * and consume the param, whether the board mounts with the link already in the
 * hash or the hash changes while it is mounted.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 1 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => ({
    assignees: [],
    columns: [
      {
        name: 'ready',
        tasks: [{ id: 't_1a2b3c', status: 'ready', tenant: null, title: 'Deep-linked card' }]
      }
    ],
    latest_event_id: 0,
    now: 0,
    tenants: []
  })),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  fetchTask: vi.fn(async () => ({
    comments: [],
    events: [],
    links: { children: [], parents: [] },
    runs: [],
    task: { id: 't_1a2b3c', status: 'ready', tenant: null, title: 'Deep-linked card' }
  })),
  fetchLog: vi.fn(async () => ({ events: [] }))
}))

let disposeLocales: () => void = () => undefined

beforeEach(() => {
  vi.clearAllMocks()
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  disposeLocales()
  $boardSlug.set('')
  window.location.hash = ''
})

const renderBoard = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )

describe('kanban ?task= deep link', () => {
  it('opens the drawer on first mount and strips the param', async () => {
    window.location.hash = '#/kanban?task=t_1a2b3c'

    await act(async () => {
      renderBoard()
    })

    const { fetchTask } = await import('./api')

    expect(vi.mocked(fetchTask)).toHaveBeenCalledWith('t_1a2b3c')
    // The title renders twice: the board card and the open drawer.
    await screen.findAllByText('Deep-linked card')
    expect(window.location.hash).toBe('#/kanban')
  })

  it('opens the drawer when the link arrives while the board is mounted', async () => {
    await act(async () => {
      renderBoard()
    })

    const { fetchTask } = await import('./api')

    vi.mocked(fetchTask).mockClear()

    await act(async () => {
      window.location.hash = '#/kanban?task=t_1a2b3c'
      window.dispatchEvent(new HashChangeEvent('hashchange'))
    })

    expect(vi.mocked(fetchTask)).toHaveBeenCalledWith('t_1a2b3c')
    expect(window.location.hash).toBe('#/kanban')
  })

  it('does nothing without the param', async () => {
    await act(async () => {
      renderBoard()
    })

    const { fetchTask } = await import('./api')

    expect(vi.mocked(fetchTask)).not.toHaveBeenCalled()
  })
})
