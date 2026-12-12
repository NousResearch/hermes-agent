/**
 * `#/kanban?board=<slug>&task=<id>` opens that card's drawer on the REAL board
 * page (only the kanban REST layer is mocked): on arrival, and while the page
 * is already mounted (hashchange). The params leave the URL once taken.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, fetchTask } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [
      { name: 'Main', project_id: null, slug: 'main', total: 1 },
      { name: 'Devbox', project_id: null, slug: 'devbox', total: 1 }
    ],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => ({ assignees: [], columns: [], latest_event_id: 0, now: 0, tenants: [] })),
  fetchLog: vi.fn(async () => ({ content: '', exists: false, path: '', size_bytes: 0, truncated: false })),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  fetchTask: vi.fn(async () => new Promise(() => undefined))
}))

let disposeLocales: () => void = () => undefined

beforeEach(() => {
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  vi.mocked(fetchTask).mockClear()
})

afterEach(() => {
  cleanup()
  disposeLocales()
  $boardSlug.set('')
  window.history.replaceState(null, '', '#/')
})

const renderBoard = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )

describe('open-card deep link', () => {
  it('opens the card on arrival, on its board, and clears the params', async () => {
    window.history.replaceState(null, '', '#/kanban?board=devbox&task=t_3bb0137c')
    renderBoard()

    await waitFor(() => expect(fetchTask).toHaveBeenCalledWith('t_3bb0137c'))
    expect($boardSlug.get()).toBe('devbox')
    expect(window.location.hash).toBe('#/kanban')
  })

  it('opens the card when the page is already mounted', async () => {
    window.history.replaceState(null, '', '#/kanban')
    renderBoard()
    expect(fetchTask).not.toHaveBeenCalled()

    act(() => {
      window.location.hash = '#/kanban?board=main&task=t_abc'
    })

    await waitFor(() => expect(fetchTask).toHaveBeenCalledWith('t_abc'))
    expect($boardSlug.get()).toBe('main')
    await waitFor(() => expect(window.location.hash).toBe('#/kanban'))
  })

  it('leaves a plain visit alone', async () => {
    window.history.replaceState(null, '', '#/kanban')
    renderBoard()
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(fetchTask).not.toHaveBeenCalled()
    expect($boardSlug.get()).toBe('')
  })
})
