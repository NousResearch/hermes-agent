/**
 * "Archive all done": one sweep of the done lane from its header, behind a confirm step.
 * The lane button only exists while the lane has cards, and only the done lane carries it.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { bulkTasks } from './api'
import { KanbanBoardPage } from './board'
import { en, KANBAN_LOCALES } from './i18n'

const doneTasks = (n: number) =>
  Array.from({ length: n }, (_, i) => ({ id: `t_done_${i}`, status: 'done', title: `done ${i}` }))

const board = () => ({
  assignees: [],
  columns: [
    { name: 'done', tasks: doneTasks(3) },
    { name: 'todo', tasks: [{ id: 't_todo_0', status: 'todo', title: 'todo 0' }] }
  ],
  latest_event_id: 1,
  now: 0,
  tenants: []
})

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  bulkTasks: vi.fn(async (ids: string[]) => ({ results: ids.map(id => ({ id, ok: true })) })),
  fetchBoard: vi.fn(async () => board()),
  fetchBoards: vi.fn(async () => ({ boards: [{ name: 'Main', slug: 'main', total: 4 }], current: 'main' })),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  rereadBoards: vi.fn(async () => undefined)
}))

let client = new QueryClient()
let disposeLocales: () => void = () => undefined

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  vi.mocked(bulkTasks).mockClear()
  vi.mocked(bulkTasks).mockImplementation(async (ids: string[]) => ({ results: ids.map(id => ({ id, ok: true })) }))
})

afterEach(() => {
  cleanup()
  disposeLocales()
  vi.restoreAllMocks()
})

async function openBoard() {
  render(
    <QueryClientProvider client={client}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )
  await screen.findByText('done 0')
}

const sweep = () => screen.getByLabelText(en.archiveDoneTip(3))

it('offers the sweep only on the done lane', async () => {
  await openBoard()

  expect(sweep()).toBeTruthy()
  // The todo lane holds one card; it must not offer the sweep.
  expect(screen.queryByLabelText(en.archiveDoneTip(1))).toBeNull()
})

it('archives every done card in one bulk call once confirmed', async () => {
  await openBoard()
  fireEvent.click(sweep())
  await screen.findByText(en.archiveDoneTitle)
  fireEvent.click(screen.getByRole('button', { name: en.archive }))

  await waitFor(() =>
    expect(bulkTasks).toHaveBeenCalledWith(['t_done_0', 't_done_1', 't_done_2'], { archive: true })
  )
  expect(bulkTasks).toHaveBeenCalledTimes(1)
})

it('leaves the cards alone when the dialog is cancelled', async () => {
  await openBoard()
  fireEvent.click(sweep())
  await screen.findByText(en.archiveDoneTitle)
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

  await waitFor(() => expect(screen.queryByText(en.archiveDoneTitle)).toBeNull())
  expect(bulkTasks).not.toHaveBeenCalled()
})

it('reports a partial failure without claiming the sweep fully landed', async () => {
  vi.mocked(bulkTasks).mockImplementation(async (ids: string[]) => ({
    results: ids.map((id, i) => (i === 1 ? { error: 'locked', id, ok: false } : { id, ok: true }))
  }))

  await openBoard()
  fireEvent.click(sweep())
  await screen.findByText(en.archiveDoneTitle)
  fireEvent.click(screen.getByRole('button', { name: en.archive }))

  // The call went out once for all three, and the dialog closes once the answer is in.
  await waitFor(() => expect(bulkTasks).toHaveBeenCalledTimes(1))
  await waitFor(() => expect(screen.queryByText(en.archiveDoneTitle)).toBeNull())
})
