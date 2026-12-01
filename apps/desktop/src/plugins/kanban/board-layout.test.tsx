import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// The test harness supplies the host's locale registration.
// eslint-disable-next-line no-restricted-imports
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, fetchBoard, patchTask } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'
import type { KanbanBoard } from './types'

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoard: vi.fn(),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 9 }],
    current: 'main'
  })),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  patchTask: vi.fn()
}))

const layout = [
  { label: 'ToDo', statuses: ['triage', 'todo'] },
  { label: 'DoNext', statuses: ['scheduled', 'ready'] },
  { label: 'Doing', statuses: ['running'] },
  { label: 'Blocked', statuses: ['blocked', 'review'] },
  { label: 'Done', statuses: ['done'] }
]

const nativeBoard: KanbanBoard = {
  assignees: [],
  columns: [...layout.flatMap(lane => lane.statuses), 'archived'].map(status => ({
    name: status,
    tasks: [{ id: status, status, title: `Card: ${status}` }]
  })),
  latest_event_id: 0,
  now: 0,
  tenants: []
}

let disposeLocales: () => void

beforeEach(() => {
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  $boardSlug.set('')
  disposeLocales()
  vi.clearAllMocks()
})

const renderBoard = (board: KanbanBoard) => {
  vi.mocked(fetchBoard).mockResolvedValue(board)

  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )
}

describe('kanban presentation lanes', () => {
  it('groups every card in layout order and keeps canonical menu moves', async () => {
    const { container } = renderBoard({ ...nativeBoard, layout })
    await screen.findByText('DoNext')
    const headers = [...container.querySelectorAll('header')].slice(1)
    expect(headers.map(header => header.querySelector('button')?.getAttribute('aria-label'))).toEqual(
      [...layout.map(lane => lane.label), 'Archived'].map(label => `Collapse ${label}`)
    )

    for (const [index, lane] of layout.entries()) {
      for (const status of lane.statuses) {
        const card = within(headers[index]!.parentElement!).getByText(`Card: ${status}`)
        expect(card.closest('[draggable="true"]')).toBeNull()
      }
    }

    const card = screen.getByText('Card: ready')
    const dataTransfer = { getData: () => 'ready' }
    fireEvent.drop(headers[0]!.parentElement!, { dataTransfer })
    expect(patchTask).not.toHaveBeenCalled()

    fireEvent.contextMenu(card)
    fireEvent.click(await screen.findByRole('menuitem', { name: /move to todo/i }))
    await waitFor(() => expect(patchTask).toHaveBeenCalledWith('ready', { status: 'todo' }))
    expect(patchTask).toHaveBeenCalledTimes(1)
  })

  it('uses native columns and drag affordances when the backend omits layout', async () => {
    renderBoard(nativeBoard)
    const card = await screen.findByText('Card: ready')
    expect(card.closest('[draggable="true"]')).not.toBeNull()
    expect(screen.queryByText('DoNext')).toBeNull()
  })
})
