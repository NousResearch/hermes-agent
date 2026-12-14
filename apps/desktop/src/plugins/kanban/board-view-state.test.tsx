/**
 * Board view state: an active filter is visible and removable, a board switch
 * clears the view, and a card opens from the keyboard. The REST layer is the
 * only mock; the page, the drawer and the i18n bundles are real.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, fetchTask } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'
import { $newTaskLane } from './ui'

vi.mock('./api', async importOriginal => {
  const actual = await importOriginal<typeof KanbanApi>()

  const boardA = {
    assignees: ['libby'],
    columns: [
      { name: 'triage', tasks: [] },
      { name: 'ready', tasks: [] },
      {
        name: 'todo',
        tasks: [
          { id: 't_alpha', status: 'todo', title: 'Alpha card' },
          { id: 't_beta', status: 'todo', title: 'Beta card' }
        ]
      }
    ],
    latest_event_id: 0,
    now: 0,
    tenants: ['acme']
  }

  const boardB = {
    assignees: [],
    columns: [{ name: 'todo', tasks: [{ id: 't_gamma', status: 'todo', title: 'Gamma card' }] }],
    latest_event_id: 0,
    now: 0,
    tenants: []
  }

  const titleOf = (id: string) =>
    id === 't_beta' ? 'Beta card' : id === 't_gamma' ? 'Gamma card' : 'Alpha card'

  return {
    ...actual,
    fetchBoard: vi.fn(async () => (actual.$boardSlug.get() === 'ops' ? boardB : boardA)),
    fetchBoards: vi.fn(async () => ({
      boards: [
        { name: 'Board A', slug: 'main', total: 2 },
        { name: 'Board B', slug: 'ops', total: 1 }
      ],
      current: 'main'
    })),
    fetchLog: vi.fn(async () => ({ content: '', exists: false, size_bytes: 0, truncated: false })),
    fetchOrchestration: vi.fn(async () => ({
      auto_decompose: false,
      default_assignee: '',
      orchestrator_profile: '',
      resolved_default_assignee: 'default',
      resolved_orchestrator_profile: ''
    })),
    fetchProfiles: vi.fn(async () => ({ profiles: [] })),
    fetchTask: vi.fn(async (id: string) => ({
      attachments: [],
      comments: [],
      events: [],
      links: { children: [], parents: [] },
      runs: [],
      task: { body: '', id, status: 'todo', title: titleOf(id) }
    }))
  }
})

let disposeLocales: () => void = () => undefined
let queryClient = new QueryClient()

beforeEach(() => {
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  $boardSlug.set('')
  $newTaskLane.set(null)
})

afterEach(() => {
  cleanup()
  disposeLocales()
  $boardSlug.set('')
  $newTaskLane.set(null)
  vi.clearAllMocks()
})

const withQuery = (ui: ReactNode) => <QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>

const renderPage = async () => {
  render(withQuery(<KanbanBoardPage />))
  await screen.findByText('Alpha card')
}

const searchField = () => screen.getByLabelText('Filter cards…') as HTMLInputElement

describe('kanban board view state', () => {
  it('shows an active filter as a removable chip and counts visible / total', async () => {
    await renderPage()

    fireEvent.change(searchField(), { target: { value: 'Alpha' } })

    expect(screen.getByText('1 / 2')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Remove filter: Alpha' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Remove filter: Alpha' }))

    await waitFor(() => expect(searchField().value).toBe(''))
    expect(screen.queryByText('1 / 2')).toBeNull()
    expect(screen.queryByRole('button', { name: /^Remove filter:/ })).toBeNull()
  })

  it('clears every filter from the chip row', async () => {
    await renderPage()

    fireEvent.change(searchField(), { target: { value: 'Alpha' } })
    expect(screen.getByRole('button', { name: 'Remove filter: Alpha' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Clear filters' }))

    await waitFor(() => expect(searchField().value).toBe(''))
    await screen.findByText('Beta card')
    expect(screen.queryByRole('button', { name: /^Remove filter:/ })).toBeNull()
  })

  it('labels the archived filter as a state and removes it on its own', async () => {
    await renderPage()

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Filters' }), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Show archived' }))

    const chip = await screen.findByRole('button', { name: 'Remove filter: Archived' })

    fireEvent.click(chip)
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Remove filter: Archived' })).toBeNull())
  })

  it('shows the picked profile and tenant as their own removable chips', async () => {
    await renderPage()

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Filters' }), { button: 0, ctrlKey: false })
    // The Avatar renders initials before the name, so match the name loosely.
    fireEvent.click(await screen.findByRole('menuitem', { name: /libby/ }))
    expect(await screen.findByRole('button', { name: 'Remove filter: libby' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Remove filter: libby' }))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Remove filter: libby' })).toBeNull())

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Filters' }), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'acme' }))
    expect(await screen.findByRole('button', { name: 'Remove filter: acme' })).toBeTruthy()
  })

  it('offers a way out of an empty filtered board instead of new-task', async () => {
    await renderPage()

    fireEvent.change(searchField(), { target: { value: 'zzz' } })

    const empty = (await screen.findByText('No tasks match the filters')).parentElement as HTMLElement

    expect(within(empty).getByRole('button', { name: 'Clear filters' })).toBeTruthy()
    expect(within(empty).queryByRole('button', { name: 'New task' })).toBeNull()

    fireEvent.click(within(empty).getByRole('button', { name: 'Clear filters' }))

    await screen.findByText('Alpha card')
    expect(searchField().value).toBe('')
  })

  it('resets filters, selection and the open card when the board changes', async () => {
    await renderPage()

    fireEvent.change(searchField(), { target: { value: 'Alpha' } })

    const alpha = screen.getByRole('button', { name: 'Alpha card' })

    fireEvent.click(alpha, { metaKey: true })
    expect(screen.getByText('1 selected')).toBeTruthy()

    fireEvent.click(alpha)
    await waitFor(() => expect(vi.mocked(fetchTask)).toHaveBeenCalledWith('t_alpha'))
    expect(screen.getByRole('dialog')).toBeTruthy()

    act(() => $boardSlug.set('ops'))

    await screen.findByText('Gamma card')
    expect(searchField().value).toBe('')
    expect(screen.queryByText('1 selected')).toBeNull()
    expect(screen.queryByRole('button', { name: /^Remove filter:/ })).toBeNull()
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('keeps a new-task request parked before mount', async () => {
    $newTaskLane.set('triage')
    render(withQuery(<KanbanBoardPage />))

    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect($newTaskLane.get()).toBeNull()
  })

  it('closes the new-task dialog when the board changes', async () => {
    await renderPage()

    fireEvent.click(screen.getByRole('button', { name: 'New task' }))
    await screen.findByRole('dialog')

    act(() => $boardSlug.set('ops'))

    await screen.findByText('Gamma card')
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('focuses a card and opens it with Enter and Space', async () => {
    await renderPage()

    const alpha = screen.getByRole('button', { name: 'Alpha card' })

    act(() => alpha.focus())
    expect(alpha.ownerDocument.activeElement).toBe(alpha)

    fireEvent.keyDown(alpha, { key: 'Enter' })
    await waitFor(() => expect(vi.mocked(fetchTask)).toHaveBeenCalledWith('t_alpha'))
    expect(screen.getByRole('dialog')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    const beta = screen.getByRole('button', { name: 'Beta card' })

    // `fireEvent` returns false when the handler cancelled the default (scroll).
    expect(fireEvent.keyDown(beta, { key: ' ' })).toBe(false)
    await waitFor(() => expect(vi.mocked(fetchTask)).toHaveBeenCalledWith('t_beta'))
  })
})
