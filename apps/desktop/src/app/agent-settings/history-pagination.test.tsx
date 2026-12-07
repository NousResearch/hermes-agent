import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $activeGatewayProfile } from '@/store/profile'
import { makeSessionInfo } from '@/test/session-info'

import { openSession } from '../open-session'

import { AgentHistory } from './history'
import type * as HistoryData from './history-data'
import { deleteHistorySelection, mutateHistorySession, previewHistoryCleanup } from './history-data'
import { HistoryCleanupDialog } from './history-dialogs'

const { requests, pageMessageCount, serverSearch } = vi.hoisted(() => ({
  requests: [] as { offset: number; filters: HistoryData.HistoryFilters; search?: string }[],
  pageMessageCount: { value: 0 },
  serverSearch: { value: false }
}))
vi.mock('../open-session', () => ({ openSession: vi.fn() }))
vi.mock('./history-data', async importOriginal => ({
  ...(await importOriginal<typeof HistoryData>()),
  getHistoryRunning: async () => new Set<string>(),
  previewHistoryCleanup: vi.fn(),
  deleteHistorySelection: vi.fn(),
  mutateHistorySession: vi.fn(),
  getHistoryPage: async (
    _owner: unknown,
    filters: HistoryData.HistoryFilters,
    offset = 0,
    scope: HistoryData.HistoryPageScope = {}
  ) => {
    requests.push({ filters, offset, search: scope.search })

    if (serverSearch.value && scope.search) {
      const search = scope.search.toLowerCase()
      const id = Number(search.replace(/\D/g, ''))

      return {
        limit: 25,
        offset,
        total: 1,
        search,
        sessions: [makeSessionInfo({ id: `history-${id}`, title: `History entry ${id}`, source: 'desktop' })]
      }
    }

    if (filters.archived === 'only') {
      return {
        limit: 25,
        offset,
        total: 1,
        sessions: [
          makeSessionInfo({ id: 'archived', title: 'Archived conversation', archived: true, source: 'desktop' }),
          makeSessionInfo({ id: 'pin', title: 'Live pinned backfill', pinned: true, source: 'desktop' }),
          makeSessionInfo({ id: 'canonical', title: 'Bot Chat', hidden: true, archived: true })
        ]
      }
    }

    if (filters.source.length) {
      return {
        limit: 25,
        offset,
        total: 1,
        sessions: [
          makeSessionInfo({ id: 'schedule', title: 'Scheduled run', source: 'cron' }),
          makeSessionInfo({ id: 'discord', title: 'Discord thread', source: 'discord' }),
          makeSessionInfo({ id: 'pin', title: 'Live pinned backfill', pinned: true, source: 'desktop' })
        ]
      }
    }

    const sessions = Array.from({ length: Math.min(25, 501 - offset) }, (_, index) =>
      makeSessionInfo({
        id: `history-${offset + index}`,
        title: `History entry ${offset + index}`,
        profile: 'research',
        source: 'desktop',
        message_count: pageMessageCount.value
      })
    )

    if (offset + 25 <= 499) {
      sessions.push(
        makeSessionInfo({
          id: 'history-499',
          title: 'History entry 499',
          profile: 'research',
          pinned: true,
          source: 'desktop',
          message_count: pageMessageCount.value
        })
      )
    }

    return { limit: 25, offset, total: 501, sessions }
  }
}))

const clients: QueryClient[] = []
afterEach(() => {
  cleanup()
  clients.splice(0).forEach(client => client.clear())
  $apiRequestScope.set({ profile: null, connectionId: null })
  $activeGatewayProfile.set('default')
  requests.length = 0
  pageMessageCount.value = 0
  serverSearch.value = false
  vi.mocked(openSession).mockReset()
  vi.mocked(previewHistoryCleanup).mockReset()
  vi.mocked(deleteHistorySelection).mockReset()
  vi.mocked(mutateHistorySession).mockReset()
})

function renderHistory() {
  $activeGatewayProfile.set('research')
  $apiRequestScope.set({ profile: 'research', connectionId: 'alpha' })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  clients.push(client)

  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <AgentHistory onClose={() => {}} owner={{ connectionId: 'alpha', profile: 'research' }} />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

it('keeps earlier history reachable beyond 500 rows and deduplicates pinned backfills', async () => {
  renderHistory()
  await screen.findByText('History entry 24')
  expect(screen.queryByText('All chats loaded')).toBeNull()
  const loadMore = screen.getByRole('button', { name: 'Load more' })

  for (let offset = 25; offset <= 500; offset += 25) {
    fireEvent.click(loadMore)
    await screen.findByText(`History entry ${offset === 500 ? 500 : offset + 23}`)
  }

  expect(screen.getByText('History entry 0')).toBeTruthy()
  expect(screen.getAllByText('History entry 499')).toHaveLength(1)
  expect(loadMore.isConnected).toBe(false)
  expect(requests.map(request => request.offset)).toEqual(Array.from({ length: 21 }, (_, index) => index * 25))
}, 30_000)

it('searches the remaining pages instead of calling a loaded-subset miss empty history', async () => {
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.change(screen.getByRole('textbox', { name: /Search .* chats/ }), {
    target: { value: 'History entry 500' }
  })
  await screen.findByText('History entry 500', {}, { timeout: 15_000 })
  expect(screen.queryByText('History entry 24')).toBeNull()
}, 20_000)

it('asks the server for a search once instead of reading every page when it matches server-side', async () => {
  serverSearch.value = true
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.change(screen.getByRole('textbox', { name: /Search .* chats/ }), {
    target: { value: 'History entry 500' }
  })
  await screen.findByText('History entry 500')
  expect(screen.queryByText('History entry 24')).toBeNull()
  expect(requests).toEqual([
    expect.objectContaining({ offset: 0, search: '' }),
    expect.objectContaining({ offset: 0, search: 'History entry 500' })
  ])
})

it('filters with Show instead of the old chips, without exposing canonical chats', async () => {
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.click(screen.getByRole('button', { name: 'Show: All' }))
  fireEvent.click(screen.getByRole('checkbox', { name: 'Routine' }))
  await screen.findByText('Scheduled run')
  expect(screen.queryByText('Discord thread')).toBeNull()
  expect(screen.queryByText('Bot Chat')).toBeNull()
})

it('enters Select on the first checkbox and leaves on Escape without moving titles', async () => {
  renderHistory()
  await screen.findByText('History entry 24')
  const select = screen.getByRole('button', { name: 'Select' })
  expect(select.getAttribute('aria-pressed')).toBe('false')
  fireEvent.click(select)
  expect(select.getAttribute('aria-pressed')).toBe('true')

  const boxes = await screen.findAllByRole('checkbox', { name: /Selected:/ })
  expect(window.document.activeElement).toBe(boxes[0])
  fireEvent.click(boxes[0])
  expect(screen.getByText('1 selected')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Select all' }))
  expect(screen.getByText(/\d+ selected/)).toBeTruthy()

  fireEvent.keyDown(window.document, { key: 'Escape' })
  expect(screen.queryByRole('checkbox', { name: /Selected:/ })).toBeNull()
  expect(select.getAttribute('aria-pressed')).toBe('false')
})

it('stops Escape from reaching the app while leaving Select mode', async () => {
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.click(screen.getByRole('button', { name: 'Select' }))
  const external = vi.fn()
  window.document.addEventListener('keydown', external)
  const inner = screen.getByRole('button', { name: 'Select' })
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Escape' })

  fireEvent(inner, event)

  window.document.removeEventListener('keydown', external)
  expect(event.defaultPrevented).toBe(true)
  expect(external).not.toHaveBeenCalled()
  expect(screen.queryByRole('checkbox', { name: /Selected:/ })).toBeNull()
  expect(screen.getByLabelText('History')).toBeTruthy()
})

it('titles the delete confirmation by what will be deleted and names a running item it skips', async () => {
  vi.mocked(deleteHistorySelection).mockResolvedValue({ deleted: ['history-0'], running: [], changed: [], errors: [] })
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.click(screen.getByRole('button', { name: 'Select' }))
  fireEvent.click(await screen.findByRole('checkbox', { name: 'Selected: History entry 0' }))
  fireEvent.click(screen.getByRole('checkbox', { name: 'Selected: History entry 1' }))
  fireEvent.click(screen.getByRole('button', { name: 'Delete…' }))
  const confirmation = await screen.findByRole('dialog')
  expect(within(confirmation).getByRole('heading', { name: 'Delete 2 items?' })).toBeTruthy()
  fireEvent.click(within(confirmation).getByRole('button', { name: 'Delete 2 items' }))
  await waitFor(() => expect(deleteHistorySelection).toHaveBeenCalledOnce())
})

it('applies bulk Archive only to the selected owner-qualified sessions', async () => {
  vi.mocked(mutateHistorySession).mockResolvedValue({ ok: true })
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.click(screen.getByRole('button', { name: 'Select' }))
  fireEvent.click(await screen.findByRole('checkbox', { name: 'Selected: History entry 0' }))
  fireEvent.click(screen.getByRole('checkbox', { name: 'Selected: History entry 1' }))
  fireEvent.click(screen.getByRole('button', { name: 'Archive' }))
  await waitFor(() => expect(mutateHistorySession).toHaveBeenCalledTimes(2))
  expect(
    vi.mocked(mutateHistorySession).mock.calls.map(([owner, id, method, payload]) => ({ owner, id, method, payload }))
  ).toEqual(
    ['history-0', 'history-1'].map(id => ({
      owner: { connectionId: 'alpha', profile: 'research' },
      id,
      method: 'PATCH',
      payload: { archived: true, pinned: false }
    }))
  )
})

it('reports deleted empty chats in a green live region until dismissed or the next action', async () => {
  const empty = makeSessionInfo({ id: 'empty', title: 'Empty conversation', message_count: 0 })
  vi.mocked(previewHistoryCleanup).mockResolvedValue({
    candidates: [empty],
    running: [],
    criteria: { days: 0, messages: 'empty', source: 'all', includeArchived: false },
    now: Date.now() / 1000
  })
  vi.mocked(deleteHistorySelection).mockResolvedValue({ deleted: ['empty'], running: [], changed: [], errors: [] })
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.click(screen.getByRole('button', { name: 'Delete them' }))
  const dialog = await screen.findByRole('dialog')
  fireEvent.click(await within(dialog).findByRole('button', { name: 'Delete 1 item' }))
  const banner = await screen.findByText('1 empty chat was deleted.')
  expect(banner.closest('[aria-live="polite"]')).toBeTruthy()
  fireEvent.click(within(banner.closest('[role="status"]') as HTMLElement).getByRole('button', { name: 'Dismiss' }))
  expect(screen.queryByText('1 empty chat was deleted.')).toBeNull()
})

it('previews clean-up live as the options change and deletes only the preview of the current options', async () => {
  const candidate = makeSessionInfo({ id: 'old', title: 'Old conversation', message_count: 3 })
  const empty = makeSessionInfo({ id: 'empty', title: 'Empty conversation', message_count: 0 })
  const live = makeSessionInfo({ id: 'running', title: 'Running conversation' })

  let release: () => void = () => {}
  vi.mocked(previewHistoryCleanup).mockImplementation(async (_owner, criteria) => {
    if (criteria.messages === 'empty') {
      await new Promise<void>(resolve => (release = resolve))
    }

    return {
      candidates: criteria.messages === 'empty' ? [empty] : [candidate],
      running: [live],
      criteria,
      now: Date.now() / 1000
    }
  })
  vi.mocked(deleteHistorySelection).mockResolvedValue({ deleted: [], running: ['empty'], changed: [], errors: [] })
  const onDeleted = vi.fn()
  const onClose = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  clients.push(client)
  render(
    <QueryClientProvider client={client}>
      <HistoryCleanupDialog
        current={() => true}
        onClose={onClose}
        onDeleted={onDeleted}
        owner={{ connectionId: 'alpha', profile: 'research' }}
      />
    </QueryClientProvider>
  )
  await screen.findByText('Old conversation')
  expect(screen.getByText('1 item will be deleted')).toBeTruthy()
  expect(screen.getByText('Running conversation')).toBeTruthy()
  expect(screen.getByText('Running · skipped')).toBeTruthy()
  expect(deleteHistorySelection).not.toHaveBeenCalled()

  fireEvent.click(screen.getByRole('button', { name: 'Empty only' }))
  await waitFor(() => expect(previewHistoryCleanup).toHaveBeenCalledTimes(2))
  expect(screen.getByRole('button', { name: 'Delete 1 item' }).hasAttribute('disabled')).toBe(true)
  release()
  await screen.findByText('Empty conversation')
  expect(screen.queryByText('Old conversation')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Delete 1 item' }))
  await waitFor(() =>
    expect(onDeleted).toHaveBeenCalledWith({ deleted: [], running: ['running', 'empty'], changed: [], errors: [] })
  )
  expect(deleteHistorySelection).toHaveBeenCalledWith(
    { connectionId: 'alpha', profile: 'research' },
    [empty],
    expect.any(Function),
    expect.any(String),
    expect.objectContaining({ criteria: expect.objectContaining({ messages: 'empty' }) })
  )
  expect(onClose).toHaveBeenCalledOnce()
})

it('hides the empty-chats cleanup line when nothing is empty', async () => {
  pageMessageCount.value = 4
  renderHistory()
  await screen.findByText('History entry 24')
  expect(screen.queryByText(/have no messages/)).toBeNull()
  expect(screen.queryByRole('button', { name: 'Delete them' })).toBeNull()
  // The general Clean up dialog stays reachable even with no empty chats.
  expect(screen.getByRole('button', { name: 'Clean up…' })).toBeTruthy()
})

it('toggles selection instead of opening a chat while Select mode is on', async () => {
  renderHistory()
  await screen.findByText('History entry 24')
  fireEvent.click(screen.getByRole('button', { name: 'Select' }))
  const title = await screen.findByText('History entry 0')
  fireEvent.click(title.closest('button')!)

  expect(screen.getByRole('checkbox', { name: 'Selected: History entry 0' }).getAttribute('aria-checked')).toBe('true')
  expect(openSession).not.toHaveBeenCalled()
})
