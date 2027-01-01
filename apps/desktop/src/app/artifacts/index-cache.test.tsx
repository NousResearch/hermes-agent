import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { ArtifactsView } from './index'

const defaultSessions = async () => ({
  sessions: [{ id: 'library-cache', title: 'Research', profile: 'default' }]
})

const defaultSessionMessages = async () => ({
  session_id: 'library-cache',
  messages: [{ role: 'assistant', timestamp: 1000, content: 'MEDIA:/workspace/cached.md' }]
})

const listAllProfileSessions = vi.fn((..._args: unknown[]) => defaultSessions())

const getSessionMessages = vi.fn((..._args: unknown[]) => defaultSessionMessages())

const INDEXING = { name: 'Indexing recent session artifacts' }

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions: (...args: unknown[]) => listAllProfileSessions(...args),
  getSessionMessages: (...args: unknown[]) => getSessionMessages(...args),
  getHermesConfigRecord: async () => ({})
}))

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  listAllProfileSessions.mockReset().mockImplementation(defaultSessions)
  getSessionMessages.mockReset().mockImplementation(defaultSessionMessages)
})

const mount = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <ArtifactsView />
      </MemoryRouter>
    </QueryClientProvider>
  )

it('reopens the Library on its last index in the first paint, with no indexing state', async () => {
  $shellChoice.set(true)
  mount()
  await screen.findByRole('button', { name: 'cached.md' })
  cleanup()

  mount()

  // Synchronous: the reopened page has its rows before any fetch settles.
  expect(screen.getByRole('button', { name: 'cached.md' })).toBeTruthy()
  expect(screen.queryByRole('status', { name: /index|loading/i })).toBeNull()
})

it('keeps a chat in the classic window when newer cron runs fill it (#176078)', async () => {
  $shellChoice.set(false)
  const cron = Array.from({ length: 30 }, (_, index) => ({
    id: `cron-${index}`,
    title: 'Nightly run',
    profile: 'default',
    source: 'cron' as string | null,
    last_active: 2000 + index
  }))
  const chat = { id: 'kept', title: 'Chat', profile: 'default', source: null as string | null, last_active: 1000 }
  const telegram = {
    id: 'tg',
    title: 'Telegram',
    profile: 'default',
    source: 'telegram' as string | null,
    last_active: 999
  }
  const oneshot = {
    id: 'os',
    title: 'Oneshot',
    profile: 'default',
    source: 'oneshot' as string | null,
    last_active: 998
  }
  const acp = { id: 'acp-1', title: 'ACP', profile: 'default', source: 'acp' as string | null, last_active: 997 }
  let seenExclude: string[] = []

  listAllProfileSessions.mockImplementation(async (...args: unknown[]) => {
    const limit = args[0] as number
    seenExclude = (args[5] as { excludeSources?: string[] } | undefined)?.excludeSources ?? []

    return {
      sessions: [...cron, chat, telegram, oneshot, acp]
        .filter(session => !seenExclude.includes(session.source ?? ''))
        .slice(0, limit)
    }
  })
  getSessionMessages.mockImplementation(async (...args: unknown[]) => {
    const id = String(args[0])

    return {
      session_id: id,
      messages: [{ role: 'assistant', timestamp: 1000, content: `MEDIA:/workspace/${id}.md` }]
    }
  })

  mount()

  await screen.findByRole('button', { name: 'kept.md' })
  await screen.findByRole('button', { name: 'tg.md' })
  await screen.findByRole('button', { name: 'os.md' })
  await screen.findByRole('button', { name: 'acp-1.md' })
  expect(seenExclude).not.toContain('subagent')
})

it('classic re-indexes on every visit, as on main', async () => {
  $shellChoice.set(false)
  mount()
  await screen.findByRole('button', { name: 'cached.md' })
  cleanup()

  mount()

  expect(screen.getByRole('status', INDEXING)).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'cached.md' })).toBeNull()
  await screen.findByRole('button', { name: 'cached.md' })
  expect(listAllProfileSessions).toHaveBeenCalledTimes(2)
})

it('classic shows a failed index as an empty library at once, without retrying', async () => {
  $shellChoice.set(false)
  listAllProfileSessions.mockRejectedValueOnce(new Error('gateway down'))
  mount()

  expect(await screen.findByText('No artifacts found')).toBeTruthy()
  expect(listAllProfileSessions).toHaveBeenCalledTimes(1)
})

const TWO_SESSIONS = {
  sessions: [
    { id: 'first', title: 'First', profile: 'default' },
    { id: 'second', title: 'Second', profile: 'default' }
  ]
}

const transcript = (id: string, timestamp: number) => ({
  session_id: id,
  messages: [{ role: 'assistant', timestamp, content: `MEDIA:/workspace/${id}.md` }]
})

it('shows classic artifact rows and counts while a later transcript is still loading', async () => {
  $shellChoice.set(false)
  listAllProfileSessions.mockResolvedValueOnce(TWO_SESSIONS)
  const later = Promise.withResolvers<Awaited<ReturnType<typeof getSessionMessages>>>()
  getSessionMessages.mockResolvedValueOnce(transcript('first', 1000)).mockReturnValueOnce(later.promise)
  await act(async () => {
    mount()
  })

  expect(screen.getByRole('button', { name: 'first.md' })).toBeTruthy()
  expect(screen.getByRole('button', { name: /^Files\s*1$/ })).toBeTruthy()

  later.resolve(transcript('second', 2000))

  await screen.findByRole('button', { name: /^Files\s*2$/ })
  expect(screen.getAllByRole('button', { name: /^(first|second)\.md$/ }).map(row => row.textContent)).toEqual([
    'second.md',
    'first.md'
  ])
})

it('classic retries a failed index progressively', async () => {
  $shellChoice.set(false)
  listAllProfileSessions.mockRejectedValueOnce(new Error('gateway down')).mockResolvedValueOnce(TWO_SESSIONS)
  getSessionMessages.mockResolvedValueOnce(transcript('first', 1000)).mockReturnValueOnce(new Promise(() => {}))
  mount()
  await screen.findByText('No artifacts found')

  fireEvent.click(screen.getByRole('button', { name: 'Refresh artifacts' }))

  expect(await screen.findByRole('button', { name: 'first.md' })).toBeTruthy()
})

it('classic keeps an empty tab, not the loader, during a manual refresh', async () => {
  $shellChoice.set(false)
  mount()
  await screen.findByRole('button', { name: 'cached.md' })
  fireEvent.click(screen.getByRole('button', { name: /^Links\s*0$/ }))
  getSessionMessages.mockReturnValueOnce(new Promise(() => {}))

  fireEvent.click(screen.getByRole('button', { name: 'Refresh artifacts' }))

  expect(screen.getByRole('button', { name: 'Refreshing artifacts' })).toBeTruthy()
  expect(screen.getByText('No artifacts found')).toBeTruthy()
})

it('classic keeps the selected page while later sessions finish indexing', async () => {
  $shellChoice.set(false)
  listAllProfileSessions.mockResolvedValueOnce({
    sessions: [
      { id: 'first', title: 'First', profile: 'default' },
      { id: 'second', title: 'Second', profile: 'default' },
      { id: 'third', title: 'Third', profile: 'default' }
    ]
  })
  const firstFiles = Array.from({ length: 101 }, (_, i) => `MEDIA:/workspace/file-${i}.md`).join('\n')
  const second = Promise.withResolvers<Awaited<ReturnType<typeof getSessionMessages>>>()
  const third = Promise.withResolvers<Awaited<ReturnType<typeof getSessionMessages>>>()
  getSessionMessages
    .mockResolvedValueOnce({
      session_id: 'first',
      messages: [{ role: 'assistant', timestamp: 1000, content: firstFiles }]
    })
    .mockReturnValueOnce(second.promise)
    .mockReturnValueOnce(third.promise)

  await act(async () => {
    mount()
  })

  fireEvent.click(screen.getByRole('button', { name: 'Go to items page 2' }))
  expect(screen.getByRole('button', { name: 'Go to items page 2' }).getAttribute('aria-current')).toBe('page')
  expect(screen.getByText('101-101 of 101 items')).toBeTruthy()

  second.resolve(transcript('second', 2000))
  await screen.findByRole('button', { name: /^Files\s*102$/ })
  expect(screen.getByRole('button', { name: 'Go to items page 2' }).getAttribute('aria-current')).toBe('page')
  expect(screen.getByText('101-102 of 102 items')).toBeTruthy()

  third.resolve(transcript('third', 3000))
  await screen.findByRole('button', { name: /^Files\s*103$/ })
  expect(screen.getByRole('button', { name: 'Go to items page 2' }).getAttribute('aria-current')).toBe('page')
  expect(screen.getByText('101-103 of 103 items')).toBeTruthy()
})
