import { type PluginRestOptions, type PluginStorage, queryClient } from '@hermes/plugin-sdk'
import { QueryObserver } from '@tanstack/react-query'
import { afterEach, expect, it, vi } from 'vitest'

import { $boardSlug, bindApi, boardKey, boardsKey, fetchBoard, fetchBoards, fetchStats, statsKey } from './api'

// The notifier reads the board once for its own baseline; this counts the page's reads.
vi.mock('./completion-notify', () => ({ bindCompletionNotify: vi.fn(), onKanbanEventsFrame: vi.fn(async () => false) }))

const storage: PluginStorage = {
  get: <T>(key: string, fallback: T) => (key === 'boardSlug' ? ('ops' as T) : fallback),
  remove: vi.fn(),
  set: vi.fn()
}

afterEach(() => {
  $boardSlug.set('')
  queryClient.clear()
  vi.useRealTimers()
})

// A 2,000-card board takes longer to read than agents take to write the next event. Every frame used
// to restart the read, so the board stood still for as long as they kept writing.
it('keeps showing changes while events arrive faster than the board can be read', async () => {
  vi.useFakeTimers()

  let latest = 10
  let reads = 0
  let open = 0
  let mostOpen = 0

  const rest = async <T>(path: string, _opts?: PluginRestOptions): Promise<T> => {
    if (!path.startsWith('/board?')) {
      return { boards: [], current: 'ops' } as T
    }

    reads += 1
    mostOpen = Math.max(mostOpen, (open += 1))
    const answer = latest
    await new Promise(resolve => setTimeout(resolve, 1_000))
    open -= 1

    return { assignees: [], columns: [], latest_event_id: answer, now: 0, tenants: [] } as T
  }

  queryClient.setQueryData(boardKey('local', 'ops', false), { columns: [], latest_event_id: latest })
  let frame: (data: unknown) => void = () => undefined

  const dispose = bindApi(rest, storage, (_path, onMessage) => {
    frame = onMessage

    return vi.fn()
  })

  const page = new QueryObserver<{ latest_event_id: number }>(queryClient, {
    queryFn: () => fetchBoard(false) as Promise<{ latest_event_id: number }>,
    queryKey: boardKey('local', 'ops', false),
    staleTime: Infinity
  })

  const stop = page.subscribe(() => undefined)

  // Ten seconds of an agent writing three times a second.
  for (let i = 0; i < 30; i += 1) {
    latest += 1
    frame({ cursor: latest, events: [{ id: latest, kind: 'edited', task_id: 't_1' }] })
    await vi.advanceTimersByTimeAsync(300)
  }

  expect(page.getCurrentResult().data?.latest_event_id).toBeGreaterThan(30)
  expect(mostOpen).toBe(1)
  expect(reads).toBeLessThanOrEqual(6)

  // And the last write is shown once they stop.
  await vi.advanceTimersByTimeAsync(5_000)
  expect(page.getCurrentResult().data?.latest_event_id).toBe(latest)

  stop()
  dispose()
})

it('does not hold the board back for slow counts', async () => {
  vi.useFakeTimers()

  let reads = 0

  const rest = async <T>(path: string, _opts?: PluginRestOptions): Promise<T> => {
    const board = path.startsWith('/board?')

    reads += board ? 1 : 0
    await new Promise(resolve => setTimeout(resolve, board ? 100 : 30_000))

    return { boards: [], by_status: {}, columns: [], current: 'ops', latest_event_id: 10 } as T
  }

  // The socket opens from the cached board.
  queryClient.setQueryData(boardKey('local', 'ops', false), { columns: [], latest_event_id: 10 })
  let frame: (data: unknown) => void = () => undefined

  const dispose = bindApi(rest, storage, (_path, onMessage) => {
    frame = onMessage

    return vi.fn()
  })

  const stops = [
    { queryFn: () => fetchBoard(false) as Promise<unknown>, queryKey: boardKey('local', 'ops', false) },
    { queryFn: () => fetchBoards() as Promise<unknown>, queryKey: boardsKey('local') },
    { queryFn: () => fetchStats('ops') as Promise<unknown>, queryKey: statsKey('local', 'ops') }
  ].map(query => {
    queryClient.setQueryData(query.queryKey, { columns: [], latest_event_id: 10 })

    return new QueryObserver<unknown>(queryClient, {
      queryFn: query.queryFn,
      queryKey: query.queryKey,
      staleTime: Infinity
    }).subscribe(() => undefined)
  })

  for (const id of [11, 12]) {
    frame({ cursor: id, events: [{ id, kind: 'edited', task_id: 't_1' }] })
    await vi.advanceTimersByTimeAsync(50)
  }

  await vi.advanceTimersByTimeAsync(1_000)
  expect(reads).toBe(2)

  stops.forEach(stop => stop())
  dispose()
})
