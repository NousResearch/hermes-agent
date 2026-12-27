import { type PluginRestOptions, type PluginStorage, queryClient } from '@hermes/plugin-sdk'
import { QueryObserver } from '@tanstack/react-query'
import { afterEach, expect, it, vi } from 'vitest'

import { $boardSlug, bindApi, boardKey, fetchBoard } from './api'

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
