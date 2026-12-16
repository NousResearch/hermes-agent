// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { SessionInfo } from '@/types/hermes'

import { isDeltaTargetCurrent, nextDeltaFenceTick } from './delta-refresh-watermarks'
import { $sidebarShowArchived } from './layout'
import { resetLiveSync } from './live-sync'
import {
  $archivedSessions,
  $archivedSessionsLoading,
  listEveryArchivedSession,
  loadArchivedSessions,
  refreshArchivedSessionsSoon
} from './sidebar-archive'

const listAllProfileSessions = vi.hoisted(() => vi.fn())

vi.mock('@/api/sessions', () => ({
  listAllProfileSessions
}))

const PAGE_SIZE = 500

const row = (id: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    id,
    archived: true,
    input_tokens: 0,
    output_tokens: 0,
    message_count: 1,
    started_at: 1,
    last_active: 1,
    source: 'desktop',
    tool_call_count: 0,
    ...overrides
  }) as SessionInfo

/** A back-filled pinned row: appended past the window by the server, ignores
 * the archived filter, and repeats on every page whose window covers it. */
const pinnedRow = (id: string): SessionInfo => row(id, { archived: false, pinned: true })

/** `id`-numbered archived rows for a full page of the given size. */
const page = (from: number, count: number): SessionInfo[] =>
  Array.from({ length: count }, (_, i) => row(`a-${from + i}`))

beforeEach(() => {
  resetLiveSync()
  $sidebarShowArchived.set(false)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $archivedSessions.set([])
  listAllProfileSessions.mockReset()
})

describe('loadArchivedSessions', () => {
  it('keeps same-id archived sessions from different profiles across pages', async () => {
    listAllProfileSessions
      .mockResolvedValueOnce({
        sessions: [row('same', { profile: 'default' }), ...page(1, PAGE_SIZE - 1)],
        total: PAGE_SIZE + 1
      })
      .mockResolvedValueOnce({ sessions: [row('same', { profile: 'work' })], total: PAGE_SIZE + 1 })

    const sessions = await listEveryArchivedSession()

    expect(sessions.filter(session => session.id === 'same').map(session => session.profile)).toEqual([
      'default',
      'work'
    ])
  })

  it('keeps the last successful result when a refresh fails', async () => {
    const existing = { id: 'archived-1', title: 'Keep me' } as SessionInfo
    $archivedSessions.set([existing])
    listAllProfileSessions.mockRejectedValue(new Error('offline'))

    await loadArchivedSessions()

    expect($archivedSessions.get()).toEqual([existing])
  })

  it('does not publish the previous connection rows after a switch mid-load', async () => {
    let resolvePrevious!: (page: unknown) => void
    let resolveCurrent!: (page: unknown) => void

    listAllProfileSessions
      .mockImplementationOnce(() => new Promise(resolve => (resolvePrevious = resolve)))
      .mockImplementationOnce(() => new Promise(resolve => (resolveCurrent = resolve)))

    $apiRequestScope.setKey('connectionId', 'conn-a')
    const previous = loadArchivedSessions()
    $apiRequestScope.setKey('connectionId', 'conn-b')
    const current = loadArchivedSessions()

    // The new connection's reload must fetch, not be swallowed by A's flag.
    expect(listAllProfileSessions).toHaveBeenCalledTimes(2)

    resolveCurrent({ sessions: [row('b-archived')], total: 1 })
    await current
    resolvePrevious({ sessions: [row('a-archived')], total: 1 })
    await previous

    expect($archivedSessions.get().map(session => session.id)).toEqual(['b-archived'])
    expect($archivedSessionsLoading.get()).toBe(false)
  })

  it('clears the previous connection rows when a load starts on a new one', async () => {
    let resolveCurrent!: (page: unknown) => void

    listAllProfileSessions
      .mockResolvedValueOnce({ sessions: [row('a-archived')], total: 1 })
      .mockImplementationOnce(() => new Promise(resolve => (resolveCurrent = resolve)))

    $apiRequestScope.setKey('connectionId', 'conn-a')
    await loadArchivedSessions()
    $apiRequestScope.setKey('connectionId', 'conn-b')
    const current = loadArchivedSessions()

    expect($archivedSessions.get()).toEqual([])

    resolveCurrent({ sessions: [row('b-archived')], total: 1 })
    await current

    expect($archivedSessions.get().map(session => session.id)).toEqual(['b-archived'])
  })

  // Nothing else reloads on a scope switch: the sidebar effect watches only the Archived toggle
  // and background sync waits for a backend sessions.changed event.
  it('clears and reloads an open Archived view on a scope switch with no other trigger', async () => {
    $sidebarShowArchived.set(true)
    let resolveCurrent!: (page: unknown) => void

    listAllProfileSessions
      .mockResolvedValueOnce({ sessions: [row('a-archived')], total: 1 })
      .mockImplementationOnce(() => new Promise(resolve => (resolveCurrent = resolve)))

    await loadArchivedSessions()
    $apiRequestScope.setKey('profile', 'work')

    expect($archivedSessions.get()).toEqual([])
    expect(listAllProfileSessions).toHaveBeenCalledTimes(2)

    resolveCurrent({ sessions: [row('work-archived')], total: 1 })
    await vi.waitFor(() => expect($archivedSessions.get().map(session => session.id)).toEqual(['work-archived']))
    expect($archivedSessionsLoading.get()).toBe(false)
  })

  it('replaces a first load stranded by a scope switch while Archived is open', async () => {
    $sidebarShowArchived.set(true)
    let resolvePrevious!: (page: unknown) => void

    listAllProfileSessions
      .mockImplementationOnce(() => new Promise(resolve => (resolvePrevious = resolve)))
      .mockResolvedValueOnce({ sessions: [row('b-archived')], total: 1 })

    const previous = loadArchivedSessions()
    $apiRequestScope.setKey('connectionId', 'conn-b')

    await vi.waitFor(() => expect($archivedSessions.get().map(session => session.id)).toEqual(['b-archived']))
    resolvePrevious({ sessions: [row('a-archived')], total: 1 })
    await previous

    expect($archivedSessions.get().map(session => session.id)).toEqual(['b-archived'])
    expect($archivedSessionsLoading.get()).toBe(false)
  })

  it('clears a closed Archived view on a scope switch without fetching', async () => {
    $archivedSessions.set([row('a-archived')])

    $apiRequestScope.setKey('profile', 'work')

    expect($archivedSessions.get()).toEqual([])
    expect(listAllProfileSessions).not.toHaveBeenCalled()
  })
})

describe('listEveryArchivedSession', () => {
  it('keeps paging when a live pin displaced the last archived row', async () => {
    listAllProfileSessions
      .mockResolvedValueOnce({ sessions: [pinnedRow('pin-x'), ...page(0, PAGE_SIZE - 1)], total: PAGE_SIZE })
      .mockResolvedValueOnce({ sessions: [row(`a-${PAGE_SIZE - 1}`), pinnedRow('pin-x')], total: PAGE_SIZE })

    const sessions = await listEveryArchivedSession()

    expect(sessions.filter(session => session.archived)).toHaveLength(PAGE_SIZE)
    expect(sessions.filter(session => session.id === 'pin-x')).toHaveLength(1)
    expect(listAllProfileSessions).toHaveBeenCalledTimes(2)
  })

  it('stops past the total when only live pins arrive', async () => {
    // A row archived mid-load behind the cursor leaves the count one short,
    // and the backend still back-fills the live pin past the end.
    listAllProfileSessions.mockImplementation(async (...args: unknown[]) => {
      const offset = args[6] as number

      if (offset > 4 * PAGE_SIZE) {
        throw new Error('archived paging did not stop')
      }

      return { sessions: [...page(offset, Math.max(0, PAGE_SIZE - offset)), pinnedRow('pin-x')], total: PAGE_SIZE + 1 }
    })

    const sessions = await listEveryArchivedSession()

    expect(sessions.filter(session => session.archived)).toHaveLength(PAGE_SIZE)
    expect(listAllProfileSessions).toHaveBeenCalledTimes(2)
  })

  it('paginates until the backend total is loaded', async () => {
    const firstPage = Array.from({ length: PAGE_SIZE }, (_, i) => row(`a${i}`))

    listAllProfileSessions
      .mockResolvedValueOnce({ sessions: firstPage, total: PAGE_SIZE + 1, limit: PAGE_SIZE, offset: 0 })
      .mockResolvedValueOnce({ sessions: [row('c')], total: PAGE_SIZE + 1, limit: PAGE_SIZE, offset: PAGE_SIZE })

    await expect(listEveryArchivedSession()).resolves.toEqual([...firstPage, row('c')])
    expect(listAllProfileSessions).toHaveBeenNthCalledWith(1, PAGE_SIZE, 0, 'only', 'recent', 'all', {}, 0)
    expect(listAllProfileSessions).toHaveBeenNthCalledWith(2, PAGE_SIZE, 0, 'only', 'recent', 'all', {}, PAGE_SIZE)
  })

  it('stops on an empty page when profiles changed during pagination', async () => {
    const firstPage = Array.from({ length: PAGE_SIZE }, (_, i) => row(`a${i}`))

    listAllProfileSessions
      .mockResolvedValueOnce({ sessions: firstPage, total: 2 * PAGE_SIZE, limit: PAGE_SIZE, offset: 0 })
      .mockResolvedValueOnce({ sessions: [], total: 2 * PAGE_SIZE, limit: PAGE_SIZE, offset: PAGE_SIZE })

    await expect(listEveryArchivedSession()).resolves.toEqual(firstPage)
    expect(listAllProfileSessions).toHaveBeenCalledTimes(2)
  })

  it('advances the offset by the page size, not by the row count', async () => {
    // Server contract: a page returns limit window rows PLUS every back-filled
    // pinned row, so pages 1 and 2 here both hand back 200 archived rows and
    // a riding pin. The next offset must stay 200/400 regardless.
    listAllProfileSessions
      .mockResolvedValueOnce({
        sessions: [...page(0, PAGE_SIZE), pinnedRow('pin-x')],
        total: 2 * PAGE_SIZE + 1,
        limit: PAGE_SIZE,
        offset: 0
      })
      .mockResolvedValueOnce({
        sessions: [...page(PAGE_SIZE, PAGE_SIZE), pinnedRow('pin-x')],
        total: 2 * PAGE_SIZE + 1,
        limit: PAGE_SIZE,
        offset: PAGE_SIZE
      })
      .mockResolvedValueOnce({
        sessions: [row(`a-${2 * PAGE_SIZE}`)],
        total: 2 * PAGE_SIZE + 1,
        limit: PAGE_SIZE,
        offset: 2 * PAGE_SIZE
      })

    const sessions = await listEveryArchivedSession()

    // Every archived row plus the pin — none skipped, pin listed once.
    expect(sessions).toHaveLength(2 * PAGE_SIZE + 2)
    expect(sessions.filter(s => s.id === 'pin-x')).toHaveLength(1)
    expect(sessions.filter(s => s.archived).map(s => s.id)).toContain(`a-${2 * PAGE_SIZE}`)
    expect(listAllProfileSessions).toHaveBeenNthCalledWith(2, PAGE_SIZE, 0, 'only', 'recent', 'all', {}, PAGE_SIZE)
    expect(listAllProfileSessions).toHaveBeenNthCalledWith(3, PAGE_SIZE, 0, 'only', 'recent', 'all', {}, 2 * PAGE_SIZE)
  })

  it('loads every archived row when non-archived pins inflate each page', async () => {
    // Reviewer's worst case: 1000 archived rows; pins live outside the archive
    // and total counts only archived rows. pages 1-5 are full 200-row windows
    // each carrying 100 extra pin rows, so the row count crosses 1000 on page
    // 5 — the loop must still stop on the cursor, not on the inflated count.
    const total = 5 * PAGE_SIZE
    let calls = 0
    listAllProfileSessions.mockImplementation(async (...args: unknown[]) => {
      const offset = args[6] as number
      calls += 1
      const remaining = Math.max(0, Math.min(PAGE_SIZE, total - offset))
      const pins = Array.from({ length: 100 }, (_, i) => pinnedRow(`pin-${i}`))

      return {
        sessions: [...page(offset, remaining), ...pins],
        total,
        limit: PAGE_SIZE,
        offset
      }
    })

    const sessions = await listEveryArchivedSession()

    // 5 pages — the 6th request is never issued because the cursor has
    // reached total.
    expect(calls).toBe(5)
    expect(sessions.filter(s => s.archived)).toHaveLength(total)
    // The 100 distinct pins ride along once each, not once per page.
    expect(sessions.filter(s => !s.archived)).toHaveLength(100)
  })

  it('reads a deep archive in backend-sized pages so the merge path re-reads its prefix fewer times', async () => {
    // Review on #140972: the Electron merge path answers each page by reading
    // the whole prefix through offset + limit, so the page size sets how many
    // times that prefix is re-read. 650 archived rows: two requests, not four.
    const total = 650
    listAllProfileSessions.mockImplementation(async (...args: unknown[]) => {
      const [limit, , , , , , offset] = args as [number, number, string, string, string, object, number]

      return { sessions: page(offset, Math.max(0, Math.min(limit, total - offset))), total, limit, offset }
    })

    const sessions = await listEveryArchivedSession()

    expect(sessions).toHaveLength(total)
    expect(listAllProfileSessions).toHaveBeenCalledTimes(2)
    expect(listAllProfileSessions).toHaveBeenNthCalledWith(1, 500, 0, 'only', 'recent', 'all', {}, 0)
  })

  it('commits an archived delta watermark when loadArchivedSessions publishes, excluding failed profiles and uncovered connections', async () => {
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    const olderTick = nextDeltaFenceTick()

    listAllProfileSessions.mockResolvedValueOnce({
      errors: [{ error: 'locked', profile: 'coder' }],
      limit: PAGE_SIZE,
      offset: 0,
      sessions: [row('a-1', { profile: 'default' })],
      total: 1,
      uncovered_connections: ['homelab']
    })

    await loadArchivedSessions()

    expect($archivedSessions.get().map(s => s.id)).toEqual(['a-1'])
    // Covered owner is fenced so older unarchive deltas cannot evict the fresh archive row.
    expect(isDeltaTargetCurrent('archived', { connectionId: 'local', profile: 'default' }, olderTick)).toBe(false)
    // Failed profile on local and uncovered remote connection remain eligible for deltas.
    expect(isDeltaTargetCurrent('archived', { connectionId: 'local', profile: 'coder' }, olderTick)).toBe(true)
    expect(isDeltaTargetCurrent('archived', { connectionId: 'homelab', profile: 'default' }, olderTick)).toBe(true)
  })
})

describe('listEveryArchivedSession on a backend that never runs dry', () => {
  // The mock gives up after this many calls so an unbounded loop fails the test instead of hanging it.
  const GIVE_UP = 1000

  it('stops when a page repeats what came in instead of re-reading it forever', async () => {
    let calls = 0
    listAllProfileSessions.mockImplementation(async () => {
      calls += 1

      return calls > GIVE_UP ? { sessions: [], total: 0 } : { sessions: page(0, PAGE_SIZE), total: 1_000_000 }
    })

    await listEveryArchivedSession()

    expect(calls).toBe(2)
  })

  it('keeps paging past a page that holds only pins an earlier page back-filled', async () => {
    const recent = page(0, PAGE_SIZE)
    const pins = Array.from({ length: PAGE_SIZE }, (_, i) => row(`p-${i}`, { pinned: true }))
    const older = page(2 * PAGE_SIZE, PAGE_SIZE)
    listAllProfileSessions.mockImplementation(async (_limit, _min, _archived, _order, _profile, _opts, offset) =>
      offset === 0
        ? { sessions: [...recent, ...pins], total: 3 * PAGE_SIZE }
        : offset === PAGE_SIZE
          ? { sessions: pins, total: 3 * PAGE_SIZE }
          : { sessions: older, total: 3 * PAGE_SIZE }
    )

    const rows = await listEveryArchivedSession()

    expect(rows).toHaveLength(3 * PAGE_SIZE)
  })

  it('stops at its page cap when every page brings new rows past any real archive', async () => {
    let calls = 0
    listAllProfileSessions.mockImplementation(async () => {
      calls += 1

      return calls > GIVE_UP
        ? { sessions: [], total: 0 }
        : { sessions: page(calls * PAGE_SIZE, PAGE_SIZE), total: Number.MAX_SAFE_INTEGER }
    })

    await listEveryArchivedSession()

    expect(calls).toBeLessThan(GIVE_UP)
  })
})

describe('refreshArchivedSessionsSoon', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('coalesces a burst of archive-touching changes into a read every few seconds, ending on the last', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(Date.now() + 3_600_000)
    $sidebarShowArchived.set(true)
    const readAt: number[] = []
    listAllProfileSessions.mockImplementation(async () => {
      readAt.push(Date.now())

      return { sessions: [row('a-archived')], total: 1 }
    })

    // A cron completion every 1.5 s for 30 s, each touching an archived row.
    let lastEventAt = 0

    for (let event = 0; event < 20; event += 1) {
      lastEventAt = Date.now()
      refreshArchivedSessionsSoon()
      await vi.advanceTimersByTimeAsync(1_500)
    }

    await vi.advanceTimersByTimeAsync(15_000)

    expect(readAt.length).toBeLessThanOrEqual(4)
    // The trailing slot still reads what the last event changed.
    expect(readAt.at(-1)).toBeGreaterThanOrEqual(lastEventAt)
  })

  it('waits out the gap again when a direct load ran while a refresh was pending', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(Date.now() + 10_800_000)
    $sidebarShowArchived.set(true)
    const readAt: number[] = []
    listAllProfileSessions.mockImplementation(async () => {
      readAt.push(Date.now())

      return { sessions: [row('a-archived')], total: 1 }
    })

    await loadArchivedSessions()
    await vi.advanceTimersByTimeAsync(1_000)
    refreshArchivedSessionsSoon()
    await vi.advanceTimersByTimeAsync(7_000)
    // A profile switch or the Archived toggle reads directly, two seconds before the slot.
    await loadArchivedSessions()
    await vi.advanceTimersByTimeAsync(20_000)

    expect(readAt).toHaveLength(3)
    expect(readAt[2]! - readAt[1]!).toBeGreaterThanOrEqual(10_000)
  })

  it('skips the read when the Archived view closed before its slot', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(Date.now() + 7_200_000)
    $sidebarShowArchived.set(true)
    refreshArchivedSessionsSoon()
    $sidebarShowArchived.set(false)
    await vi.advanceTimersByTimeAsync(20_000)

    expect(listAllProfileSessions).not.toHaveBeenCalled()
  })
})
