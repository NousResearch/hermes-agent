// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as apiClient from '@/api/client'
import { resetSidebarBatchCapability } from '@/api/sessions'
import { $agentChatPages, agentChatPage, resetAgentChatPages } from '@/store/agent-chat-pages'
import { $sessionsLimit, $sidebarHideMessaging, resetSessionsLimit, SIDEBAR_SESSIONS_PAGE_SIZE } from '@/store/layout'
import { $profiles, ALL_PROFILES } from '@/store/profile'
import {
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessions,
  setSessions
} from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'
import type { SessionInfo } from '@/types/hermes'

import { useSessionListActions } from './use-session-list-actions'

const CEILING = 500
const recency = (row: SessionInfo) => row.last_active ?? 0

const chats = (profile: string, count: number, newest: number, extra: Partial<SessionInfo> = {}) =>
  Array.from({ length: count }, (_, i) =>
    makeSessionInfo({ id: `${profile}-${i}`, last_active: newest - i, profile, title: `${profile} ${i}`, ...extra })
  )

/** The backend's own paging: a recency window capped at 500 rows, then every pin it cut off. */
const pageOf = (rows: SessionInfo[], offset: number, limit: number) => {
  const sorted = [...rows].sort((a, b) => recency(b) - recency(a))
  const end = offset + Math.min(limit, CEILING)

  return [...sorted.slice(offset, end), ...sorted.slice(end).filter(row => row.pinned)]
}

describe('paging one agent of the all-agents list', () => {
  let stored: SessionInfo[] = []
  // Rows of another connected machine, spliced into the shared list only.
  let elsewhere: SessionInfo[] = []
  let withCounts = true
  let messagingPart: { profile_totals?: Record<string, number>; sessions: SessionInfo[] } = { sessions: [] }
  let agentTotals: Record<string, Record<string, number>> | undefined
  let otherMachine: SessionInfo[] = []
  let uncovered: string[] = []
  let onTargetedRead: ((offset: number) => Promise<void> | void) | undefined
  let reads: { connectionId?: null | string; limit: number; offset: number; profile: string }[] = []

  const archive = (id: string) => (stored = stored.filter(row => row.id !== id))
  const pin = (id: string, pinned: boolean) => (stored = stored.map(row => (row.id === id ? { ...row, pinned } : row)))
  const unlist = (id: string) => setSessions(rows => rows.filter(row => row.id !== id))

  const idsOf = (profile: string) =>
    $sessions
      .get()
      .filter(row => row.profile === profile && !row.connection_id)
      .map(row => row.id)

  const storedIds = (profile: string) => stored.filter(row => row.profile === profile).map(row => row.id)
  const hasMore = (profile: string) => $sessionProfilesTruncated.get()[profile]

  const mount = async (scope = ALL_PROFILES) => {
    const { result } = renderHook(() => useSessionListActions({ profileScope: scope }))
    await act(async () => result.current.refreshSessions())

    return {
      loadMore: (profile?: string, connectionId: null | string = null) =>
        act(async () => result.current.loadMoreSessions(profile ? { connectionId, profile } : undefined)),
      refresh: () => act(async () => result.current.refreshSessions()),
      result
    }
  }

  beforeEach(() => {
    stored = []
    elsewhere = []
    withCounts = true
    messagingPart = { sessions: [] }
    agentTotals = undefined
    otherMachine = []
    uncovered = []
    onTargetedRead = undefined
    reads = []
    resetSidebarBatchCapability()
    $sessions.set([])
    $messagingSessions.set([])
    $sessionProfilesTruncated.set({})
    $selectedStoredSessionId.set(null)
    resetSessionsLimit()
    resetAgentChatPages()
    $profiles.set([{ name: 'busy' }, { name: 'quiet' }] as typeof $profiles.value)
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(async request => {
      const url = new URL(request.path, 'http://backend.test')
      const number = (key: string) => Number(url.searchParams.get(key))

      if (url.pathname === '/api/profiles/sessions/sidebar') {
        const limit = Math.min(number('recents_limit'), CEILING)
        const scope = url.searchParams.get('recents_profile')
        const listed = stored.filter(row => row.source !== 'telegram' && (scope === 'all' || row.profile === scope))
        const profiles = [...new Set(listed.map(row => row.profile ?? 'default'))]
        const count = (profile: string) => listed.filter(row => row.profile === profile).length
        const page = pageOf(listed, 0, limit)

        return {
          cron: { sessions: [] },
          messaging: messagingPart,
          recents: {
            ...(agentTotals ? { agent_totals: agentTotals } : {}),
            uncovered_connections: uncovered,
            sessions: [...page, ...elsewhere],
            ...(withCounts
              ? {
                  // What the backend says today: judged before the shared window cuts the profile.
                  profiles_truncated: Object.fromEntries(profiles.map(name => [name, count(name) >= limit])),
                  profiles_usage: Object.fromEntries(
                    profiles.map(name => [name, { cost_usd: 0, sessions: count(name), tokens: 0 }])
                  )
                }
              : {
                  // Electron's multi-machine answer: window-accurate flags and no counts.
                  profiles_truncated: Object.fromEntries(
                    profiles.map(name => [name, page.filter(row => row.profile === name).length < count(name)])
                  )
                })
          }
        } as never
      }

      if (url.pathname === '/api/profiles/sessions') {
        const profile = url.searchParams.get('profile') ?? ''
        const offset = number('offset')
        reads.push({ connectionId: request.connectionId, limit: number('limit'), offset, profile })
        const own = (request.connectionId ? otherMachine : stored).filter(row => row.profile === profile)
        const answer = { sessions: pageOf(own, offset, number('limit')), total: own.length }
        await onTargetedRead?.(offset)

        return { ...answer, profile_totals: { [profile]: answer.total } } as never
      }

      return [] as never
    })
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    $sessions.set([])
    $sessionProfilesTruncated.set({})
    resetSessionsLimit()
    resetAgentChatPages()
    $profiles.set([])
  })

  it('reaches every chat of an agent buried past the ceiling, once each, and then stops', async () => {
    stored = [...chats('busy', 620, 10_000), ...chats('quiet', 120, 1_000)]
    pin('quiet-110', true)
    const list = await mount()
    const busyBefore = idsOf('busy')
    expect(idsOf('quiet')).toEqual(['quiet-110'])
    expect(hasMore('quiet')).toBe(true)

    for (let clicks = 0; hasMore('quiet'); clicks += 1) {
      expect(clicks).toBeLessThan(3)
      await list.loadMore('quiet')
    }

    expect(idsOf('quiet').sort()).toEqual(storedIds('quiet').sort())
    expect(idsOf('busy')).toEqual(busyBefore)
    expect($sessionsLimit.get()).toBe(SIDEBAR_SESSIONS_PAGE_SIZE)

    await list.refresh()
    expect(idsOf('quiet').sort()).toEqual(storedIds('quiet').sort())
    expect(hasMore('quiet')).toBe(false)
  })

  it('pages one agent past the largest page the backend returns', async () => {
    stored = [...chats('busy', 60, 100_000), ...chats('quiet', 620, 10_000)]
    $sessionsLimit.set(CEILING)
    const list = await mount()

    for (let clicks = 0; hasMore('quiet'); clicks += 1) {
      expect(clicks).toBeLessThan(5)
      await list.loadMore('quiet')
    }

    expect(idsOf('quiet')).toEqual(storedIds('quiet'))
  })

  it('gets past a first page made only of pins', async () => {
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 120, 1_000)]
    stored = stored.map((row, index) => (index >= 60 && index < 110 ? { ...row, pinned: true } : row))
    const list = await mount()

    for (let clicks = 0; hasMore('quiet'); clicks += 1) {
      expect(clicks).toBeLessThan(3)
      await list.loadMore('quiet')
      await list.refresh()
    }

    expect(idsOf('quiet')).toHaveLength(120)
  })

  it('leaves an agent whose chats all arrived without another page', async () => {
    stored = [...chats('busy', 10, 1_000), ...chats('quiet', 2, 500)]
    await mount()
    expect(hasMore('busy')).toBe(false)
    expect(hasMore('quiet')).toBe(false)
    expect(reads).toEqual([])
  })

  it('keeps paged rows when the shared limit was raised past the ceiling', async () => {
    stored = [...chats('busy', 620, 10_000), ...chats('quiet', 5, 1_000)]
    $sessionsLimit.set(CEILING + SIDEBAR_SESSIONS_PAGE_SIZE)
    const list = await mount()
    await list.loadMore('quiet')
    await list.refresh()
    expect(idsOf('quiet')).toHaveLength(5)
    expect(hasMore('quiet')).toBe(false)
  })

  it('skips no chat when one is archived between two pages', async () => {
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 120, 1_000)]
    const list = await mount()
    await list.loadMore('quiet')
    archive('quiet-3')
    unlist('quiet-3')
    await list.loadMore('quiet')
    await list.loadMore('quiet')
    expect(idsOf('quiet')).toEqual(storedIds('quiet'))
    expect(hasMore('quiet')).toBe(false)
  })

  it.each([true, false])('follows archive, Undo and unpin after paging (backend counts: %s)', async counts => {
    withCounts = counts
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 5, 1_000)]
    pin('quiet-4', true)
    const list = await mount()
    await list.loadMore('quiet')
    expect(idsOf('quiet')).toEqual(storedIds('quiet'))

    pin('quiet-4', false)
    await list.refresh()
    expect(idsOf('quiet')).toEqual(storedIds('quiet'))

    // Archived by another client, so nothing here was told; then restored.
    const before = stored
    archive('quiet-2')
    await list.refresh()
    expect(idsOf('quiet')).toEqual(['quiet-0', 'quiet-1', 'quiet-3', 'quiet-4'])
    stored = before
    await list.refresh()
    expect(idsOf('quiet')).toEqual(storedIds('quiet'))
    expect(hasMore('quiet')).toBe(false)
  })

  it('starts over after a gateway switch wipes the list, even on the same connection', async () => {
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 5, 1_000)]
    const list = await mount()
    await list.loadMore('quiet')
    act(() => {
      $sessions.set([])
      $sessionProfilesTruncated.set({})
      resetSessionsLimit()
      resetAgentChatPages()
    })
    await list.refresh()
    expect(idsOf('quiet')).toEqual([])
    expect(hasMore('quiet')).toBe(true)
    await list.loadMore('quiet')
    expect(idsOf('quiet')).toHaveLength(5)
  })

  it('does not lose a click to a refresh that lands during the read', async () => {
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 5, 1_000)]
    const list = await mount()

    onTargetedRead = async () => {
      onTargetedRead = undefined
      await list.result.current.refreshSessions()
    }

    await list.loadMore('quiet')
    expect(idsOf('quiet')).toHaveLength(5)
    expect(hasMore('quiet')).toBe(false)
  })

  it('pages the same way when the list spans machines, without touching a same-named agent there', async () => {
    withCounts = false
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 70, 1_000)]
    elsewhere = chats('quiet', 1, 900, { connection_id: 'studio', id: 'studio-chat' })
    const list = await mount()
    expect(hasMore('quiet')).toBe(true)
    await list.loadMore('quiet')
    expect(hasMore('quiet')).toBe(true)
    await list.loadMore('quiet')
    await list.refresh()
    expect(idsOf('quiet')).toHaveLength(70)
    expect(hasMore('quiet')).toBe(false)
    expect($sessions.get().filter(row => row.connection_id === 'studio')).toHaveLength(1)
  })

  it('still offers the older messaging chats after paging with them hidden', async () => {
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 20, 1_000)]
    messagingPart = {
      profile_totals: { quiet: 150 },
      sessions: chats('quiet', 100, 900, { source: 'telegram' }).map(row => ({ ...row, id: `tg-${row.id}` }))
    }
    const list = await mount()
    $sidebarHideMessaging.set(true)
    await list.loadMore('quiet')
    $sidebarHideMessaging.set(false)

    expect(agentChatPage($agentChatPages.get(), { connectionId: null, profile: 'quiet' }, null)).toMatchObject({
      messaging: true,
      recents: false,
      total: 170
    })
  })

  it('reports a failed read and leaves the agent pageable', async () => {
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 5, 1_000)]
    const list = await mount()

    onTargetedRead = () => {
      throw new Error('store is locked')
    }

    await expect(list.result.current.loadMoreSessions({ connectionId: null, profile: 'quiet' })).rejects.toThrow(
      'store is locked'
    )
    expect(hasMore('quiet')).toBe(true)
    onTargetedRead = undefined
    await list.loadMore('quiet')
    expect(idsOf('quiet')).toHaveLength(5)

    // A later refresh that cannot read the agent keeps the chats it already listed.
    onTargetedRead = () => {
      throw new Error('store is locked')
    }

    await list.refresh()
    expect(idsOf('quiet')).toHaveLength(5)
  })

  it.each([
    {
      error: 'Timed out connecting to Hermes backend after 10000ms',
      limit: 1,
      says: 'keeps the opened chats after a timeout'
    },
    { error: '404: Not Found', limit: 2, says: 'grows the shared page when the machine cannot list one agent' }
  ])('$says on another machine', async ({ error, limit }) => {
    withCounts = false
    stored = chats('busy', 5, 1_000)
    otherMachine = chats('quiet', 120, 900, { connection_id: 'studio' }).map(row => ({
      ...row,
      id: `studio-${row.id}`
    }))
    elsewhere = otherMachine.slice(0, 5)
    const list = await mount()
    const there = () => $sessions.get().filter(row => row.connection_id === 'studio').length
    const click = () => list.result.current.loadMoreSessions({ connectionId: 'studio', profile: 'quiet' })
    await act(click)
    const opened = there()
    expect(opened).toBeGreaterThan(5)

    onTargetedRead = () => {
      throw new Error(error)
    }

    const outcome = await act(() =>
      click().then(
        () => 'done',
        (reason: Error) => reason.message
      )
    )
    onTargetedRead = undefined
    await list.refresh()
    expect($sessionsLimit.get()).toBe(SIDEBAR_SESSIONS_PAGE_SIZE * limit)

    if (limit === 1) {
      expect(outcome).toBe(error)
      expect(there()).toBe(opened)
    }
  })

  it('grows the shared window for no agent and for one this backend does not list', async () => {
    stored = chats('busy', 120, 10_000)
    const all = await mount()
    await all.loadMore()
    expect($sessionsLimit.get()).toBe(SIDEBAR_SESSIONS_PAGE_SIZE * 2)
    // An SSH agent's chats carry the name its own machine gives it.
    await all.loadMore('name-on-the-other-machine')
    expect($sessionsLimit.get()).toBe(SIDEBAR_SESSIONS_PAGE_SIZE * 3)
    expect(reads).toEqual([])
  })

  it('pages the only agent of a single-profile list past the ceiling', async () => {
    stored = chats('busy', 620, 10_000)
    $sessionsLimit.set(CEILING)
    const single = await mount('busy')

    for (let clicks = 0; hasMore('busy'); clicks += 1) {
      expect(clicks).toBeLessThan(4)
      await single.loadMore('busy')
    }

    expect(idsOf('busy')).toHaveLength(620)
  })

  // A quiet agent's Telegram chats can sit behind another agent's page of them, too.
  it('lists the agent’s own messaging chats, and counts them', async () => {
    stored = [
      ...chats('busy', 60, 10_000),
      ...chats('quiet', 2, 1_000),
      ...chats('quiet', 3, 500, { source: 'telegram' })
    ]
    stored = stored.map(row => (row.source === 'telegram' ? { ...row, id: `tg-${row.id}` } : row))
    const list = await mount()
    await list.loadMore('quiet')
    expect(idsOf('quiet')).toHaveLength(2)
    expect($messagingSessions.get().map(row => row.id)).toEqual(['tg-quiet-0', 'tg-quiet-1', 'tg-quiet-2'])
    expect(agentChatPage($agentChatPages.get(), { connectionId: null, profile: 'quiet' }, null)).toMatchObject({
      messaging: false,
      recents: false,
      total: 5
    })
  })

  it('pages an agent of another machine that counts nothing and lists only its busier neighbour', async () => {
    withCounts = false
    stored = chats('busy', 5, 1_000)
    const there = [
      ...chats('busy', 50, 10_000, { connection_id: 'studio' }),
      ...chats('quiet', 5, 900, { connection_id: 'studio' })
    ].map(row => ({ ...row, id: `studio-${row.id}` }))
    elsewhere = there.slice(0, 50)
    otherMachine = there
    const list = await mount()
    await list.loadMore('quiet', 'studio')

    expect($sessions.get().filter(row => row.connection_id === 'studio' && row.profile === 'quiet')).toHaveLength(5)
  })

  it('pages an agent of another machine on that machine, not the same name here', async () => {
    withCounts = false
    stored = [...chats('busy', 60, 10_000), ...chats('quiet', 5, 1_000)]
    const there = chats('quiet', 70, 900, { connection_id: 'studio' }).map(row => ({ ...row, id: `studio-${row.id}` }))
    elsewhere = there.slice(0, 1)
    agentTotals = { '': { busy: 60, quiet: 5 }, studio: { quiet: 70 } }
    const list = await mount()
    const studio = { connectionId: 'studio', profile: 'quiet' }
    const page = () => agentChatPage($agentChatPages.get(), studio, null)
    expect(page()).toMatchObject({ loaded: 1, recents: true, total: 70 })
    otherMachine = there
    await list.loadMore('quiet', 'studio')
    await list.loadMore('quiet', 'studio')
    expect($sessions.get().filter(row => row.connection_id === 'studio')).toHaveLength(70)
    expect(page()).toMatchObject({ recents: false, total: 70 })
    expect(idsOf('quiet')).toEqual([])
    expect(reads.every(read => read.connectionId === 'studio')).toBe(true)

    // It went offline: its list stops asking, and the rest of the sidebar still answers.
    uncovered = ['studio']
    reads.length = 0
    await list.refresh()
    expect(reads).toEqual([])
    expect($sessions.get().filter(row => row.connection_id === 'studio')).toHaveLength(70)
  })
})
