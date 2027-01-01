// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as apiClient from '@/api/client'
import { resetSidebarBatchCapability } from '@/api/sessions'
import { $agentChatPages, resetAgentChatPages } from '@/store/agent-chat-pages'
import { SIDEBAR_SESSIONS_PAGE_SIZE as PAGE, resetSessionsLimit } from '@/store/layout'
import { $profiles, ALL_PROFILES } from '@/store/profile'
import {
  $messagingPlatformTotals,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessionProfilesUsage,
  $sessions,
  MESSAGING_SECTION_LIMIT
} from '@/store/session'
import { listEveryArchivedSession } from '@/store/sidebar-archive'
import { makeSessionInfo } from '@/test/session-info'

import { createSessionListSync } from '../../../../electron/session-list-sync'
import { fakeSessionBackend } from '../../../../electron/session-list-sync.test-helpers'

import { useSessionListActions } from './use-session-list-actions'

type Backend = ReturnType<typeof fakeSessionBackend>

const chat = (id: string, at: number, extra = {}) =>
  makeSessionInfo({
    id,
    last_active: at,
    message_count: 2,
    profile: 'busy',
    source: 'cli',
    started_at: at,
    title: id,
    ...extra
  })

function seeded(cursors: boolean): Backend {
  const b = fakeSessionBackend({ cursors, profiles: ['busy', 'quiet'] })

  for (let i = 0; i < 180; i++) {
    b.add(chat(`b${i}`, 10_000 - i))
    b.add(chat(`q${i}`, 9_990 - i * 3, { profile: 'quiet' }))
    b.add(chat(`m${i}`, 9_999.5 - i, { source: 'telegram' }))
  }

  b.add(chat('pinned', 100, { pinned: true }))
  b.add(chat('old', 50, { archived: true }))

  return b
}

function reset() {
  resetSidebarBatchCapability()
  $sessions.set([])
  $messagingSessions.set([])
  $sessionProfilesTruncated.set({})
  $sessionProfilesUsage.set({})
  $messagingPlatformTotals.set({})
  $selectedStoredSessionId.set(null)
  resetSessionsLimit()
  resetAgentChatPages()
  $profiles.set([{ name: 'busy' }, { name: 'quiet' }] as typeof $profiles.value)
}

async function mount(b: Backend, scope: string, synced = true) {
  const sync = createSessionListSync()
  vi.spyOn(apiClient, 'hermesApi').mockImplementation(async request => {
    if (!request.path.startsWith('/api/profiles/sessions')) {
      return [] as never
    }

    return (synced ? sync.serve('gw', request.path, b.get) : b.get(request.path.replace(/&list_sync=\w+/, ''))) as never
  })
  const { result } = renderHook(() => useSessionListActions({ profileScope: scope }))
  await act(async () => result.current.refreshSessions())

  return {
    loadMore: (profile?: string) =>
      act(async () => result.current.loadMoreSessions(profile ? { connectionId: null, profile } : undefined)),
    morePlatform: () => act(async () => result.current.loadMoreMessagingForPlatform('telegram')),
    refresh: () => act(async () => result.current.refreshSessions())
  }
}

const view = () => ({
  messaging: $messagingSessions.get().map(r => r.id),
  pages: $agentChatPages.get(),
  platformTotals: $messagingPlatformTotals.get(),
  sessions: $sessions.get().map(r => [r.id, r.title, r.pinned, r.unread]),
  truncated: $sessionProfilesTruncated.get(),
  usage: $sessionProfilesUsage.get()
})

type Ui = Awaited<ReturnType<typeof mount>>

async function scenario(
  scope: string,
  synced: boolean,
  cursors: boolean,
  steps: (ui: Ui, b: Backend) => Promise<void>
) {
  cleanup()
  reset()
  const b = seeded(cursors)
  await steps(await mount(b, scope, synced), b)

  return view()
}

const change = (b: Backend) => {
  b.add(chat('fresh', 20_000))
  b.edit('b3', { title: 'renamed', unread: true })
  b.edit('b70', { archived: true })
  b.remove('b5')
  b.edit('b170', { pinned: true })
}

const scenarios: Array<[string, string, (ui: Ui, b: Backend) => Promise<void>]> = [
  [
    'the shared window',
    'busy',
    async (ui, b) => {
      await ui.loadMore()
      change(b)
      await ui.refresh()
      await ui.loadMore()
    }
  ],
  [
    'one agent',
    ALL_PROFILES,
    async (ui, b) => {
      await ui.loadMore('busy')
      await ui.loadMore('quiet')
      change(b)
      await ui.refresh()
      await ui.loadMore('busy')
    }
  ],
  [
    'one messaging platform',
    'busy',
    async ui => {
      await ui.morePlatform()
      await ui.refresh()
    }
  ]
]

describe('session lists over cursor paging', () => {
  beforeEach(reset)
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    reset()
    $profiles.set([])
  })

  it.each(scenarios)('shows %s as offset paging did, on a new and on an old backend', async (_name, scope, steps) => {
    const before = await scenario(scope, false, false, steps)
    expect(before.sessions.length).toBeGreaterThan(PAGE)
    expect(await scenario(scope, true, true, steps)).toEqual(before)
    expect(await scenario(scope, true, false, steps)).toEqual(before)
  })

  it('downloads one page per load more and only changes on refresh', async () => {
    const b = seeded(true)
    const ui = await mount(b, 'busy')
    b.reset()
    await ui.loadMore()
    expect(b.rowsServed()).toBe(PAGE)
    expect($sessions.get()).toHaveLength(2 * PAGE + 1)

    b.reset()
    b.edit('b80', { title: 'renamed' })
    await ui.refresh()
    expect(b.rowsServed()).toBe(1)
    expect($sessions.get().find(r => r.id === 'b80')?.title).toBe('renamed')

    b.reset()
    b.restore()
    await ui.refresh()
    expect(b.rowsServed()).toBeGreaterThan(2 * PAGE)
    expect($sessions.get()).toHaveLength(2 * PAGE + 1)
  })

  it('downloads about one page for an agent and one for a platform', async () => {
    const b = seeded(true)
    const ui = await mount(b, ALL_PROFILES)
    b.reset()
    await ui.loadMore('busy')
    expect(b.rowsServed()).toBeGreaterThan(0)
    expect(b.rowsServed()).toBeLessThanOrEqual(PAGE * 1.5)
    expect(b.calls.some(c => c.searchParams.has('cursor_paging'))).toBe(false)

    b.reset()
    await ui.morePlatform()
    expect(b.rowsServed()).toBe(Math.min(PAGE, 180 - MESSAGING_SECTION_LIMIT))
  })

  it('keeps the archived view current through changes', async () => {
    const b = seeded(true)
    await mount(b, 'busy')
    expect((await listEveryArchivedSession()).filter(r => r.archived).map(r => r.id)).toEqual(['old'])
    b.edit('b1', { archived: true })
    b.reset()
    expect((await listEveryArchivedSession()).filter(r => r.archived).map(r => r.id)).toEqual(['b1', 'old'])
    expect(b.rowsServed()).toBe(1)
  })
})
