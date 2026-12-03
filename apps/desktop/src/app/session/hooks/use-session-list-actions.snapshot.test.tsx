import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { SessionInfo, SidebarSessionsResponse } from '@/hermes'
import { setPrimaryGateway, setPrimaryGatewayConnection } from '@/store/gateway'
import { $sessions, setConnection, setSessions } from '@/store/session'
import {
  $sidebarSnapshotRefreshing,
  _resetSidebarSnapshotForTests,
  readSidebarSnapshot,
  saveSidebarSnapshot,
  sidebarSnapshotScopeForProfile
} from '@/store/sidebar-snapshot'

import { deferred } from '../../../test/deferred'

import { useSessionListActions } from './use-session-list-actions'

const listSidebarSessions = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getCronJobs: vi.fn(async () => []),
  listSidebarSessions: (...args: unknown[]) => listSidebarSessions(...args)
}))

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    id,
    last_active: 1_000,
    message_count: 3,
    profile: 'default',
    source: 'desktop',
    started_at: 900,
    title: `Chat ${id}`,
    ...extra
  }) as SessionInfo

const page = (sessions: SessionInfo[]): SidebarSessionsResponse => ({
  recents: { sessions },
  cron: { sessions: [] },
  messaging: { sessions: [] }
})

const localConnection = (): void => {
  setConnection({ baseUrl: 'http://local', connectionId: 'local', isFullscreen: false, mode: 'local' } as never)
}

beforeEach(() => {
  window.localStorage.clear()
  listSidebarSessions.mockReset()
  setSessions([])
  _resetSidebarSnapshotForTests()
  localConnection()
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' } as never)
})

afterEach(() => {
  setSessions([])
  _resetSidebarSnapshotForTests()
})

it('paints the cached page before the first live sidebar RPC resolves', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')

  saveSidebarSnapshot(scope, [row('cached-a'), row('cached-b', { last_active: 2_000 })])

  const pending = deferred<SidebarSessionsResponse>()
  listSidebarSessions.mockReturnValueOnce(pending.promise)

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
  let refresh!: Promise<void>

  act(() => {
    refresh = result.current.refreshSessions()
  })

  // The RPC is still in flight, yet the sidebar already has rows.
  expect($sessions.get().map(session => session.id)).toEqual(['cached-b', 'cached-a'])
  expect($sidebarSnapshotRefreshing.get()).toBe(true)

  await act(async () => {
    pending.resolve(page([row('cached-b', { title: 'Live b' }), row('live-c')]))
    await refresh
  })

  expect($sessions.get().map(session => session.id)).toEqual(['cached-b', 'live-c'])
  expect($sidebarSnapshotRefreshing.get()).toBe(false)
  expect(readSidebarSnapshot(scope)!.map(session => session.id)).toEqual(['cached-b', 'live-c'])
})

it('clears the cached page when the live sidebar comes back empty', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')

  saveSidebarSnapshot(scope, [row('deleted-everywhere')])

  listSidebarSessions.mockResolvedValueOnce(page([]))

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

  await act(async () => {
    await result.current.refreshSessions()
  })

  expect($sessions.get()).toEqual([])
  expect(readSidebarSnapshot(scope)).toBeNull()
})
