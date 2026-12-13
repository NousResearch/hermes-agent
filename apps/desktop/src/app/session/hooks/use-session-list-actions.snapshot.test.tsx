import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { SessionInfo, SidebarSessionsResponse } from '@/hermes'
import { gatewayActivationEpoch, setPrimaryGateway, setPrimaryGatewayConnection } from '@/store/gateway'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import {
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoadError,
  setConnection,
  setSessions,
  setSessionsLoadError,
  setSessionsLoading
} from '@/store/session'
import { hasSettlementListAuthority } from '@/store/session-settlement-authority'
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

const remoteConnection = () =>
  ({
    baseUrl: 'https://gw.example:8443',
    connectionId: 'gw-1',
    isFullscreen: false,
    mode: 'remote',
    profile: 'default',
    token: 't',
    wsUrl: 'ws://x'
  }) as never

beforeEach(() => {
  window.localStorage.clear()
  listSidebarSessions.mockReset()
  setSessions([])
  setSessionsLoading(false)
  setSessionsLoadError(false)
  $selectedStoredSessionId.set(null)
  _resetSidebarSnapshotForTests()
  localConnection()
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' } as never)
})

afterEach(() => {
  setSessions([])
  $selectedStoredSessionId.set(null)
  _resetSidebarSnapshotForTests()
})

it('paints the cached page before the first live sidebar RPC resolves', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')!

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
  expect($sessions.get().every(row => !hasSettlementListAuthority(row))).toBe(true)

  await act(async () => {
    pending.resolve(page([row('cached-b', { title: 'Live b' }), row('live-c')]))
    await refresh
  })

  expect($sessions.get().map(session => session.id)).toEqual(['cached-b', 'live-c'])
  expect($sessions.get().every(hasSettlementListAuthority)).toBe(true)
  expect($sidebarSnapshotRefreshing.get()).toBe(false)
  expect(readSidebarSnapshot(scope)!.map(session => session.id)).toEqual(['cached-b', 'live-c'])
})

it('clears the cached page when the live sidebar comes back empty', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')!

  saveSidebarSnapshot(scope, [row('deleted-everywhere')])

  listSidebarSessions.mockResolvedValueOnce(page([]))

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

  await act(async () => {
    await result.current.refreshSessions()
  })

  expect($sessions.get()).toEqual([])
  expect(readSidebarSnapshot(scope)).toBeNull()
})

it('drops a deleted snapshot row even when it is the selected session', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')!

  saveSidebarSnapshot(scope, [row('ghost')])
  $selectedStoredSessionId.set('ghost')

  listSidebarSessions.mockResolvedValueOnce(page([]))

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

  await act(async () => {
    await result.current.refreshSessions()
  })

  expect($sessions.get()).toEqual([])
  expect(readSidebarSnapshot(scope)).toBeNull()
})

it('caches the page under the connection that actually served it after a machine switch', async () => {
  const localScope = sidebarSnapshotScopeForProfile('default')!
  const remote = remoteConnection()
  const remoteScope = sidebarSnapshotScopeForProfile('default', remote)!

  saveSidebarSnapshot(localScope, [row('local-cached')])
  saveSidebarSnapshot(remoteScope, [row('remote-cached')])

  const first = deferred<SidebarSessionsResponse>()
  const second = deferred<SidebarSessionsResponse>()
  listSidebarSessions.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
  let refresh!: Promise<void>

  act(() => {
    refresh = result.current.refreshSessions()
  })

  expect($sessions.get().map(session => session.id)).toEqual(['local-cached'])

  // The window re-points mid-request: the first page described the source it
  // just left, so the retry runs against the new machine.
  setConnection(remote)
  $gatewayActivationEpoch.set(gatewayActivationEpoch() + 1)

  await act(async () => {
    first.resolve(page([row('local-live')]))
    await Promise.resolve()
    await Promise.resolve()
    second.resolve(page([row('remote-live')]))
    await refresh
  })

  expect($sessions.get().map(session => session.id)).toEqual(['remote-live'])
  // The old machine's cache is untouched; the new page lands in its own scope.
  expect(readSidebarSnapshot(localScope)!.map(session => session.id)).toEqual(['local-cached'])
  expect(readSidebarSnapshot(remoteScope)!.map(session => session.id)).toEqual(['remote-live'])
})

it('surfaces a hard failure over a cache-painted list and clears the quiet busy state', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')!

  saveSidebarSnapshot(scope, [row('cached')])
  listSidebarSessions.mockRejectedValueOnce(new Error('gateway down'))

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

  await act(async () => {
    await expect(result.current.refreshSessions()).rejects.toThrow('gateway down')
  })

  expect($sessionsLoadError.get()).toBe(true)
  expect($sessions.get().every(row => !hasSettlementListAuthority(row))).toBe(true)
  expect($sidebarSnapshotRefreshing.get()).toBe(false)
  expect(readSidebarSnapshot(scope)!.map(session => session.id)).toEqual(['cached'])
})

it('keeps the cache when every row failed to scan instead of marking an empty page live', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')!

  saveSidebarSnapshot(scope, [row('kept')])
  listSidebarSessions.mockResolvedValueOnce({
    recents: { sessions: [], errors: [{ profile: 'default', error: 'disk I/O error' }] },
    cron: { sessions: [] },
    messaging: { sessions: [] }
  })

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

  await act(async () => {
    await result.current.refreshSessions()
  })

  expect($sessionsLoadError.get()).toBe(true)
  expect(readSidebarSnapshot(scope)!.map(session => session.id)).toEqual(['kept'])
})

it('does not grant live settlement authority to selected survivors absent from the fresh page', async () => {
  const held = row('selected-survivor')
  setSessions([held])
  $selectedStoredSessionId.set(held.id)
  listSidebarSessions.mockResolvedValueOnce(page([row('fresh-answer')]))
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
  await act(async () => {
    await result.current.refreshSessions()
  })
  expect($sessions.get().find(row => row.id === held.id)).toBeTruthy()
  expect(hasSettlementListAuthority($sessions.get().find(row => row.id === held.id)!)).toBe(false)
  expect(hasSettlementListAuthority($sessions.get().find(row => row.id === 'fresh-answer')!)).toBe(true)
})
