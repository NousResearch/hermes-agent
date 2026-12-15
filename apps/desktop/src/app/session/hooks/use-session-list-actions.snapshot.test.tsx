import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { SessionInfo, SidebarSessionsResponse } from '@/hermes'
import { gatewayActivationEpoch, setPrimaryGateway, setPrimaryGatewayConnection } from '@/store/gateway'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import { $pinnedSessionIds, $sessionsLimit } from '@/store/layout'
import { ALL_PROFILES } from '@/store/profile'
import {
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoadError,
  setConnection,
  setSessions,
  setSessionsLoadError,
  setSessionsLoading
} from '@/store/session'
import { $unconfirmedPinWrites } from '@/store/session-pin-sync'
import { tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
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

const pinnedPage = (sessions: SessionInfo[], pinned: SessionInfo[]): SidebarSessionsResponse =>
  ({
    recents: { sessions, pinned_oneshots: pinned } as SidebarSessionsResponse['recents'] & { pinned_oneshots: SessionInfo[] },
    cron: { sessions: [] },
    messaging: { sessions: [] }
  }) as SidebarSessionsResponse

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

  await act(async () => {
    pending.resolve(page([row('cached-b', { title: 'Live b' }), row('live-c')]))
    await refresh
  })

  expect($sessions.get().map(session => session.id)).toEqual(['cached-b', 'live-c'])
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

it('B6 reconciles pin-only rows with coverage and fences', async () => {
  const pinned = row('O1', { source: 'oneshot', pinned: true, _lineage_root_id: 'R' })
  const tip = { ...pinned, id: 'V', title: 'Current', _lineage_ids: ['R', 'O1', 'V'] }
  const scope = sidebarSnapshotScopeForProfile('default')!
  const limit = $sessionsLimit.get()
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
  const refresh = async (response: SidebarSessionsResponse) => {
    listSidebarSessions.mockResolvedValueOnce(response)
    await act(async () => { await result.current.refreshSessions() })
  }
  const ids = () => $sessions.get().map(item => item.id).sort()
  const full = (pins: SessionInfo[]) => pinnedPage([row('N')], pins)

  try {
    expect($pinnedSessionIds.get()).toEqual([])
    await refresh(full([pinned]))
    expect(ids()).toEqual(['N', 'O1'])
    await refresh(full([pinned]))
    expect(ids()).toEqual(['N', 'O1'])
    expect(listSidebarSessions.mock.calls[1][0].recentsLimit).toBe(limit)
    act(() => $pinnedSessionIds.set(['R']))
    listSidebarSessions.mockResolvedValueOnce(full([tip]))
    await act(async () => { await result.current.loadMoreSessions() })
    expect(listSidebarSessions.mock.calls[2][0].recentsLimit).toBeGreaterThan(limit)
    expect(ids()).toEqual(['N', 'V'])
    expect($sessions.get().find(item => item.id === 'V')?.title).toBe('Current')
    for (const unavailable of [
      { retry: true },
      { errors: [{ profile: 'default', error: 'locked' }] },
      { uncovered_connections: ['local'] }
    ]) {
      await refresh({ ...page([]), recents: { sessions: [row('N')], ...unavailable } })
      expect(ids()).toEqual(['N', 'V'])
    }

    const stale = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(stale.promise)
    let first!: Promise<void>
    act(() => { first = result.current.refreshSessions() })
    await refresh(full([]))
    expect(ids()).toEqual(['N'])
    stale.resolve(full([pinned]))
    await act(async () => { await first })
    expect(ids()).toEqual(['N'])
    expect($pinnedSessionIds.get()).toEqual(['R'])

    act(() => {
      $pinnedSessionIds.set([])
      $unconfirmedPinWrites.set(new Set(['R']))
    })
    await refresh(full([tip]))
    expect($sessions.get().filter(item => item.pinned)).toEqual([])
    act(() => {
      $unconfirmedPinWrites.set(new Set())
      tombstoneSessions(['R', 'V'])
    })
    await refresh(full([tip]))
    expect(ids()).toEqual(['N'])
    act(() => {
      untombstoneSessions(['R', 'V'])
      setSessions([])
      saveSidebarSnapshot(scope, [pinned])
    })
    await refresh(full([]))
    expect(ids()).toEqual(['N'])
    const callsBeforeActivation = listSidebarSessions.mock.calls.length
    const late = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(late.promise).mockResolvedValueOnce(full([]))
    act(() => { first = result.current.refreshSessions() })
    $gatewayActivationEpoch.set(gatewayActivationEpoch() + 1)
    late.resolve(full([tip]))
    await act(async () => { await first })
    expect(listSidebarSessions.mock.calls.length).toBe(callsBeforeActivation + 2)
    expect(ids()).toEqual(['N'])
  } finally {
    act(() => {
      untombstoneSessions(['R', 'V'])
      $unconfirmedPinWrites.set(new Set())
      $pinnedSessionIds.set([])
      $sessionsLimit.set(limit)
    })
  }
})

it('B6 keeps only the failed owner across partial pin pages', async () => {
  const stale = row('old', { source: 'oneshot', pinned: true })
  const worker = row('kept', { profile: 'worker', source: 'oneshot', pinned: true })
  const fresh = row('new', { source: 'oneshot', pinned: true })
  const errors = [{ profile: 'worker', error: 'unavailable' }]
  const profiles_failed = { worker: { failed: true, retry: true, error: 'unavailable' } }
  const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
  const refresh = async (pins: SessionInfo[], fields = {}) => {
    const response = pinnedPage([], pins)
    listSidebarSessions.mockResolvedValueOnce({ ...response, recents: { ...response.recents, ...fields } })
    await act(async () => { await result.current.refreshSessions() })

    return $sessions.get().map(item => `${item.profile}:${item.id}`).sort()
  }

  for (const failure of [{ errors, profiles_failed }, { errors }, { profiles_failed }, { errors, retry: true }]) {
    expect(await refresh([stale, worker])).toEqual(['default:old', 'worker:kept'])
    expect.soft(await refresh([fresh], failure), JSON.stringify(failure)).toEqual(['default:new', 'worker:kept'])
    expect(await refresh([fresh])).toEqual(['default:new'])
  }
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
