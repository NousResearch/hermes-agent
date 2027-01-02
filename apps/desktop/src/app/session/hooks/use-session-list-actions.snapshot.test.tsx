import { act, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { SessionInfo, SidebarSessionsResponse } from '@/hermes'
import { _resetCoveredSessionRowsForTests } from '@/store/covered-session-rows'
import { gatewayActivationEpoch, setPrimaryGateway, setPrimaryGatewayConnection } from '@/store/gateway'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import { $pinnedSessionIds } from '@/store/layout'
import { $remoteLaunchPicture, _resetRemoteLaunchForTests, installRemoteLaunchBoot } from '@/store/remote-launch'
import {
  $gatewayState,
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoadError,
  setConnection,
  setSessions,
  setSessionsLoadError,
  setSessionsLoading
} from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import {
  $sidebarSnapshotRefreshing,
  _resetSidebarSnapshotForTests,
  isSidebarSnapshotRow,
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
  _resetCoveredSessionRowsForTests()
  _resetSidebarSnapshotForTests()
  localConnection()
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' } as never)
})

afterEach(() => {
  setSessions([])
  $selectedStoredSessionId.set(null)
  _resetCoveredSessionRowsForTests()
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

it('replaces a carried-forward snapshot row for an uncovered gateway when a display-identical live row arrives', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')!
  const localRow = row('local-live', { connection_id: 'local', last_active: 2_000 })
  const remoteRow = row('remote-same', {
    _lineage_root_id: null,
    connection_id: 'gw-2',
    cwd: null,
    ended_at: null,
    git_branch: null,
    git_repo_root: null,
    last_active: 1_000,
    preview: null
  })

  saveSidebarSnapshot(scope, [localRow, remoteRow])
  listSidebarSessions
    .mockResolvedValueOnce({
      recents: { sessions: [{ ...localRow }], uncovered_connections: ['gw-2'] },
      cron: { sessions: [] },
      messaging: { sessions: [] }
    })
    .mockResolvedValueOnce(page([{ ...localRow }, { ...remoteRow }]))
    .mockResolvedValueOnce(page([{ ...localRow }, { ...remoteRow }]))

  const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

  await act(async () => {
    await result.current.refreshSessions()
  })

  expect(isSidebarSnapshotRow($sessions.get().find(session => session.id === 'local-live')!)).toBe(false)
  expect(isSidebarSnapshotRow($sessions.get().find(session => session.id === 'remote-same')!)).toBe(true)

  await act(async () => {
    await result.current.refreshSessions()
  })

  const settled = $sessions.get()
  expect(isSidebarSnapshotRow(settled.find(session => session.id === 'remote-same')!)).toBe(false)

  await act(async () => {
    await result.current.refreshSessions()
  })

  expect($sessions.get()).toBe(settled)
})

it.each(['fails', 'is superseded'])(
  'drops a pinned chat deleted while the app was closed when the first list after a remote launch %s',
  async how => {
    const ghost = row('ghost', { connection_id: 'gw-1' })
    vi.stubGlobal('hermesDesktop', {
      remoteLaunch: {
        authMode: 'token',
        baseUrl: 'https://gw.example:8443',
        connectionId: 'gw-1',
        identityFingerprint: 'token:a',
        profile: 'default',
        remoteKind: 'url'
      }
    })
    window.localStorage.setItem(
      'hermes-desktop-remote-launch-picture-v1',
      JSON.stringify({
        baseUrl: 'https://gw.example:8443',
        connectionId: 'gw-1',
        identity: 'token:a',
        lastMessages: [],
        lastSessionId: null,
        profile: 'default',
        remoteHost: '',
        remoteKind: 'url',
        remoteProfile: '',
        sessions: [ghost],
        sshPort: 22,
        version: 1
      })
    )
    setConnection(null)
    $gatewayState.set('connecting')
    _resetRemoteLaunchForTests()

    try {
      expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
      setConnection(remoteConnection())
      $pinnedSessionIds.set(['ghost', 'just-started'])

      const first = deferred<SidebarSessionsResponse>()
      listSidebarSessions
        .mockReturnValueOnce(first.promise)
        .mockResolvedValueOnce(page([row('listed', { connection_id: 'gw-1' })]))

      const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
      let opening!: Promise<unknown>

      act(() => {
        opening = result.current.refreshSessions().catch(() => undefined)
      })

      if (how === 'fails') {
        await act(async () => {
          first.reject(new Error('timed out'))
          await opening
        })
      }

      // The socket opens, which ends the picture, and a chat starts that no page lists yet.
      $gatewayState.set('open')
      expect($remoteLaunchPicture.get()).toBeNull()
      setSessions(rows => [row('just-started', { connection_id: 'gw-1' }), ...rows])

      await act(async () => {
        await result.current.refreshSessions()
      })

      expect(
        $sessions
          .get()
          .map(session => session.id)
          .sort()
      ).toEqual(['just-started', 'listed'])

      first.resolve(page([]))
      await opening
    } finally {
      _resetRemoteLaunchForTests()
      $pinnedSessionIds.set([])
      $gatewayState.set('idle')
      vi.unstubAllGlobals()
    }
  }
)

it('an open unsent chat keeps its row from the first paint on, launch after launch', async () => {
  const scope = sidebarSnapshotScopeForProfile('default')!
  const unsent = { message_count: 0, title: null, tool_call_count: 0 }
  const ids = () => $sessions.get().map(session => session.id)

  $sessionTiles.set([{ dir: 'center', storedSessionId: 'draft' }])

  try {
    // `closed` was as unsent, but its tab is gone: nothing vouches for it.
    saveSidebarSnapshot(scope, [
      row('draft', { ...unsent, last_active: 3_000 }),
      row('closed', { ...unsent, last_active: 2_000 }),
      row('listed')
    ])
    // A gateway lists a chat from its first message on.
    listSidebarSessions.mockResolvedValue(page([row('listed')]))

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    for (let refresh = 0; refresh < 2; refresh++) {
      await act(() => result.current.refreshSessions())
      expect(ids().sort()).toEqual(['draft', 'listed'])
    }

    expect(readSidebarSnapshot(scope)!.map(session => session.id)).toEqual(['draft', 'listed'])
  } finally {
    $sessionTiles.set([])
  }
})
