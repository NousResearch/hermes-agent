// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { connectionScopeSuffix } from '@/lib/connection-scoped'
import { storedStringArray, writeKey } from '@/lib/storage'
import type { SessionInfo } from '@/types/hermes'

const patch = vi.fn<(id: string, pinned: boolean, profile?: unknown) => Promise<{ ok: boolean }>>(() =>
  Promise.resolve({ ok: true })
)

vi.mock('@/hermes', () => ({
  setApiRequestProfile: () => {},
  setSessionPinnedRemote: (id: string, pinned: boolean, profile?: unknown) => patch(id, pinned, profile)
}))

import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $pinnedSessionIds } from '@/store/layout'
import { $sessionListProfileScope } from '@/store/profile'
import { $connection, $sessions, setConnection } from '@/store/session'
import {
  _resetSidebarSnapshotForTests,
  installSidebarSnapshotBoot,
  saveSidebarSnapshot,
  sidebarSnapshotMachineKey,
  sidebarSnapshotScopeKey
} from '@/store/sidebar-snapshot'

import { resetSessionPinMirror, watchSessionPins } from './session-pin-sync'

const PIN_KEY = 'hermes.desktop.pinnedSessions'

const flush = () => Promise.resolve()

const remote = (profile: string, baseUrl = 'https://studio.example:9120'): HermesConnection =>
  ({
    baseUrl,
    connectionId: 'studio-remote',
    mode: 'remote',
    profile,
    token: 't',
    wsUrl: 'ws://x'
  }) as unknown as HermesConnection

const local = (profile = 'default'): HermesConnection =>
  ({ connectionId: 'local', mode: 'local', profile }) as unknown as HermesConnection

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

beforeAll(() => {
  ;(globalThis as { window?: unknown }).window ??= {}
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}
  watchSessionPins()
  installSidebarSnapshotBoot()
})

beforeEach(() => {
  window.localStorage.clear()
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  _resetSidebarSnapshotForTests()
  setConnection(local())
  $sessions.set([])
  $pinnedSessionIds.set([])
  resetSessionPinMirror()
  patch.mockClear()
})

afterEach(() => {
  $sessions.set([])
  $pinnedSessionIds.set([])
  resetSessionPinMirror()
})

describe('setConnection rescopes connection-scoped stores before publishing $connection', () => {
  it('does not push bare-key pins to a remote gateway or leak remote pins into the bare key when sidebar snapshot hydrates on connect', async () => {
    const remoteConn = remote('default')
    const remotePinKey = `${PIN_KEY}${connectionScopeSuffix(remoteConn, false)}`

    // Start on the bare/local pin scope (same state as cold boot before remote connect).
    $pinnedSessionIds.set(['stale-unpinned-1', 'stale-unpinned-2'])
    writeKey(remotePinKey, JSON.stringify(['real-pin']))
    resetSessionPinMirror()
    patch.mockClear()

    // Seed a cached remote sidebar snapshot so `$connection.subscribe` in
    // `installSidebarSnapshotBoot` synchronously calls `setSessions(...)`
    // during `setConnection(remoteConn)`.
    const scope = sidebarSnapshotScopeKey(sidebarSnapshotMachineKey(remoteConn), $sessionListProfileScope.get())
    saveSidebarSnapshot(scope, [
      row('stale-unpinned-1', { connection_id: 'studio-remote', pinned: false, profile: 'default' }),
      row('real-pin', { connection_id: 'studio-remote', pinned: true, profile: 'default' }),
      row('newly-pinned-on-remote', { connection_id: 'studio-remote', pinned: true, profile: 'default' })
    ])

    setConnection(remoteConn)
    await flush()

    // Stale pins in the bare local key must never be pushed to the remote gateway.
    expect(patch).not.toHaveBeenCalledWith('stale-unpinned-1', true, expect.anything())
    expect(patch).not.toHaveBeenCalledWith('stale-unpinned-2', true, expect.anything())

    // Remote pins must never bleed back into the bare local key.
    expect(storedStringArray(PIN_KEY)).toEqual(['stale-unpinned-1', 'stale-unpinned-2'])

    // Remote pin store reflects only the remote gateway's own pins.
    expect($pinnedSessionIds.get()).toEqual(['real-pin', 'newly-pinned-on-remote'])
    expect(storedStringArray(remotePinKey)).toEqual(['real-pin', 'newly-pinned-on-remote'])
  })

  it('exposes the new connection scope synchronously to $connection subscribers', () => {
    const remoteConn = remote('default')
    const remotePinKey = `${PIN_KEY}${connectionScopeSuffix(remoteConn, false)}`

    $pinnedSessionIds.set(['local-only'])
    writeKey(remotePinKey, JSON.stringify(['remote-only']))

    const observedDuringConnect: string[][] = []
    const off = $connection.listen(() => {
      observedDuringConnect.push([...$pinnedSessionIds.get()])
    })

    try {
      setConnection(remoteConn)
    } finally {
      off()
    }

    expect(observedDuringConnect).toEqual([['remote-only']])
  })
})
