// archiveSession from the tile menu or the session.archive hotkey: an open Archived view must show
// the row at once; only background sessions.changed refetches are coalesced.
import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { mutateSessionHttp } from '@/api/sessions'
import { registry } from '@/contrib/registry'
import { type SessionInfo, setSessionArchived } from '@/hermes'
import { $pinnedSessionIds, $sidebarShowArchived } from '@/store/layout'
import { $notifications } from '@/store/notifications'
import { $connection, $sessions, setConnection, setSessions } from '@/store/session'

import type { ClientSessionState } from '../../../types'

import { useSessionActions } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getSession: vi.fn(),
  getAllSessionMessages: vi.fn(),
  getLatestSessionMessages: vi.fn(),
  listAllProfileSessions: vi.fn(),
  setApiRequestProfile: vi.fn(),
  setSessionArchived: vi.fn()
}))

// The Archived view's own read: what an open view runs to show the row.
const listArchived = vi.hoisted(() => vi.fn())

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  listAllProfileSessions: listArchived,
  mutateSessionHttp: vi.fn()
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

function liveSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    archived: false,
    ended_at: null,
    id: 'live-1',
    profile: 'default',
    input_tokens: 0,
    is_active: false,
    last_active: 1,
    message_count: 2,
    model: null,
    output_tokens: 0,
    preview: null,
    source: 'desktop',
    started_at: 1,
    title: 'live row',
    tool_call_count: 0,
    ...overrides
  } as SessionInfo
}

type Handle = Pick<ReturnType<typeof useSessionActions>, 'archiveSession'>

function Harness({ onReady }: { onReady: (handle: Handle) => void }) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })

  const actions = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef: ref<string | null>(null),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}) as ClientSessionState,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: vi.fn() as never,
    requestGateway: vi.fn().mockResolvedValue(undefined),
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: ref<string | null>(null),
    sessionStateByRuntimeIdRef: ref(new Map<string, ClientSessionState>()),
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  useEffect(() => {
    onReady({ archiveSession: actions.archiveSession })
  }, [actions, onReady])

  return null
}

async function mountHarness(): Promise<Handle> {
  let handle: Handle | undefined
  render(<Harness onReady={h => (handle = h)} />)
  await waitFor(() => expect(handle).toBeDefined())

  return handle!
}

describe('archiveSession with the Archived view open', () => {
  beforeEach(() => {
    setSessions([liveSession()])
    vi.mocked(setSessionArchived).mockReset().mockResolvedValue({ ok: true })
    vi.mocked(mutateSessionHttp).mockReset().mockResolvedValue({ ok: true })
    listArchived.mockReset().mockResolvedValue({ sessions: [], total: 0 })
  })

  afterEach(() => {
    cleanup()
    $notifications.set([])
    $pinnedSessionIds.set([])
    setSessions([])
    $sidebarShowArchived.set(false)
  })

  it('reloads the open Archived view at once instead of waiting for the coalesced background refetch', async () => {
    $sidebarShowArchived.set(true)
    const handle = await mountHarness()

    await act(() => handle.archiveSession('live-1'))

    expect(vi.mocked(setSessionArchived)).toHaveBeenCalledWith('live-1', true, 'default')
    expect(listArchived).toHaveBeenCalledWith(500, 0, 'only', 'recent', 'all', {}, 0)
  })

  it('undoes the archive on the same device and profile without requiring an archived view', async ({
    onTestFinished
  }) => {
    onTestFinished(registry.register({ id: 'undo', area: 'sidebar.archive', data: { undo: true } }))
    const row = liveSession({ connection_id: 'remote', profile: 'sage', pinned: true })
    setSessions([row])
    $pinnedSessionIds.set(['a', row.id, 'b'])
    const handle = await mountHarness()
    await act(() => handle.archiveSession(row.id, row))
    expect($sessions.get()).toHaveLength(0)
    expect($pinnedSessionIds.get()).toEqual(['a', 'b'])
    const undo = $notifications.get()[0]?.action
    expect(undo?.label).toBe('Undo')
    await act(async () => {
      undo!.onClick()
    })
    const owner = { connectionId: 'remote', profile: 'sage' }
    expect(setSessionArchived).toHaveBeenCalledWith(row.id, true, owner)
    expect(mutateSessionHttp).toHaveBeenCalledWith(row.id, 'PATCH', { archived: false, pinned: true }, owner)
    expect($pinnedSessionIds.get()).toEqual(['a', row.id, 'b'])
    expect($sessions.get()).toContainEqual(expect.objectContaining({ id: row.id, archived: false }))
  })

  it.for(['before', 'during'])(
    'restores only the original pin order when switching %s Undo',
    async (when, { onTestFinished }) => {
      onTestFinished(registry.register({ id: 'undo', area: 'sidebar.archive', data: { undo: true } }))
      const original = $connection.get()
      const row = liveSession({ connection_id: 'remote', profile: 'sage', pinned: true, _lineage_root_id: 'root' })
      const remote = { mode: 'remote', connectionId: 'remote', baseUrl: 'https://example.test' } as NonNullable<
        typeof original
      >
      setConnection(remote)
      setSessions([row])
      $pinnedSessionIds.set(['a', 'root', 'b'])
      const handle = await mountHarness()
      await act(() => handle.archiveSession(row.id, row))
      const undo = $notifications.get()[0]!.action!
      const pending = Promise.withResolvers<{ ok: boolean }>()
      vi.mocked(mutateSessionHttp).mockReturnValueOnce(pending.promise)
      const switchAway = () => {
        setConnection({ mode: 'local' } as NonNullable<typeof original>)
        $pinnedSessionIds.set(['other'])
      }
      try {
        if (when === 'before') {
          switchAway()
        }
        await act(async () => {
          undo.onClick()
        })
        if (when === 'during') {
          switchAway()
        }
        expect($sessions.get()).toEqual([])
        await act(async () => {
          pending.resolve({ ok: true })
        })
        expect(mutateSessionHttp).toHaveBeenCalledWith(
          row.id,
          'PATCH',
          { archived: false, pinned: true },
          { connectionId: 'remote', profile: 'sage' }
        )
        expect($pinnedSessionIds.get()).toEqual(['other'])
        expect($sessions.get()).toEqual([])
        setConnection(remote)
        expect($pinnedSessionIds.get()).toEqual(['a', 'root', 'b'])
      } finally {
        setConnection(remote)
        $pinnedSessionIds.set([])
        setConnection({ mode: 'local' } as NonNullable<typeof original>)
        setConnection(original)
      }
    }
  )

  it('does not publish the row or its pin when Undo fails', async ({ onTestFinished }) => {
    onTestFinished(registry.register({ id: 'undo', area: 'sidebar.archive', data: { undo: true } }))
    const row = liveSession({ pinned: true })
    $pinnedSessionIds.set([row.id])
    const handle = await mountHarness()
    await act(() => handle.archiveSession(row.id, row))
    vi.mocked(mutateSessionHttp).mockRejectedValueOnce(new Error('conflict'))
    await act(async () => {
      $notifications.get()[0]!.action!.onClick()
    })
    expect($notifications.get()[0]?.kind).toBe('error')
    expect($sessions.get()).toEqual([])
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('reads nothing when the Archived view is closed', async () => {
    const handle = await mountHarness()

    await act(() => handle.archiveSession('live-1'))

    expect($notifications.get()[0]?.action?.label).toBe('Undo')
    expect(listArchived).not.toHaveBeenCalledWith(500, 0, 'only', 'recent', 'all', {}, 0)
  })
})
