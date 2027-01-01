// HADESK-510: archiving a chat is one action, but restoring it used to mean
// opening the Archived view and finding the row. The "Archived" toast now
// carries an Undo button (kept up ~5s) backed by the in-memory archive undo
// history, and ⌘Z restores the newest archived chat outside text fields.
import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getSession, type SessionInfo, setSessionArchived } from '@/hermes'
import { resetArchiveUndoHistory, takeLastArchivedSession } from '@/store/archive-undo'
import { beginGatewaySwitch, endGatewaySwitch } from '@/store/gateway-switch'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $sessions, setSessions } from '@/store/session'
import {
  $removedSessionIds,
  $sessionMutationsInFlight,
  beginSessionMutation,
  endSessionMutation,
  tombstoneSessions
} from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'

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

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

function sessionRow(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    archived: false,
    ended_at: null,
    id: 's-1',
    input_tokens: 0,
    is_active: false,
    last_active: 1,
    message_count: 2,
    model: null,
    output_tokens: 0,
    preview: null,
    profile: 'sage',
    source: 'desktop',
    started_at: 1,
    title: 'a chat',
    tool_call_count: 0,
    ...overrides
  } as SessionInfo
}

type Handle = Pick<ReturnType<typeof useSessionActions>, 'archiveSession' | 'unarchiveSession'>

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
    onReady({ archiveSession: actions.archiveSession, unarchiveSession: actions.unarchiveSession })
  }, [actions, onReady])

  return null
}

async function mountHarness(): Promise<Handle> {
  let handle: Handle | undefined
  render(<Harness onReady={h => (handle = h)} />)
  await waitFor(() => expect(handle).toBeDefined())

  return handle!
}

describe('archive undo toast', () => {
  beforeEach(() => {
    setSessions([])
    $archivedSessions.set([])
    clearNotifications()
    resetArchiveUndoHistory()
    $removedSessionIds.set(new Set())
    $sessionMutationsInFlight.set(new Set())
    vi.mocked(setSessionArchived).mockReset()
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
    resetArchiveUndoHistory()
    $removedSessionIds.set(new Set())
    $sessionMutationsInFlight.set(new Set())
    setSessions([])
    $archivedSessions.set([])
  })

  it('keeps the archived toast up ~5s with an Undo action that restores once', async () => {
    vi.mocked(setSessionArchived).mockResolvedValue({ ok: true })
    const timeoutSpy = vi.spyOn(window, 'setTimeout')
    const handle = await mountHarness()
    const row = sessionRow()

    await act(() => handle.archiveSession('s-1', row))

    expect(vi.mocked(setSessionArchived)).toHaveBeenCalledWith('s-1', true, 'sage')
    expect(timeoutSpy).toHaveBeenCalledWith(expect.any(Function), 5_000)

    const [toast] = $notifications.get()

    expect(toast).toMatchObject({ action: { label: 'Undo' }, kind: 'success', message: 'Archived' })

    await act(async () => {
      toast?.action?.onClick()
      // A second click (double click, or a stale toast) must not fire a second
      // restore RPC.
      toast?.action?.onClick()
    })

    const restored = vi
      .mocked(setSessionArchived)
      .mock.calls.filter(([, archived]) => archived === false)

    expect(restored).toEqual([['s-1', false, 'sage']])
  })

  it('has nothing to restore after the undo ran', async () => {
    vi.mocked(setSessionArchived).mockResolvedValue({ ok: true })
    const handle = await mountHarness()

    await act(() => handle.archiveSession('s-1', sessionRow()))

    // The toast holds the entry for its lifetime; the click consumes it, so a
    // later ⌘Z has nothing to re-restore.
    expect(takeLastArchivedSession()).toMatchObject({
      row: expect.objectContaining({ id: 's-1' }),
      sessionId: 's-1'
    })
    resetArchiveUndoHistory()

    await act(() => handle.archiveSession('s-2', sessionRow({ id: 's-2' })))
    await act(async () => {
      $notifications.get()[0]?.action?.onClick()
    })

    expect(takeLastArchivedSession()).toBeUndefined()
  })

  it('does not publish a late archive after switching gateways', async () => {
    const handle = await mountHarness()
    const pending = Promise.withResolvers<{ ok: boolean }>()
    vi.mocked(setSessionArchived).mockReturnValueOnce(pending.promise)

    await act(async () => {
      const archive = handle.archiveSession('s-1', sessionRow())
      expect(setSessionArchived).toHaveBeenCalledWith('s-1', true, 'sage')
      endGatewaySwitch(beginGatewaySwitch())
      pending.resolve({ ok: true })
      await archive
    })

    expect(takeLastArchivedSession()).toBeUndefined()
    expect($notifications.get()).toEqual([])
  })

  it('releases its removal markers when a failed archive settles after a switch', async () => {
    const handle = await mountHarness()
    const pending = Promise.withResolvers<{ ok: boolean }>()
    vi.mocked(setSessionArchived).mockReturnValueOnce(pending.promise)

    await act(async () => {
      const archive = handle.archiveSession('s-1', sessionRow())
      expect($removedSessionIds.get().has('s-1')).toBe(true)

      // The wipe drops every binding to the outgoing backend, but not the
      // tombstones the assignment armed. A failure is not an archive: once the
      // user comes back to this gateway, the chat must not stay filtered out.
      endGatewaySwitch(beginGatewaySwitch())
      pending.reject(new Error('gateway went away'))
      await archive
    })

    expect($removedSessionIds.get().has('s-1')).toBe(false)
    expect($notifications.get()).toEqual([])
    expect($sessionMutationsInFlight.get().has('s-1')).toBe(false)
  })

  it('keeps a same-id tombstone the next gateway owns', async () => {
    const handle = await mountHarness()
    const pending = Promise.withResolvers<{ ok: boolean }>()
    vi.mocked(setSessionArchived).mockReturnValueOnce(pending.promise)

    await act(async () => {
      const archive = handle.archiveSession('s-1', sessionRow())
      endGatewaySwitch(beginGatewaySwitch())
      // Another agent's copy of the same id: this failure must not lift it.
      tombstoneSessions(['s-1'], 'other-profile')

      pending.reject(new Error('gateway went away'))
      await archive
    })

    expect($removedSessionIds.get().has('s-1')).toBe(true)
  })

  it('leaves a newer gateway’s same-id mutation claim in flight', async () => {
    const handle = await mountHarness()
    const pending = Promise.withResolvers<{ ok: boolean }>()
    vi.mocked(setSessionArchived).mockReturnValueOnce(pending.promise)

    await act(async () => {
      const archive = handle.archiveSession('s-1', sessionRow())
      expect($sessionMutationsInFlight.get().has('s-1')).toBe(true)

      endGatewaySwitch(beginGatewaySwitch())
      const newerLease = beginSessionMutation(['s-1'])

      pending.resolve({ ok: true })
      await archive

      expect($sessionMutationsInFlight.get().has('s-1')).toBe(true)
      endSessionMutation(['s-1'], newerLease)
    })

    expect($sessionMutationsInFlight.get().has('s-1')).toBe(false)
  })

  it('re-lists a chat resolved by id outside the current sidebar page', async () => {
    vi.mocked(setSessionArchived).mockResolvedValue({ ok: true })
    vi.mocked(getSession).mockResolvedValue(sessionRow({ id: 'cold' }))
    const handle = await mountHarness()
    await act(() => handle.archiveSession('cold'))
    await act(async () => {
      $notifications.get()[0]?.action?.onClick()
    })
    expect(setSessionArchived).toHaveBeenCalledWith('cold', false, 'sage')
    expect.soft($removedSessionIds.get().has('cold')).toBe(false)
    expect($sessions.get().map(row => row.id)).toEqual(['cold'])
  })
})
