import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { HermesConnection } from '@/global'
import { deleteSession, getSession, type SessionInfo } from '@/hermes'
import { textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { clearQueuedPrompts, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { $backgroundStatusBySession } from '@/store/composer-status'
import { $fleetRoster } from '@/store/fleet-roster'
import { requestGatewayForAgent } from '@/store/gateway'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $pinnedSessionIds } from '@/store/layout'
import { $notifications, clearNotifications, notify } from '@/store/notifications'
import { readPendingSubmissions, trackPendingSubmission } from '@/store/pending-submissions'
import { readPinIntents, updatePinIntent, withoutPinIntent } from '@/store/pinned-sessions'
import { $projectTree, getProjectTreeConnectionId, refreshProjectTree } from '@/store/projects'
import {
  $activeSessionId,
  $messages,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  getSessionOwnerHint,
  setActiveSessionId,
  setConnection,
  setMessages,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import { $unconfirmedPinWrites, resetSessionPinMirror, settleRemotePinWrite } from '@/store/session-pin-sync'
import { $removedSessionIds, $sessionMutationsInFlight } from '@/store/session-removal'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, clearAllSessionStates, recordSessionEventScope } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { $archivedSessions } from '@/store/sidebar-archive'
import { clearTranscriptTails, loadTranscriptTail, saveTranscriptTail } from '@/store/transcript-tail-cache'

import { deferred } from '../../../../test/deferred'
import { NEW_CHAT_ROUTE } from '../../../routes'
import type { ClientSessionState } from '../../../types'

import { useSessionActions } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getSession: vi.fn().mockRejectedValue(new Error('404 session not found'))
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn().mockResolvedValue({})
}))
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getProjectTreeConnectionId: vi.fn().mockReturnValue(null),
  refreshProjectTree: vi.fn().mockResolvedValue(undefined)
}))

const id = 'delete-owner-shared'
const runtimeId = 'delete-owner-runtime'
const ownerA: SessionOwnerRoute = { connectionId: 'local', profile: 'default' }
const ownerB: SessionOwnerRoute = { connectionId: 'local', profile: 'research' }
const messages = [{ id: 'reply', role: 'assistant' as const, parts: [textPart('Still streaming')] }]

function row(owner: SessionOwnerRoute, hidden = false): SessionInfo {
  return {
    connection_id: owner.connectionId,
    profile: owner.targetProfile ?? owner.profile,
    hidden,
    id,
    ended_at: null,
    input_tokens: 0,
    is_active: true,
    last_active: 1,
    message_count: 1,
    model: null,
    output_tokens: 0,
    preview: null,
    source: 'desktop',
    started_at: 1,
    title: hidden ? 'Bot Chat' : 'Other owner',
    tool_call_count: 0
  }
}

function mountDeletion(owner: SessionOwnerRoute) {
  const state: ClientSessionState = { ...createClientSessionState(id, messages), busy: true, streamId: 'stream-a' }
  const activeSessionIdRef = { current: runtimeId as string | null }
  const selectedStoredSessionIdRef = { current: id as string | null }
  const runtimeIdByStoredSessionIdRef = { current: new Map([[id, runtimeId]]) }
  const sessionStateByRuntimeIdRef = { current: new Map([[runtimeId, state]]) }
  const navigate = vi.fn()
  const routeTokenRef = { current: 'delete-route' }
  const requestGateway = vi.fn().mockResolvedValue({})

  const updateSessionState = vi.fn((runtime: string, updater: (value: ClientSessionState) => ClientSessionState) => {
    const next = updater(sessionStateByRuntimeIdRef.current.get(runtime) ?? createClientSessionState(id))
    sessionStateByRuntimeIdRef.current.set(runtime, next)
    $sessionStates.set({ ...$sessionStates.get(), [runtime]: next })

    return next
  })

  setActiveSessionId(runtimeId)
  setSelectedStoredSessionId(id)
  setMessages(messages)
  setSessionOwnerHint(id, owner)
  recordSessionEventScope({
    connectionId: owner.connectionId,
    profile: owner.targetProfile ?? owner.profile,
    session_id: runtimeId
  })
  $sessionStates.set({ [runtimeId]: state })
  $sessionTiles.set([{ storedSessionId: id, runtimeId, ownerRoute: owner }])
  enqueueQueuedPrompt(id, { attachments: [], text: 'Next question' })
  enqueueQueuedPrompt(runtimeId, { attachments: [], text: 'Runtime question' })
  $backgroundStatusBySession.set({
    [id]: [{ id: 'stored-job', state: 'done', title: 'Stored task', type: 'background' }],
    [runtimeId]: [{ id: 'runtime-job', state: 'done', title: 'Runtime task', type: 'background' }]
  })
  $pinnedSessionIds.set([id])

  const hook = renderHook(() =>
    useSessionActions({
      activeSessionId: runtimeId,
      activeSessionIdRef,
      busyRef: { current: true },
      creatingSessionRef: { current: false },
      ensureSessionState: () => state,
      getRouteToken: () => routeTokenRef.current,
      getRoutedStoredSessionId: () => selectedStoredSessionIdRef.current,
      navigate,
      requestGateway,
      resetViewSync: vi.fn(),
      routedSessionId: id,
      runtimeIdByStoredSessionIdRef,
      selectedStoredSessionId: id,
      selectedStoredSessionIdRef,
      sessionStateByRuntimeIdRef,
      syncSessionStateToView: vi.fn(),
      updateSessionState
    })
  )

  return {
    ...hook,
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    runtimeIdByStoredSessionIdRef,
    sessionStateByRuntimeIdRef,
    navigate,
    requestGateway,
    routeTokenRef,
    updateSessionState,
    state
  }
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(deleteSession).mockResolvedValue({ ok: true })
  vi.mocked(getProjectTreeConnectionId).mockReturnValue(null)
  $removedSessionIds.set(new Set())
  $sessionMutationsInFlight.set(new Set())
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $sessionTiles.set([])
  setSessions([])
  setUnlistedSessionOwnerRows([])
  $archivedSessions.set([])
  $projectTree.set([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setMessages([])
  clearQueuedPrompts(id)
  clearQueuedPrompts(runtimeId)
  $backgroundStatusBySession.set({})
  $pinnedSessionIds.set([])
  $fleetRoster.set(null)
  $removedSessionIds.set(new Set())
  $sessionMutationsInFlight.set(new Set())
  _resetSessionOwnerHintsForTests({ storage: true })
  clearTranscriptTails()
})

it.each([
  { owner: ownerA, deleted: ownerB, tiled: true },
  { owner: ownerA, deleted: ownerB, tiled: false },
  { owner: ownerA, deleted: { connectionId: 'remote-b', profile: 'default' }, tiled: true },
  { owner: { ...ownerA, targetProfile: 'backend-a' }, deleted: ownerA, tiled: true }
])(
  'preserves hidden streaming A when deleting search-only B ($deleted, tiled=$tiled)',
  async ({ owner, deleted, tiled }) => {
    const hidden = row(owner, true)
    setUnlistedSessionOwnerRows([hidden])
    const view = mountDeletion(owner)

    if (!tiled) {
      $sessionTiles.set([])
    }
    saveTranscriptTail(id, messages, {
      connectionId: owner.connectionId,
      profile: owner.targetProfile ?? owner.profile
    })
    saveTranscriptTail(id, messages, deleted)
    const queued = getQueuedPrompts(id)
    const runtimeQueued = getQueuedPrompts(runtimeId)
    const background = $backgroundStatusBySession.get()
    const tiles = $sessionTiles.get()

    await act(() => view.result.current.removeSession(id, row(deleted)))

    expect(deleteSession).toHaveBeenCalledWith(id, deleted)
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
    expect(view.requestGateway).not.toHaveBeenCalled()
    expect(view.navigate).not.toHaveBeenCalled()
    expect(view.updateSessionState).not.toHaveBeenCalled()
    expect($selectedStoredSessionId.get()).toBe(id)
    expect($activeSessionId.get()).toBe(runtimeId)
    expect($messages.get()).toEqual(messages)
    expect($sessionStates.get()[runtimeId]).toBe(view.state)
    expect(view.runtimeIdByStoredSessionIdRef.current.get(id)).toBe(runtimeId)
    expect(view.sessionStateByRuntimeIdRef.current.get(runtimeId)).toBe(view.state)
    expect($sessionTiles.get()).toBe(tiles)
    expect(getQueuedPrompts(id)).toEqual(queued)
    expect(getQueuedPrompts(runtimeId)).toEqual(runtimeQueued)
    expect($backgroundStatusBySession.get()).toBe(background)
    expect(getSessionOwnerHint(id)).toEqual(owner)
    expect($unlistedSessionOwnerRows.get()).toEqual([hidden])
    expect($pinnedSessionIds.get()).toEqual([id])
    expect($removedSessionIds.get().has(id)).toBe(false)
    expect($sessionMutationsInFlight.get().has(id)).toBe(false)
    expect(
      loadTranscriptTail(id, { connectionId: owner.connectionId, profile: owner.targetProfile ?? owner.profile })
    ).toEqual(messages)
    expect(loadTranscriptTail(id, deleted)).toBeNull()
    expect(refreshProjectTree).toHaveBeenCalledOnce()
  }
)

// Classic search merges an FTS hit (a profile label, no registry tag) with a loaded row that omits
// its profile (default). The clicked hit — not the listed default chat sharing its id — is the row
// whose owner the delete must use (HADESK-608).
it('deletes the clicked research search hit, not the loaded default row with the same id', async () => {
  $shellChoice.set(false)
  const listedDefault = row(ownerA)
  setSessions([listedDefault])
  const researchHit: SessionInfo = { ...row(ownerB), connection_id: undefined }
  const view = mountDeletion(ownerA)
  // Delete it as a background sidebar row: nothing about the loaded default twin's runtime is in play.
  view.selectedStoredSessionIdRef.current = null
  view.runtimeIdByStoredSessionIdRef.current.clear()
  $sessionTiles.set([])
  $sessionStates.set({})

  try {
    await act(() => view.result.current.removeSession(id, researchHit))

    expect(deleteSession).toHaveBeenCalledWith(id, 'research')
  } finally {
    $shellChoice.set(null)
  }
})

it('removes only the matching owner from listed and archived same-id rows', async () => {
  const kept = row(ownerA)
  const removed = row(ownerB)
  setSessions([kept, removed])
  $archivedSessions.set([kept, removed])
  const view = mountDeletion(ownerA)

  await act(() => view.result.current.removeSession(id, removed))

  expect($sessions.get()).toEqual([kept])
  expect($archivedSessions.get()).toEqual([kept])
  expect(view.navigate).not.toHaveBeenCalled()
  expect(getQueuedPrompts(id)).toHaveLength(1)
})

it('deletes both connections that reach one gateway and preserves a distinct twin', async () => {
  $shellChoice.set(true)
  $fleetRoster.set({
    sources: [
      { connectionId: 'direct', installId: 'gw-shared', kind: 'ssh', label: 'direct', reachable: true },
      { connectionId: 'ssh', installId: 'gw-shared', kind: 'ssh', label: 'ssh', reachable: true },
      { connectionId: 'other', installId: 'gw-other', kind: 'ssh', label: 'other', reachable: true }
    ],
    agents: []
  } as never)
  const direct = row({ connectionId: 'direct', profile: 'default' })
  const ssh = row({ connectionId: 'ssh', profile: 'default' })
  const twin = row({ connectionId: 'other', profile: 'default' })
  setSessions([direct, ssh, twin])
  const view = mountDeletion({ connectionId: 'direct', profile: 'default' })
  view.selectedStoredSessionIdRef.current = null
  view.activeSessionIdRef.current = null
  view.runtimeIdByStoredSessionIdRef.current.clear()
  $sessionTiles.set([])
  $sessionStates.set({})

  try {
    await act(() => view.result.current.removeSession(id, ssh))

    expect(deleteSession).toHaveBeenCalledWith(id, { connectionId: 'ssh', profile: 'default' })
    expect($sessions.get()).toEqual([twin])
  } finally {
    $shellChoice.set(null)
  }
})

it('restores both routes to one gateway when a shared delete fails', async () => {
  $shellChoice.set(true)
  $fleetRoster.set({
    sources: [
      { connectionId: 'direct', installId: 'gw-shared', kind: 'ssh', label: 'direct', reachable: true },
      { connectionId: 'ssh', installId: 'gw-shared', kind: 'ssh', label: 'ssh', reachable: true }
    ],
    agents: []
  } as never)
  const pending = deferred<{ ok: boolean }>()
  vi.mocked(deleteSession).mockReturnValue(pending.promise)
  const direct = row({ connectionId: 'direct', profile: 'default' })
  const ssh = row({ connectionId: 'ssh', profile: 'default' })
  setSessions([direct, ssh])
  const view = mountDeletion({ connectionId: 'direct', profile: 'default' })
  view.selectedStoredSessionIdRef.current = null
  view.activeSessionIdRef.current = null
  view.runtimeIdByStoredSessionIdRef.current.clear()
  $sessionTiles.set([])
  $sessionStates.set({})

  try {
    let deleting!: Promise<void>
    act(() => {
      deleting = view.result.current.removeSession(id, ssh)
    })
    await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(id, { connectionId: 'ssh', profile: 'default' }))

    // Removal folds the routes: one gateway, so the chat leaves both lists.
    expect($sessions.get()).toEqual([])

    await act(async () => {
      pending.reject(new Error('delete rejected'))
      await deleting
    })

    // Rollback restores each route's own copy: the `direct` row already back must not stand in
    // for the `ssh` row's (exact connection + profile + id).
    expect(
      $sessions
        .get()
        .map(restored => restored.connection_id)
        .sort()
    ).toEqual(['direct', 'ssh'])
  } finally {
    $shellChoice.set(null)
  }
})

describe('an untagged primary row and its ssh alias are one owner', () => {
  const fleet = () =>
    $fleetRoster.set({
      sources: [
        { connectionId: 'local', installId: 'gw-shared', kind: 'local', label: 'local', reachable: true },
        { connectionId: 'ssh', installId: 'gw-shared', kind: 'ssh', label: 'ssh', reachable: true }
      ],
      agents: []
    } as never)
  const primary = () => ({ ...row({ connectionId: 'local', profile: 'default' }), connection_id: undefined })
  const ssh = () => row({ connectionId: 'ssh', profile: 'default' })

  beforeEach(() => $shellChoice.set(true))
  afterEach(() => $shellChoice.set(null))

  it.each([
    ['the untagged primary row', 'primary' as const],
    ['its ssh alias', 'ssh' as const]
  ])('clears both rows and the pin when deleting %s', async (_label, clicked) => {
    fleet()
    const [localRow, sshRow] = [primary(), ssh()]
    setSessions([localRow, sshRow])
    const view = mountDeletion({ connectionId: clicked === 'primary' ? 'local' : 'ssh', profile: 'default' })
    view.selectedStoredSessionIdRef.current = null
    view.activeSessionIdRef.current = null
    view.runtimeIdByStoredSessionIdRef.current.clear()
    $sessionTiles.set([])
    $sessionStates.set({})

    await act(() => view.result.current.removeSession(id, clicked === 'primary' ? localRow : sshRow))

    expect(deleteSession).toHaveBeenCalledWith(
      id,
      clicked === 'primary' ? 'default' : { connectionId: 'ssh', profile: 'default' }
    )
    expect($sessions.get()).toEqual([])
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it.each([
    ['the untagged primary row', 'primary' as const],
    ['its ssh alias', 'ssh' as const]
  ])('restores both exact rows when deleting %s fails', async (_label, clicked) => {
    fleet()
    const [localRow, sshRow] = [primary(), ssh()]
    setSessions([localRow, sshRow])
    const pending = deferred<{ ok: boolean }>()
    vi.mocked(deleteSession).mockReturnValue(pending.promise)
    const view = mountDeletion({ connectionId: clicked === 'primary' ? 'local' : 'ssh', profile: 'default' })
    view.selectedStoredSessionIdRef.current = null
    view.activeSessionIdRef.current = null
    view.runtimeIdByStoredSessionIdRef.current.clear()
    $sessionTiles.set([])
    $sessionStates.set({})

    let deleting!: Promise<void>
    act(() => {
      deleting = view.result.current.removeSession(id, clicked === 'primary' ? localRow : sshRow)
    })
    await waitFor(() => expect(deleteSession).toHaveBeenCalled())

    // Removal folds the routes: both copies of the chat leave the list.
    expect($sessions.get()).toEqual([])

    await act(async () => {
      pending.reject(new Error('delete rejected'))
      await deleting
    })

    expect($sessions.get()).toHaveLength(2)
    expect($sessions.get()).toEqual(expect.arrayContaining([localRow, sshRow]))
    expect($pinnedSessionIds.get()).toEqual([id])
  })
})

it.each([true, false])('cleans up a primary-local project session (listed=%s)', async listed => {
  const removed = row(ownerB)
  setSessions(listed ? [removed] : [])
  vi.mocked(getProjectTreeConnectionId).mockReturnValue('local')
  $projectTree.set([
    {
      id: 'local-project',
      label: 'Local project',
      path: null,
      sessionCount: 1,
      repos: [],
      previewSessions: [{ ...removed, connection_id: undefined }]
    }
  ])
  const view = mountDeletion(ownerB)

  await act(() => view.result.current.removeSession(id, listed ? removed : undefined))

  expect(requestGatewayForAgent).toHaveBeenCalledWith(ownerB.connectionId, ownerB.profile, 'session.interrupt', {
    session_id: runtimeId
  })
  expect(requestGatewayForAgent).toHaveBeenCalledWith(ownerB.connectionId, ownerB.profile, 'session.close', {
    session_id: runtimeId
  })
  expect(view.navigate).toHaveBeenCalledWith(NEW_CHAT_ROUTE, { replace: true })
  expect($selectedStoredSessionId.get()).toBeNull()
  expect($activeSessionId.get()).toBeNull()
  expect($sessions.get()).toEqual([])
  expect($sessionTiles.get()).toEqual([])
  expect(view.runtimeIdByStoredSessionIdRef.current.has(id)).toBe(false)
  expect($sessionStates.get()[runtimeId]).toBeUndefined()
  expect(getQueuedPrompts(id)).toEqual([])
  expect(getQueuedPrompts(runtimeId)).toEqual([])
  expect($backgroundStatusBySession.get()).toEqual({})
  expect($pinnedSessionIds.get()).toEqual([])
  expect($removedSessionIds.get().has(id)).toBe(true)
})

it('preserves shared slots when a bare project row came from another machine', async () => {
  const removed = row(ownerB)
  setSessions([removed])
  vi.mocked(getProjectTreeConnectionId).mockReturnValue('remote-b')
  $projectTree.set([
    {
      id: 'remote-project',
      label: 'Remote project',
      path: null,
      sessionCount: 1,
      repos: [],
      previewSessions: [{ ...removed, connection_id: undefined }]
    }
  ])
  const view = mountDeletion(ownerB)
  const queued = getQueuedPrompts(id)

  await act(() => view.result.current.removeSession(id, removed))

  expect($sessions.get()).toEqual([])
  expect(getQueuedPrompts(id)).toEqual(queued)
  expect($pinnedSessionIds.get()).toEqual([id])
  expect($removedSessionIds.get().has(id)).toBe(false)
})

it.each([true, false])(
  'preserves a newly selected twin when an outstanding delete settles (success=%s)',
  async success => {
    const pending = deferred<{ ok: boolean }>()
    vi.mocked(deleteSession).mockReturnValue(pending.promise)
    const removed = row(ownerB)
    setSessions([removed])
    const view = mountDeletion(ownerB)
    let deleting!: Promise<void>
    act(() => {
      deleting = view.result.current.removeSession(id, removed)
    })
    await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(id, ownerB))

    act(() => {
      const next = { ...createClientSessionState(id, messages), busy: true, streamId: 'new-stream' }
      view.activeSessionIdRef.current = runtimeId
      view.selectedStoredSessionIdRef.current = id
      view.runtimeIdByStoredSessionIdRef.current.set(id, runtimeId)
      view.sessionStateByRuntimeIdRef.current.set(runtimeId, next)
      setActiveSessionId(runtimeId)
      setSelectedStoredSessionId(id)
      setSessionOwnerHint(id, ownerA)
      recordSessionEventScope({ connectionId: ownerA.connectionId, profile: ownerA.profile, session_id: runtimeId })
      setUnlistedSessionOwnerRows([row(ownerA, true)])
      $sessionStates.set({ [runtimeId]: next })
      $sessionTiles.set([{ storedSessionId: id, runtimeId, ownerRoute: ownerA }])
      setMessages(messages)
    })
    const state = $sessionStates.get()[runtimeId]
    view.navigate.mockClear()
    await act(async () => {
      if (success) {
        pending.resolve({ ok: true })
      } else {
        pending.reject(new Error('delete rejected'))
      }

      await deleting
    })

    expect(view.navigate).not.toHaveBeenCalled()
    expect($activeSessionId.get()).toBe(runtimeId)
    expect($selectedStoredSessionId.get()).toBe(id)
    expect($sessionStates.get()[runtimeId]).toBe(state)
    expect(view.runtimeIdByStoredSessionIdRef.current.get(id)).toBe(runtimeId)
    expect($sessionTiles.get()[0]?.ownerRoute).toEqual(ownerA)
    expect(getQueuedPrompts(id)).toHaveLength(1)
    expect(getQueuedPrompts(runtimeId)).toHaveLength(1)
    expect(getSessionOwnerHint(id, ownerA)).toEqual(ownerA)
    expect($removedSessionIds.get().has(id)).toBe(false)
  }
)

it('restores a same-owner deletion failure after its own new-chat navigation commits', async () => {
  const pending = deferred<{ ok: boolean }>()
  vi.mocked(deleteSession).mockReturnValue(pending.promise)
  const removed = row(ownerB)
  setSessions([removed])
  const view = mountDeletion(ownerB)
  let deleting!: Promise<void>
  act(() => {
    deleting = view.result.current.removeSession(id, removed)
  })
  await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(id, ownerB))

  view.routeTokenRef.current = `${NEW_CHAT_ROUTE}::`
  await act(async () => {
    pending.reject(new Error('delete rejected'))
    await deleting
  })

  expect($selectedStoredSessionId.get()).toBe(id)
  expect($activeSessionId.get()).toBe(runtimeId)
  expect($messages.get()).toEqual(messages)
  expect($sessions.get()).toEqual([removed])
  expect(getQueuedPrompts(id)).toHaveLength(1)
  expect($removedSessionIds.get().has(id)).toBe(false)
})

it('rolls back only deleted-owner rows while preserving concurrent updates to the surviving twin', async () => {
  const pending = deferred<{ ok: boolean }>()
  vi.mocked(deleteSession).mockReturnValue(pending.promise)
  const kept = row(ownerA)
  const removed = row(ownerB)
  setSessions([kept, removed])
  $archivedSessions.set([kept, removed])
  const view = mountDeletion(ownerA)
  let deleting!: Promise<void>
  act(() => {
    deleting = view.result.current.removeSession(id, removed)
  })
  await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(id, ownerB))

  const updated = { ...kept, message_count: kept.message_count + 1 }
  act(() => {
    setSessions([updated])
    $archivedSessions.set([updated])
  })
  await act(async () => {
    pending.reject(new Error('delete rejected'))
    await deleting
  })

  expect($sessions.get()).toEqual([removed, updated])
  expect($archivedSessions.get()).toEqual([removed, updated])
  expect(view.navigate).not.toHaveBeenCalled()
  expect(getQueuedPrompts(id)).toHaveLength(1)
  expect(getSessionOwnerHint(id)).toEqual(ownerA)
})

// Main dismisses every toast when a delete starts, even for a chat that is not open (an open one
// also resets to a fresh draft, which clears toasts in both shells); the redesign leaves the stack alone.
it.each([
  [false, 0],
  [true, 1]
])('clears the toast stack on a background delete only in classic (redesign=%s)', async (redesign, remaining) => {
  $shellChoice.set(redesign)
  clearNotifications()
  notify({ kind: 'info', message: 'Unrelated toast' })
  const removed = row(ownerA)
  setSessions([removed])
  const view = mountDeletion(ownerA)
  view.selectedStoredSessionIdRef.current = null

  await act(() => view.result.current.removeSession(id, removed))

  expect($notifications.get()).toHaveLength(remaining)
  clearNotifications()
  $shellChoice.set(null)
})

describe('classic shell deletes by id, as main does', () => {
  beforeEach(() => $shellChoice.set(false))
  afterEach(() => $shellChoice.set(null))

  it('drops the transcript tail in every scope on success (#94914)', async () => {
    const removed = row(ownerA)
    setSessions([removed])
    const view = mountDeletion(ownerA)
    saveTranscriptTail(id, messages, ownerA)
    saveTranscriptTail(id, messages, ownerB)
    saveTranscriptTail(id, messages)

    await act(() => view.result.current.removeSession(id))

    expect(deleteSession).toHaveBeenCalledWith(id, ownerA)
    expect(loadTranscriptTail(id, ownerA)).toBeNull()
    expect(loadTranscriptTail(id, ownerB)).toBeNull()
    expect(loadTranscriptTail(id)).toBeNull()
  })

  it('evicts every listed row and id-keyed cache for the stored id', async () => {
    setSessions([row(ownerA), row(ownerB)])
    $archivedSessions.set([row(ownerA)])
    const view = mountDeletion(ownerA)

    await act(() => view.result.current.removeSession(id))

    expect($sessions.get()).toEqual([])
    expect($archivedSessions.get()).toEqual([])
    expect(getQueuedPrompts(id)).toEqual([])
    expect(getQueuedPrompts(runtimeId)).toEqual([])
    expect($sessionTiles.get()).toEqual([])
    expect($pinnedSessionIds.get()).toEqual([])
    expect(view.navigate).toHaveBeenCalledWith(NEW_CHAT_ROUTE, { replace: true })
  })

  it('restores the listed row, pins and selection when the delete fails', async () => {
    vi.mocked(deleteSession).mockRejectedValue(new Error('delete rejected'))
    const removed = row(ownerA)
    setSessions([removed])
    const view = mountDeletion(ownerA)

    await act(() => view.result.current.removeSession(id))

    expect($sessions.get()).toEqual([removed])
    expect($pinnedSessionIds.get()).toEqual([id])
    expect($selectedStoredSessionId.get()).toBe(id)
    expect($activeSessionId.get()).toBe(runtimeId)
    expect($removedSessionIds.get().has(id)).toBe(false)
  })
})

it('sweeps every tail scope in the redesign when no twin claims the id', async () => {
  const removed = row(ownerA)
  setSessions([removed])
  const view = mountDeletion(ownerA)
  saveTranscriptTail(id, messages, ownerA)
  saveTranscriptTail(id, messages)

  await act(() => view.result.current.removeSession(id, removed))

  expect(loadTranscriptTail(id, ownerA)).toBeNull()
  expect(loadTranscriptTail(id)).toBeNull()
})

it.each([
  [true, false],
  [true, true],
  [false, false]
])(
  'deleting a compressed chat drops sends saved under its earlier ids (redesign: %s, from search: %s)',
  async (redesign, fromSearch) => {
    const previous = $shellChoice.get()
    $shellChoice.set(redesign)

    try {
      // Saved before the lineage row loaded, so under the id the chat had then.
      trackPendingSubmission('earlier-tip', { id: 'send', text: 'full prompt', status: 'unknown' })
      const removed = { ...row(ownerA), _lineage_root_id: 'first-id', _lineage_ids: ['first-id', 'earlier-tip', id] }
      setSessions([removed])
      const view = mountDeletion(ownerA)
      // A search result names only the chat and its root.
      const passed = fromSearch ? { ...removed, _lineage_ids: undefined } : removed

      await act(() => view.result.current.removeSession(id, passed))

      expect(readPendingSubmissions('earlier-tip')).toEqual({})
    } finally {
      $shellChoice.set(previous)
    }
  }
)

describe('pin journal cleanup is scoped to the deleted owner and edit', () => {
  const lineageRoot = 'delete-owner-root'
  const lineageTip = 'delete-owner-tip'
  const journalEdit = (profile: string, rev: number) => ({ connectionId: 'local', pinned: true, profile, rev })

  const lineageRow = (owner: SessionOwnerRoute): SessionInfo => ({
    ...row(owner),
    id: lineageTip,
    _lineage_root_id: lineageRoot
  })

  afterEach(() => {
    updatePinIntent(lineageRoot, null)
    updatePinIntent('delete-owner-bare', null)
    setConnection(null)
  })

  it('keeps another profile’s pending pin edit for the same lineage root (#173560)', async () => {
    updatePinIntent(lineageRoot, journalEdit('work', 1))
    const removed = lineageRow(ownerA)
    const view = mountDeletion(ownerA)

    await act(() => view.result.current.removeSession(lineageTip, removed))

    expect(deleteSession).toHaveBeenCalledWith(lineageTip, ownerA)
    expect(readPinIntents()[lineageRoot]).toEqual(journalEdit('work', 1))
  })

  it('keeps a newer revision written while the delete is in flight (#173560)', async () => {
    updatePinIntent(lineageRoot, journalEdit('default', 1))
    const pending = deferred<{ ok: boolean }>()
    vi.mocked(deleteSession).mockReturnValue(pending.promise)
    const removed = lineageRow(ownerA)
    const view = mountDeletion(ownerA)
    let deleting!: Promise<void>
    act(() => {
      deleting = view.result.current.removeSession(lineageTip, removed)
    })
    await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(lineageTip, ownerA))

    updatePinIntent(lineageRoot, journalEdit('default', 2))
    await act(async () => {
      pending.resolve({ ok: true })
      await deleting
    })

    expect(readPinIntents()[lineageRoot]).toEqual(journalEdit('default', 2))
  })

  it('clears an unchanged pre-request revision for the deleted owner', async () => {
    updatePinIntent(lineageRoot, journalEdit('default', 1))
    const removed = lineageRow(ownerA)
    const view = mountDeletion(ownerA)

    await act(() => view.result.current.removeSession(lineageTip, removed))

    expect(readPinIntents()[lineageRoot]).toBeUndefined()
  })
})

describe('bare-id and classic deletes respect the pin journal owner and revision', () => {
  const lineageRoot = 'delete-owner-bare'
  const lineageTip = 'delete-owner-tip'
  const journalEdit = (profile: string, rev: number) => ({ connectionId: 'local', pinned: true, profile, rev })
  const localConnection = { connectionId: 'local', mode: 'local' } as unknown as HermesConnection
  const lineageRow = (owner: SessionOwnerRoute): SessionInfo => ({
    ...row(owner),
    id: lineageTip,
    _lineage_root_id: 'classic-root'
  })

  afterEach(() => {
    updatePinIntent(lineageRoot, null)
    updatePinIntent('classic-root', null)
    setConnection(null)
  })

  it('keeps another profile’s pending edit when the deleted row is unresolved', async () => {
    setConnection(localConnection)
    updatePinIntent(lineageRoot, journalEdit('work', 1))
    const view = mountDeletion(ownerA)

    await act(() => view.result.current.removeSession(lineageRoot))

    expect(deleteSession).toHaveBeenCalledWith(lineageRoot, undefined)
    expect(readPinIntents()[lineageRoot]).toEqual(journalEdit('work', 1))
  })

  it('keeps a newer revision written during an unresolved-row delete', async () => {
    setConnection(localConnection)
    updatePinIntent(lineageRoot, journalEdit('default', 1))
    const pending = deferred<{ ok: boolean }>()
    vi.mocked(deleteSession).mockReturnValue(pending.promise)
    const view = mountDeletion(ownerA)
    let deleting!: Promise<void>
    act(() => {
      deleting = view.result.current.removeSession(lineageRoot)
    })
    await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(lineageRoot, undefined))

    updatePinIntent(lineageRoot, journalEdit('default', 2))
    await act(async () => {
      pending.resolve({ ok: true })
      await deleting
    })

    expect(readPinIntents()[lineageRoot]).toEqual(journalEdit('default', 2))
  })

  it('does not clear the new gateway’s pin when a delete resolves after a switch', async () => {
    const switchedRoot = 'switch-root'
    const switchedTip = 'switch-tip'
    const gatewayB = {
      baseUrl: 'https://gw-b.example:8443',
      connectionId: 'remote-b',
      mode: 'remote',
      profile: 'default',
      token: 't',
      wsUrl: 'ws://b'
    } as unknown as HermesConnection
    setConnection(localConnection)
    updatePinIntent(switchedRoot, journalEdit('default', 1))
    const pending = deferred<{ ok: boolean }>()
    vi.mocked(deleteSession).mockReturnValue(pending.promise)
    const removed = { ...row(ownerA), id: switchedTip, _lineage_root_id: switchedRoot }
    const view = mountDeletion(ownerA)
    let deleting!: Promise<void>
    act(() => {
      deleting = view.result.current.removeSession(switchedTip, removed)
    })
    await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(switchedTip, ownerA))

    setConnection(gatewayB)
    resetSessionPinMirror()
    withoutPinIntent(() => $pinnedSessionIds.set([switchedRoot]))
    settleRemotePinWrite(
      { ...row(ownerA), connection_id: 'remote-b', id: 'gateway-b-tip', _lineage_root_id: switchedRoot },
      true
    )
    expect($unconfirmedPinWrites.get().has(switchedRoot)).toBe(true)

    await act(async () => {
      pending.resolve({ ok: true })
      await deleting
    })

    expect($pinnedSessionIds.get()).toEqual([switchedRoot])
    expect($unconfirmedPinWrites.get().has(switchedRoot)).toBe(true)
    expect(readPinIntents('')[switchedRoot]).toBeUndefined()
    updatePinIntent(switchedRoot, null)
  })

  describe('classic shell', () => {
    beforeEach(() => $shellChoice.set(false))
    afterEach(() => $shellChoice.set(null))

    it('keeps another profile’s pending edit for the same lineage root', async () => {
      updatePinIntent('classic-root', journalEdit('work', 1))
      const removed = lineageRow(ownerA)
      setSessions([removed])
      const view = mountDeletion(ownerA)
      $pinnedSessionIds.set(['classic-root'])

      await act(() => view.result.current.removeSession(lineageTip, removed))

      expect(readPinIntents()['classic-root']).toEqual(journalEdit('work', 1))
      expect($pinnedSessionIds.get()).toEqual([])
    })

    it('keeps a newer revision written while the delete is in flight', async () => {
      updatePinIntent('classic-root', journalEdit('default', 1))
      const pending = deferred<{ ok: boolean }>()
      vi.mocked(deleteSession).mockReturnValue(pending.promise)
      const removed = lineageRow(ownerA)
      setSessions([removed])
      const view = mountDeletion(ownerA)
      let deleting!: Promise<void>
      act(() => {
        deleting = view.result.current.removeSession(lineageTip, removed)
      })
      await waitFor(() => expect(deleteSession).toHaveBeenCalledWith(lineageTip, ownerA))

      updatePinIntent('classic-root', journalEdit('default', 2))
      await act(async () => {
        pending.resolve({ ok: true })
        await deleting
      })

      expect(readPinIntents()['classic-root']).toEqual(journalEdit('default', 2))
    })

    it('scopes a bare-id delete to its resolved profile rather than the ambient profile', async () => {
      const resolvedId = 'classic-resolved-work'
      const workOwnedId = 'classic-resolved-work-owned'
      setConnection(localConnection)
      vi.mocked(getSession).mockResolvedValueOnce({
        ...row({ connectionId: 'local', profile: 'work' }),
        connection_id: undefined,
        id: resolvedId
      })
      updatePinIntent(resolvedId, journalEdit('default', 1))
      const view = mountDeletion(ownerA)
      await act(() => view.result.current.removeSession(resolvedId))

      expect(deleteSession).toHaveBeenCalledWith(resolvedId, 'work')
      expect(readPinIntents()[resolvedId]).toEqual(journalEdit('default', 1))

      // And when the pending edit does belong to the resolved profile, deleting clears it.
      vi.mocked(getSession).mockResolvedValueOnce({
        ...row({ connectionId: 'local', profile: 'work' }),
        connection_id: undefined,
        id: workOwnedId
      })
      updatePinIntent(workOwnedId, journalEdit('work', 1))
      await act(() => view.result.current.removeSession(workOwnedId))

      expect(readPinIntents()[workOwnedId]).toBeUndefined()
      updatePinIntent(resolvedId, null)
      updatePinIntent(workOwnedId, null)
    })
  })
})

it('deleting a tagged remote twin while that remote is in front keeps the untagged local primary row, pin, and queued prompt', async () => {
  $shellChoice.set(true)
  $primaryGatewayRoute.set({ connectionId: null, mode: 'local' })
  $apiRequestScope.set({ connectionId: 'remote-b', profile: 'default' })
  $fleetRoster.set({
    agents: [],
    primaryConnectionId: 'local',
    sources: [
      { connectionId: 'local', installId: 'gw-local', kind: 'local', label: 'Local', reachable: true },
      { connectionId: 'remote-b', installId: 'gw-remote', kind: 'remote', label: 'Remote', reachable: true }
    ]
  })
  const localRow = {
    ...row({ connectionId: 'local', profile: 'default' }),
    connection_id: undefined,
    id: 'twin-del',
    pinned: true
  }
  const remoteRow = { ...row({ connectionId: 'remote-b', profile: 'default' }), id: 'twin-del', pinned: true }
  const view = mountDeletion({ connectionId: 'remote-b', profile: 'default' })
  setSessions([localRow, remoteRow])
  $pinnedSessionIds.set(['twin-del'])
  enqueueQueuedPrompt('twin-del', { attachments: [], text: 'keep me queued' })

  await act(() => view.result.current.removeSession('twin-del', remoteRow))

  expect($sessions.get().map(session => session.connection_id)).toEqual([undefined])
  expect($pinnedSessionIds.get()).toEqual(['twin-del'])
  expect(getQueuedPrompts('twin-del')).toHaveLength(1)
  $apiRequestScope.set({ connectionId: null, profile: null })
  clearQueuedPrompts('twin-del')
})

it('deleting a local twin keeps an unregistered remote primary row, pin, and queued prompt', async () => {
  $shellChoice.set(true)
  $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
  $fleetRoster.set(null)
  const remotePrimaryRow = {
    ...row({ connectionId: 'local', profile: 'default' }),
    connection_id: undefined,
    id: 'twin-unreg',
    pinned: true
  }
  const localRow = { ...row({ connectionId: 'local', profile: 'default' }), id: 'twin-unreg', pinned: true }
  const view = mountDeletion({ connectionId: 'local', profile: 'default' })
  setSessions([remotePrimaryRow, localRow])
  $pinnedSessionIds.set(['twin-unreg'])
  enqueueQueuedPrompt('twin-unreg', { attachments: [], text: 'keep remote primary queued' })

  await act(() => view.result.current.removeSession('twin-unreg', localRow))

  expect($sessions.get().map(session => session.connection_id)).toEqual([undefined])
  expect($pinnedSessionIds.get()).toEqual(['twin-unreg'])
  expect(getQueuedPrompts('twin-unreg')).toHaveLength(1)
  clearQueuedPrompts('twin-unreg')
})
