import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $dismissedMainDraftKey,
  collectCurrentProvisionalChats,
  deleteProvisionalChat,
  NEW_SESSION_DRAFT_ID
} from '@/app/chat/sidebar/provisional-chats'
import { deleteSession, type SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { requestGatewayForAgent } from '@/store/gateway'
import { $projectTree, getProjectTreeConnectionId } from '@/store/projects'
import {
  $selectedStoredSessionId,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  rotateFreshDraftKey,
  setActiveSessionId,
  setFreshDraftReady,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import { $removedSessionIds, $sessionMutationsInFlight } from '@/store/session-removal'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, clearAllSessionStates, recordSessionEventScope } from '@/store/session-states'
import { $archivedSessions } from '@/store/sidebar-archive'
import { makeSessionInfo } from '@/test/session-info'

import type { ClientSessionState } from '../../../types'

import { useSessionActions } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn()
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

const LABEL = 'Untitled chat'
const draftId = 'draft-tab-1'
const draftRuntime = 'draft-runtime-1'
const mainId = 'main-chat'
const mainRuntime = 'main-runtime'
const owner: SessionOwnerRoute = { connectionId: 'local', profile: 'research' }

/** The ownership stub `openNewSessionTile({ listed: false })` parks for an unsent tab. */
function draftStub(): SessionInfo {
  return makeSessionInfo({
    connection_id: owner.connectionId,
    id: draftId,
    last_active: 10,
    message_count: 0,
    preview: null,
    profile: owner.profile,
    started_at: 10,
    title: null
  })
}

function mountActions() {
  const draftState: ClientSessionState = createClientSessionState(draftId)
  const mainState: ClientSessionState = createClientSessionState(mainId)
  const activeSessionIdRef = { current: mainRuntime as string | null }
  const selectedStoredSessionIdRef = { current: mainId as string | null }
  const runtimeIdByStoredSessionIdRef = {
    current: new Map([
      [draftId, draftRuntime],
      [mainId, mainRuntime]
    ])
  }
  const sessionStateByRuntimeIdRef = {
    current: new Map([
      [draftRuntime, draftState],
      [mainRuntime, mainState]
    ])
  }
  const navigate = vi.fn()
  const requestGateway = vi.fn().mockResolvedValue({})

  const updateSessionState = vi.fn((runtime: string, updater: (value: ClientSessionState) => ClientSessionState) => {
    const next = updater(sessionStateByRuntimeIdRef.current.get(runtime) ?? createClientSessionState(draftId))
    sessionStateByRuntimeIdRef.current.set(runtime, next)
    $sessionStates.set({ ...$sessionStates.get(), [runtime]: next })

    return next
  })

  // Main holds an ordinary chat; the draft lives in its own tab, unsent and unlisted.
  setActiveSessionId(mainRuntime)
  setSelectedStoredSessionId(mainId)
  setSessionOwnerHint(draftId, owner)
  recordSessionEventScope({ connectionId: owner.connectionId, profile: owner.profile, session_id: draftRuntime })
  $sessionStates.set({ [draftRuntime]: draftState, [mainRuntime]: mainState })
  $sessionTiles.set([{ ownerRoute: owner, runtimeId: draftRuntime, storedSessionId: draftId }])
  setUnlistedSessionOwnerRows([draftStub()])

  const hook = renderHook(() =>
    useSessionActions({
      activeSessionId: mainRuntime,
      activeSessionIdRef,
      busyRef: { current: false },
      creatingSessionRef: { current: false },
      ensureSessionState: () => mainState,
      getRouteToken: () => 'route',
      getRoutedStoredSessionId: () => selectedStoredSessionIdRef.current,
      navigate,
      requestGateway,
      resetViewSync: vi.fn(),
      routedSessionId: mainId,
      runtimeIdByStoredSessionIdRef,
      selectedStoredSessionId: mainId,
      selectedStoredSessionIdRef,
      sessionStateByRuntimeIdRef,
      syncSessionStateToView: vi.fn(),
      updateSessionState
    })
  )

  return { ...hook, navigate, requestGateway, runtimeIdByStoredSessionIdRef }
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(deleteSession).mockResolvedValue({ ok: true })
  vi.mocked(getProjectTreeConnectionId).mockReturnValue(null)
  $removedSessionIds.set(new Set())
  $sessionMutationsInFlight.set(new Set())
  $dismissedMainDraftKey.set(null)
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
  setFreshDraftReady(false)
  $removedSessionIds.set(new Set())
  $sessionMutationsInFlight.set(new Set())
  $dismissedMainDraftKey.set(null)
  _resetSessionOwnerHintsForTests({ storage: true })
})

describe('deleting a provisional draft from the sidebar', () => {
  it('deletes a minted draft tab through its owner: closes the tab, drops the stub, leaves main alone', async () => {
    const view = mountActions()
    const [row] = collectCurrentProvisionalChats(LABEL)

    expect(row).toMatchObject({ id: draftId, provisional: true })

    let pending: Promise<void> | undefined

    await act(async () => {
      deleteProvisionalChat(row, (id, ownerRow) => {
        pending = view.result.current.removeSession(id, ownerRow)
      })
      await pending
    })

    expect(deleteSession).toHaveBeenCalledTimes(1)
    expect(deleteSession).toHaveBeenCalledWith(draftId, owner)
    // Its runtime is ended on the draft's own owner, never on the main chat.
    expect(requestGatewayForAgent).toHaveBeenCalledWith(owner.connectionId, owner.profile, 'session.close', {
      session_id: draftRuntime
    })
    expect(vi.mocked(requestGatewayForAgent).mock.calls.some(call => JSON.stringify(call).includes(mainRuntime))).toBe(
      false
    )
    expect($sessionTiles.get()).toEqual([])
    expect($unlistedSessionOwnerRows.get()).toEqual([])
    expect($removedSessionIds.get().has(draftId)).toBe(true)
    expect(view.runtimeIdByStoredSessionIdRef.current.has(draftId)).toBe(false)
    expect(collectCurrentProvisionalChats(LABEL)).toEqual([])
    // The chat in main is untouched: no route change, same selection.
    expect(view.navigate).not.toHaveBeenCalled()
    expect($selectedStoredSessionId.get()).toBe(mainId)
  })

  it('puts the draft back when the backend delete fails', async () => {
    vi.mocked(deleteSession).mockRejectedValueOnce(new Error('boom'))
    const view = mountActions()
    const [row] = collectCurrentProvisionalChats(LABEL)

    await act(() => view.result.current.removeSession(row.id, row))

    expect($unlistedSessionOwnerRows.get().map(stub => stub.id)).toEqual([draftId])
    expect($removedSessionIds.get().has(draftId)).toBe(false)
    expect(collectCurrentProvisionalChats(LABEL).map(stub => stub.id)).toEqual([draftId])
  })

  it('never sends the sessionless main draft id to any backend', async () => {
    const view = mountActions()
    // Main shows a fresh draft instead of a chat.
    setActiveSessionId(null)
    setSelectedStoredSessionId(null)
    setFreshDraftReady(true)
    rotateFreshDraftKey()
    const main = collectCurrentProvisionalChats(LABEL).find(row => row.id === NEW_SESSION_DRAFT_ID)!
    const removeSession = vi.fn((id: string, ownerRow?: SessionInfo) => view.result.current.removeSession(id, ownerRow))

    await act(async () => deleteProvisionalChat(main, removeSession))

    expect(removeSession).not.toHaveBeenCalled()
    expect(deleteSession).not.toHaveBeenCalled()
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
    expect(view.requestGateway).not.toHaveBeenCalled()
    // Only its row goes; the open draft tab is still listed.
    expect(collectCurrentProvisionalChats(LABEL).map(row => row.id)).toEqual([draftId])
  })
})
