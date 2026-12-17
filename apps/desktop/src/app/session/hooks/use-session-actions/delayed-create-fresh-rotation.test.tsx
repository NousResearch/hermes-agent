import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import {
  adoptNewSessionDraft,
  clearSessionDraft,
  freshDraftScope,
  newSessionDraftAnnouncedFor,
  pendingNewSessionDraftKey,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { clearNotifications } from '@/store/notifications'
import {
  $freshDraftKey,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setFreshDraftReady,
  setNewChatWorkspaceTarget,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'

import { deferred } from '../../../../test/deferred'
import type { ClientSessionState } from '../../../types'

import { useSessionActions } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getAllSessionMessages: vi.fn(),
  getLatestSessionMessages: vi.fn(),
  getSession: vi.fn()
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('@/store/gateway', async importOriginal => {
  const original = await importOriginal<Record<string, unknown>>()

  return {
    ...original,
    requestGatewayForAgent: vi.fn().mockResolvedValue({}),
    retainGatewayForAgent: vi.fn(async () => () => undefined)
  }
})

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  revealTreePane: vi.fn()
}))

const createdKeys: string[] = []

beforeEach(() => {
  vi.clearAllMocks()
  clearNotifications()
  clearAllSessionStates()
  setSessions([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setFreshDraftReady(false)
  setNewChatWorkspaceTarget(undefined)
  adoptNewSessionDraft(null)
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  adoptNewSessionDraft(null)
  clearSessionDraft(null)
  clearSessionDraft('stored-from-a')
  clearSessionDraft('stored-held-a')

  while (createdKeys.length > 0) {
    clearSessionDraft(createdKeys.pop())
  }

  clearSessionDraft($freshDraftKey.get())
  clearAllSessionStates()
  clearNotifications()
  setSessions([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setFreshDraftReady(false)
  setNewChatWorkspaceTarget(undefined)
  _resetSessionOwnerHintsForTests({ storage: true })
  rotateFreshDraftKey()
})

describe('delayed session.create fresh-lifecycle isolation', () => {
  it('aborts and closes a delayed create when fresh B rotates mid-create so B never adopts A’s session', async () => {
    const freshKeyA = rotateFreshDraftKey()
    createdKeys.push(freshKeyA)

    const createResponse = deferred<{ session_id: string; stored_session_id: string }>()
    const activeSessionIdRef = { current: null as string | null }
    const selectedStoredSessionIdRef = { current: null as string | null }
    const busyRef = { current: false }
    const creatingSessionRef = { current: false }
    const runtimeIdByStoredSessionIdRef = { current: new Map<string, string>() }
    const sessionStateByRuntimeIdRef = { current: new Map<string, ClientSessionState>() }
    const navigate = vi.fn()

    const requestGatewaySpy = vi.fn(async (method: string, _params?: Record<string, unknown>) => {
      if (method === 'session.create') {
        return await createResponse.promise
      }

      return {}
    })

    const requestGateway = <T,>(method: string, params?: Record<string, unknown>): Promise<T> =>
      requestGatewaySpy(method, params) as Promise<T>

    const updateSessionState = vi.fn(
      (sessionId: string, updater: (state: ClientSessionState) => ClientSessionState, stored?: string | null) => {
        const current =
          sessionStateByRuntimeIdRef.current.get(sessionId) ?? createClientSessionState(stored ?? sessionId)
        const next = updater(current)
        sessionStateByRuntimeIdRef.current.set(sessionId, next)

        return next
      }
    )

    const { result } = renderHook(() =>
      useSessionActions({
        activeSessionId: null,
        activeSessionIdRef,
        busyRef,
        creatingSessionRef,
        ensureSessionState: (sessionId, stored) => createClientSessionState(stored ?? sessionId),
        getRouteToken: () => '/::',
        getRoutedStoredSessionId: () => null,
        navigate,
        requestGateway,
        resetViewSync: vi.fn(),
        routedSessionId: null,
        runtimeIdByStoredSessionIdRef,
        selectedStoredSessionId: null,
        selectedStoredSessionIdRef,
        sessionStateByRuntimeIdRef,
        syncSessionStateToView: vi.fn(),
        updateSessionState
      })
    )

    let createPromise!: Promise<string | null>
    act(() => {
      createPromise = result.current.createBackendSessionForSend('hello from A')
    })

    await vi.waitFor(() => {
      expect(requestGatewaySpy).toHaveBeenCalledWith('session.create', expect.any(Object))
    })

    // User starts fresh chat B while A's session.create is still in flight; both
    // stay on the `/new` route with `selectedStoredSessionId === null`.
    act(() => {
      result.current.startFreshSessionDraft()
    })

    const freshKeyB = freshDraftScope()
    createdKeys.push(freshKeyB)
    expect(freshKeyB).not.toBe(freshKeyA)
    stashSessionDraft(freshKeyB, 'private draft in B', [])

    await act(async () => {
      createResponse.resolve({ session_id: 'rt-from-a', stored_session_id: 'stored-from-a' })
      await createPromise
    })

    await expect(createPromise).resolves.toBeNull()
    expect(requestGatewaySpy).toHaveBeenCalledWith('session.close', { session_id: 'rt-from-a' })
    expect(navigate.mock.calls.some(([path]) => String(path).includes('stored-from-a'))).toBe(false)
    expect(newSessionDraftAnnouncedFor('stored-from-a')).toBe(false)
    expect(pendingNewSessionDraftKey()).toBeNull()
    expect(adoptNewSessionDraft('stored-from-a', freshKeyB)).toBe(false)
    expect(takeSessionDraft('stored-from-a').text).toBe('')
    expect(takeSessionDraft(freshKeyB).text).toBe('private draft in B')
  })

  async function renderHeldCreateActions() {
    const freshKeyA = rotateFreshDraftKey()
    createdKeys.push(freshKeyA)

    const activeSessionIdRef = { current: null as string | null }
    const selectedStoredSessionIdRef = { current: null as string | null }
    const busyRef = { current: false }
    const creatingSessionRef = { current: false }
    const runtimeIdByStoredSessionIdRef = { current: new Map<string, string>() }
    const sessionStateByRuntimeIdRef = { current: new Map<string, ClientSessionState>() }
    const navigate = vi.fn()

    const requestGatewaySpy = vi.fn(async (method: string) => {
      if (method === 'session.create') {
        return { session_id: 'rt-held-a', stored_session_id: 'stored-held-a' }
      }

      return {}
    })

    const requestGateway = <T,>(method: string, _params?: Record<string, unknown>): Promise<T> =>
      requestGatewaySpy(method) as Promise<T>

    const updateSessionState = vi.fn(
      (sessionId: string, updater: (state: ClientSessionState) => ClientSessionState, stored?: string | null) => {
        const current =
          sessionStateByRuntimeIdRef.current.get(sessionId) ?? createClientSessionState(stored ?? sessionId)
        const next = updater(current)
        sessionStateByRuntimeIdRef.current.set(sessionId, next)

        return next
      }
    )

    const { result } = renderHook(() =>
      useSessionActions({
        activeSessionId: null,
        activeSessionIdRef,
        busyRef,
        creatingSessionRef,
        ensureSessionState: (sessionId, stored) => createClientSessionState(stored ?? sessionId),
        getRouteToken: () => '/::',
        getRoutedStoredSessionId: () => null,
        navigate,
        requestGateway,
        resetViewSync: vi.fn(),
        routedSessionId: null,
        runtimeIdByStoredSessionIdRef,
        selectedStoredSessionId: null,
        selectedStoredSessionIdRef,
        sessionStateByRuntimeIdRef,
        syncSessionStateToView: vi.fn(),
        updateSessionState
      })
    )

    let held: { abandon: () => void; publish: () => boolean } | undefined
    vi.useFakeTimers()

    await act(async () => {
      await result.current.createBackendSessionForSend('named chat', {
        holdViewPublish: (publish, abandon) => {
          held = { abandon, publish }
        }
      })
    })

    expect(creatingSessionRef.current).toBe(true)
    expect(held).toBeDefined()

    return { creatingSessionRef, freshKeyA, held: held!, navigate, result }
  }

  it('cancels and blocks the 3s create retry timer after fresh B starts while A’s view is held', async () => {
    const { creatingSessionRef, freshKeyA, held, navigate, result } = await renderHeldCreateActions()

    // User starts fresh chat B before the held view settles and before the 3s retry timer fires.
    act(() => {
      result.current.startFreshSessionDraft()
    })
    const freshKeyB = freshDraftScope()
    createdKeys.push(freshKeyB)
    expect(freshKeyB).not.toBe(freshKeyA)

    navigate.mockClear()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(navigate).not.toHaveBeenCalled()
    expect(creatingSessionRef.current).toBe(false)
    expect(held.publish()).toBe(false)
    expect(newSessionDraftAnnouncedFor('stored-held-a')).toBe(false)
  })

  it('drops an armed 3s create retry timer when rotateFreshDraftKey advances directly without startFreshSessionDraft', async () => {
    const { creatingSessionRef, freshKeyA, held, navigate } = await renderHeldCreateActions()

    // Rotate the fresh lifecycle key directly while leaving the 3s retry timer armed.
    const freshKeyB = rotateFreshDraftKey()
    createdKeys.push(freshKeyB)
    expect(freshKeyB).not.toBe(freshKeyA)

    navigate.mockClear()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(navigate).not.toHaveBeenCalled()
    expect(creatingSessionRef.current).toBe(false)
    expect(held.publish()).toBe(false)
    expect(newSessionDraftAnnouncedFor('stored-held-a')).toBe(false)
  })
})
