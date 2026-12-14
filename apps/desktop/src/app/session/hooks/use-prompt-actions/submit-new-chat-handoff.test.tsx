import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import type { SessionCreateOverrides } from '../use-session-actions/create-overrides'

import { useSubmitPrompt } from './submit'
import type { GatewayRequest } from './utils'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

type ClientSessionState = ReturnType<typeof createClientSessionState>

beforeEach(() => {
  window.localStorage.clear()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set(null)
  $activeGatewayProfile.set('default')
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

// Enter in a new chat: the pending turn (bubble, busy, waiting row) must already sit on the
// created runtime when the view moves onto it, or the "Waiting for <model>" row unmounts for a
// frame. Its clock must read from Enter, not from when session.create came back.
it('seeds the created runtime before the view moves to it, with the turn clock at Enter', async () => {
  const states = new Map<string, ClientSessionState>()
  const ENTER = 1_000_000
  let now = ENTER
  vi.spyOn(Date, 'now').mockImplementation(() => now)

  const activeSessionIdRef = { current: null as null | string }
  const selectedStoredSessionIdRef = { current: null as null | string }
  let atHandoff: ClientSessionState | undefined

  const createBackendSessionForSend = vi.fn(async (_preview?: null | string, overrides?: SessionCreateOverrides) => {
    now = ENTER + 2_000 // session.create took two seconds
    activeSessionIdRef.current = 'rt-new'
    selectedStoredSessionIdRef.current = 'stored-new'
    states.set('rt-new', createClientSessionState('stored-new'))
    overrides?.onRuntimeCreated?.('rt-new', 'stored-new')
    // The view switches to the created runtime here (setActiveSessionId in the real create).
    atHandoff = states.get('rt-new')

    return 'rt-new'
  })

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'rt-new',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest

  const deps = {
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend,
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: (id: string) => (id === 'stored-new' ? 'rt-new' : null),
    getRouteToken: () => 'new-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn((sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.get(sid) ?? createClientSessionState())
      states.set(sid, next)

      return next
    })
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  await act(async () => {
    expect(await result.current('first message')).toBe(true)
  })

  expect(atHandoff?.busy).toBe(true)
  expect(atHandoff?.awaitingResponse).toBe(true)
  expect(atHandoff?.messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(atHandoff?.turnStartedAt).toBe(ENTER)
  // The later idempotent seed keeps the one bubble and the Enter-time clock.
  expect(states.get('rt-new')?.messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(states.get('rt-new')?.turnStartedAt).toBe(ENTER)
})
