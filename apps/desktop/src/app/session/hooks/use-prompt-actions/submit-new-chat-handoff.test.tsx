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

// Enter in a new chat: prompt.submit goes on the wire before the new chat's view publishes (its
// render and mount-effect RPCs used to run first), and the pending turn (bubble, busy, waiting row)
// already sits on the created runtime when the view moves onto it, or the "Waiting for <model>" row
// unmounts for a frame. The turn clock reads from Enter, not from when session.create came back.
it('sends prompt.submit before the created view publishes, seeded, with the turn clock at Enter', async () => {
  const states = new Map<string, ClientSessionState>()
  const ENTER = 1_000_000
  let now = ENTER
  vi.spyOn(Date, 'now').mockImplementation(() => now)

  const activeSessionIdRef = { current: null as null | string }
  const selectedStoredSessionIdRef = { current: null as null | string }
  let atHandoff: { state?: ClientSessionState; submits: number } | undefined

  const createBackendSessionForSend = vi.fn(async (_preview?: null | string, overrides?: SessionCreateOverrides) => {
    now = ENTER + 2_000 // session.create took two seconds
    activeSessionIdRef.current = 'rt-new'
    selectedStoredSessionIdRef.current = 'stored-new'
    states.set('rt-new', createClientSessionState('stored-new'))

    const publish = () => {
      overrides?.onRuntimeCreated?.('rt-new', 'stored-new')
      // The view switches to the created runtime here (setActiveSessionId in the real create).
      atHandoff = { state: states.get('rt-new'), submits: submits() }
    }

    if (overrides?.holdViewPublish) {
      overrides.holdViewPublish(publish)
    } else {
      publish()
    }

    return 'rt-new'
  })

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'rt-new',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const submits = () => requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit').length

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
    syncAttachmentsForSubmit: vi.fn((sessionId: string) => ({ sessionId, attachments: [] })),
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

  expect(atHandoff?.submits).toBe(1)
  expect(atHandoff?.state?.busy).toBe(true)
  expect(atHandoff?.state?.awaitingResponse).toBe(true)
  expect(atHandoff?.state?.messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(atHandoff?.state?.turnStartedAt).toBe(ENTER)
  // The later idempotent seed keeps the one bubble and the Enter-time clock.
  expect(states.get('rt-new')?.messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(states.get('rt-new')?.turnStartedAt).toBe(ENTER)
})
