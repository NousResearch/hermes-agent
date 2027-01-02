import { GatewayTransportError, JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $notifications, clearNotifications } from '@/store/notifications'
import { journaledPendingSessions, reconcilePendingSubmissions } from '@/store/pending-submissions'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { useSubmitPrompt } from './submit'
import type { GatewayRequest } from './utils'

const noteSentMessage = vi.hoisted(() => vi.fn())

vi.mock('@/store/ia-first-result', () => ({ noteSentMessage }))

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
  clearNotifications()
  noteSentMessage.mockClear()
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.restoreAllMocks()
})

function refusedSend(answer: (params: Record<string, unknown>) => unknown = refuse) {
  let state: ClientSessionState = createClientSessionState()

  const requestGateway = vi.fn(
    async (method: string, params?: Record<string, unknown>) =>
      (method === 'prompt.submit' ? answer(params ?? {}) : {}) as never
  )

  const deps = {
    activeSessionIdRef: { current: 'runtime-a' as string | null },
    selectedStoredSessionIdRef: { current: 'stored-a' as string | null },
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => 'runtime-a',
    getRouteToken: () => 'same-route',
    requestGateway: requestGateway as GatewayRequest,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-a', 'runtime-a']]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn((_sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      state = updater(state)

      return state
    })
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  return { result, state: () => state }
}

function refuse(): never {
  throw new JsonRpcGatewayError('Invalid params', { code: 4000 })
}

const failureToasts = () => $notifications.get().filter(item => item.title === en.desktop.promptFailed)

// The composer stashes a typed send and loads it back on refusal (use-composer-submit), so a refused
// composer send must leave exactly one copy of the words and one error surface.
it('redesign: a refused composer send rolls back whole, leaving the toast as its one error surface', async () => {
  $shellChoice.set(true)
  const { result, state } = refusedSend()

  await act(async () => {
    expect(await result.current('reply with pong', { composerScope: 'stored-a', submission_id: 's-1' })).toBe(false)
  })

  expect(state().messages.filter(message => message.role === 'user')).toHaveLength(0)
  expect(state().messages.some(message => message.error)).toBe(false)
  expect(state().busy).toBe(false)
  expect(failureToasts()).toHaveLength(1)
  expect(journaledPendingSessions()).not.toContain('stored-a')
})

it('a dropped submit reply needs a resume, without reporting a refusal or sending again', async () => {
  const send = vi.fn(() => { throw new GatewayTransportError('disconnected', 'socket dropped') })
  const { result, state } = refusedSend(send)
  const onDeliveryUnknown = vi.fn()

  await act(async () => {
    expect(await result.current('hello', { composerScope: 'stored-a', submission_id: 'lost', onDeliveryUnknown })).toBe(false)
  })

  expect(journaledPendingSessions()).toContain('stored-a')
  expect(send).toHaveBeenCalledTimes(1)
  expect(onDeliveryUnknown).toHaveBeenCalledOnce()
  expect(failureToasts()).toHaveLength(0)
  expect(state().messages.some(message => message.error)).toBe(false)
  expect(state().busy).toBe(false)

  // An empty resume is not proof of admission. A later retry can still use the same id.
  reconcilePendingSubmissions('stored-a', [])
  expect(journaledPendingSessions()).not.toContain('stored-a')
  reconcilePendingSubmissions('stored-a', [{ admission_id: 'lost', status: 'started', user: 'hello' }])
  expect(journaledPendingSessions()).toContain('stored-a')
})

it.each([
  ['redesign, no composer to refill', true, {}],
  ['classic', false, { composerScope: 'stored-a' }]
])('a dropped submit reply keeps the only copy of the words (%s)', async (_name, redesign, options) => {
  $shellChoice.set(redesign)
  const { result, state } = refusedSend(() => { throw new GatewayTransportError('disconnected', 'socket dropped') })

  await act(async () => {
    expect(await result.current('hello', { ...options, submission_id: 'lost-kept' })).toBe(false)
  })

  expect(state().messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(state().messages.flatMap(message => message.error ?? [])).toEqual([en.promptNotices.legacySendUnconfirmed])
  expect(failureToasts()).toHaveLength(0)
})

it('redesign: a send nothing gives back keeps its bubble and the in-thread error card', async () => {
  $shellChoice.set(true)
  const { result, state } = refusedSend()

  // No composerScope: a queue drain or an external request, whose words the composer does not reload.
  await act(async () => {
    expect(await result.current('reply with pong', { submission_id: 's-2' })).toBe(false)
  })

  expect(state().messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(state().messages.some(message => message.error)).toBe(true)
})

it('classic: a refused composer send keeps the bubble with its error card, as on main', async () => {
  $shellChoice.set(false)
  const { result, state } = refusedSend()

  await act(async () => {
    expect(await result.current('reply with pong', { composerScope: 'stored-a', submission_id: 's-3' })).toBe(false)
  })

  expect(state().messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(state().messages.some(message => message.error)).toBe(true)
})

// A spoken request (#180982): its caller holds the words, so no bubble and no second notice, whichever way the line went.
it.each([
  ['connection_changed', true],
  ['disconnected', true],
  ['no_reply', true],
  ['not_connected', false]
] as const)('a send whose caller keeps the words leaves them to it (%s)', async (kind, mayHaveArrived) => {
  const { result, state } = refusedSend(() => { throw new GatewayTransportError(kind, 'gone') })
  const onDeliveryUnknown = vi.fn()

  await act(async () => {
    expect(await result.current('hello', { keepsWords: true, onDeliveryUnknown, submission_id: `kept-${kind}` })).toBe(false)
  })

  expect(onDeliveryUnknown.mock.calls.length > 0).toBe(mayHaveArrived)
  expect(state().messages).toHaveLength(0)
  expect(state().busy).toBe(false)
  expect($notifications.get()).toHaveLength(0)
})

// A sent message (and a newcomer's first one) is one the backend took: a refused send spends nothing.
it('counts a message only once prompt.submit acknowledges it', async () => {
  const refused = refusedSend()

  await act(async () => {
    expect(await refused.result.current('reply with pong', { submission_id: 's-4' })).toBe(false)
  })

  expect(noteSentMessage).not.toHaveBeenCalled()

  const accepted = refusedSend(params => ({ status: 'started', submission_id: params.submission_id }))

  await act(async () => {
    expect(await accepted.result.current('reply with pong', { submission_id: 's-5' })).toBe(true)
  })

  expect(noteSentMessage).toHaveBeenCalledExactlyOnceWith('sessions')
})
