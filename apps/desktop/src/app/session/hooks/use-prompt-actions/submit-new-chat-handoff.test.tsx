import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { clearSessionDraft, rotateFreshDraftKey } from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions, $turnStartedAt } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { deferred } from '@/test/deferred'

import type { SessionCreateOverrides } from '../use-session-actions/create-overrides'

import { adoptPreparedSubmission } from './prepared-submissions'
import { useSubmitPrompt } from './submit'
import type { GatewayRequest } from './utils'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

vi.mock('./prepared-submissions', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()
  const realAdopt = actual.adoptPreparedSubmission as typeof adoptPreparedSubmission

  return {
    ...actual,
    adoptPreparedSubmission: vi.fn((...args: Parameters<typeof adoptPreparedSubmission>) => realAdopt(...args))
  }
})

type ClientSessionState = ReturnType<typeof createClientSessionState>
type CreateForSend = (preview: null | string | undefined, overrides?: SessionCreateOverrides) => Promise<null | string>

interface NewChatRefs {
  activeSessionIdRef: { current: null | string }
  selectedStoredSessionIdRef: { current: null | string }
  routeToken: { current: string }
  states: Map<string, ClientSessionState>
  clock: { now: number }
}

const ENTER = 1_000_000

beforeEach(() => {
  window.localStorage.clear()
  clearNotifications()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set(null)
  $activeGatewayProfile.set('default')
  $turnStartedAt.set(null)
})
afterEach(() => {
  cleanup()
  clearNotifications()
  clearSessionDraft(null)
  rotateFreshDraftKey()
  vi.restoreAllMocks()
})

// A new-chat submit (no active runtime) whose session.create is `create`; the clock reads ENTER.
function newChatSubmit(create: (refs: NewChatRefs) => CreateForSend) {
  const states = new Map<string, ClientSessionState>()
  const busyRef = { current: false }

  const refs: NewChatRefs = {
    activeSessionIdRef: { current: null },
    selectedStoredSessionIdRef: { current: null },
    routeToken: { current: 'new-route' },
    states,
    clock: { now: ENTER }
  }

  vi.spyOn(Date, 'now').mockImplementation(() => refs.clock.now)

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'rt-new',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const createBackendSessionForSend = vi.fn(create(refs))

  const deps = {
    activeSessionIdRef: refs.activeSessionIdRef,
    selectedStoredSessionIdRef: refs.selectedStoredSessionIdRef,
    busyRef,
    copy: en.desktop,
    createBackendSessionForSend,
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: (id: string) => (id === 'stored-new' ? 'rt-new' : null),
    getRouteToken: () => refs.routeToken.current,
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

  return {
    busyRef,
    createBackendSessionForSend,
    refs,
    send: (text = 'first message', options?: { submission_id?: string }) => result.current(text, options),
    submits: () => requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit').length
  }
}

// What the real create does once the runtime exists: select it, then hand the caller the view
// publication (and its abandon path) when asked to hold it.
function createdRuntime(
  refs: NewChatRefs,
  overrides: SessionCreateOverrides | undefined,
  publish: () => void,
  abandon: () => void = () => undefined
) {
  refs.activeSessionIdRef.current = 'rt-new'
  refs.selectedStoredSessionIdRef.current = 'stored-new'
  refs.states.set('rt-new', createClientSessionState('stored-new'))

  if (overrides?.holdViewPublish) {
    overrides.holdViewPublish(() => {
      publish()

      return true
    }, abandon)
  } else {
    publish()
  }

  return 'rt-new'
}

// Enter in a new chat: prompt.submit goes on the wire before the new chat's view publishes (its
// render and mount-effect RPCs used to run first), and the pending turn (bubble, busy, waiting row)
// already sits on the created runtime when the view moves onto it, or the "Waiting for <model>" row
// unmounts for a frame. The turn clock reads from Enter, not from when session.create came back.
it('sends prompt.submit before the created view publishes, seeded, with the turn clock at Enter', async () => {
  let atHandoff: { state?: ClientSessionState; submits: number } | undefined

  const { refs, send, submits } = newChatSubmit(refs => async (_preview, overrides) => {
    refs.clock.now = ENTER + 2_000 // session.create took two seconds

    return createdRuntime(refs, overrides, () => {
      overrides?.onRuntimeCreated?.('rt-new', 'stored-new')
      // The view switches to the created runtime here (setActiveSessionId in the real create).
      atHandoff = { state: refs.states.get('rt-new'), submits: submits() }
    })
  })

  await act(async () => {
    expect(await send()).toBe(true)
  })

  expect(atHandoff?.submits).toBe(1)
  expect(atHandoff?.state?.busy).toBe(true)
  expect(atHandoff?.state?.awaitingResponse).toBe(true)
  expect(atHandoff?.state?.messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(atHandoff?.state?.turnStartedAt).toBe(ENTER)
  // The later idempotent seed keeps the one bubble and the Enter-time clock.
  expect(refs.states.get('rt-new')?.messages.filter(message => message.role === 'user')).toHaveLength(1)
  expect(refs.states.get('rt-new')?.turnStartedAt).toBe(ENTER)
})

// The draft's waiting row counts from Enter; a create that fails takes that clock down with it,
// but never a clock another turn has set since.
it('clears the Enter clock it seeded when session.create fails', async () => {
  const { send, submits } = newChatSubmit(() => async () => {
    throw new Error('create failed')
  })

  await act(async () => {
    expect(await send()).toBe(false)
  })

  expect(submits()).toBe(0)
  expect($turnStartedAt.get()).toBeNull()

  const { send: sendAgain } = newChatSubmit(() => async () => {
    $turnStartedAt.set(ENTER + 5) // a successor turn owns the clock now

    return null
  })

  await act(async () => {
    expect(await sendAgain()).toBe(false)
  })

  expect($turnStartedAt.get()).toBe(ENTER + 5)
})


// The user picks another chat while the create is still finishing (a `/new <name>` title RPC):
// the held view of the abandoned chat must never publish (it navigates back and re-selects it),
// and nothing is sent to it.
it('abandons, never publishes, the held view when the user switches chats during the title wait', async () => {
  let published = 0
  let abandoned = 0

  const { refs, send, submits } = newChatSubmit(refs => async (_preview, overrides) => {
    createdRuntime(
      refs,
      overrides,
      () => {
        published += 1
      },
      () => {
        abandoned += 1
      }
    )

    await Promise.resolve() // session.title in flight; the user clicks another chat
    refs.activeSessionIdRef.current = 'rt-other'
    refs.selectedStoredSessionIdRef.current = 'stored-other'
    refs.routeToken.current = 'other-route'

    return 'rt-new'
  })

  await act(async () => {
    expect(await send()).toBe(false)
  })

  expect(submits()).toBe(0)
  expect(published).toBe(0)
  expect(abandoned).toBe(1)
})

it('aborts an explicit fresh retry before creating a session when the fresh key rotates during adoption', async () => {
  rotateFreshDraftKey()
  const adoption = deferred<Awaited<ReturnType<typeof adoptPreparedSubmission>>>()
  vi.mocked(adoptPreparedSubmission).mockImplementationOnce(() => adoption.promise)

  const { busyRef, createBackendSessionForSend, send, submits } = newChatSubmit(() => async () => 'rt-unexpected')

  let sendPromise!: Promise<boolean>
  act(() => {
    sendPromise = send('retry prompt', { submission_id: 'retry-sub-1' })
  })

  // Fresh B starts while the retry adoption lookup is still awaiting storage.
  rotateFreshDraftKey()

  await act(async () => {
    adoption.resolve(undefined)
    expect(await sendPromise).toBe(false)
  })

  expect(createBackendSessionForSend).not.toHaveBeenCalled()
  expect(submits()).toBe(0)
  expect(busyRef.current).toBe(false)
  expect($notifications.get()).toEqual([])
})
