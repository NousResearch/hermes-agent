import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $freshSessionServed } from '@/store/draft-url-sync'
import { $notifications } from '@/store/notifications'
import { $activeGatewayProfile, $freshSessionRequest, $newChatProfile, markFreshSessionServed } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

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
  $notifications.set([])
  $activeGatewayProfile.set('default')
  $newChatProfile.set('default')
  $freshSessionRequest.set(3)
  $freshSessionServed.set(3)
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $newChatProfile.set(null)
})

// The real submit pipeline with a new-chat draft (no runtime yet) or an existing chat.
function mountSubmit(opts: { create?: () => Promise<null | string>; existing?: boolean } = {}) {
  const states = new Map<string, ClientSessionState>()

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: params?.session_id ?? 'rt-new',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const activeSessionIdRef = { current: opts.existing ? 'rt-old' : null }
  const selectedStoredSessionIdRef = { current: opts.existing ? 'stored-old' : null }

  const createBackendSessionForSend = vi.fn(
    opts.create ??
      (async () => {
        activeSessionIdRef.current = 'rt-new'
        selectedStoredSessionIdRef.current = 'stored-new'

        return 'rt-new'
      })
  )

  const deps = {
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend,
    getRoutedStoredSessionId: () => selectedStoredSessionIdRef.current,
    getRuntimeIdForStoredSession: (id: string) => ({ 'stored-new': 'rt-new', 'stored-old': 'rt-old' })[id] ?? null,
    getRouteToken: () => (selectedStoredSessionIdRef.current ? `/${selectedStoredSessionIdRef.current}` : '/'),
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-old', 'rt-old']]) },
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
    createBackendSessionForSend,
    send: (text = 'hello old profile') => result.current(text),
    submits: () => requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit').length
  }
}

const errorToasts = () => $notifications.get().filter(n => n.kind === 'error')

// Profile rail click: the owner pins move and the fresh-draft request bumps NOW; the chat
// controller serves the new draft one React effect later. Enter in that gap still sends the
// old draft's words — they must not mint a chat on the new profile, and nothing failed.
it('refuses a new-chat send while the switch fresh draft is unserved: no create, no toast', async () => {
  const { createBackendSessionForSend, send, submits } = mountSubmit()

  $newChatProfile.set('omar')
  $freshSessionRequest.set(4) // served still 3

  await act(async () => {
    expect(await send()).toBe(false) // false = the composer re-loads the words and attachments
  })

  expect(createBackendSessionForSend).not.toHaveBeenCalled()
  expect(submits()).toBe(0)
  expect(errorToasts()).toEqual([])
})

// The owner changes while the send awaits the create (the switch lands mid-flight): the create
// declines (null) and the submit treats that as the switch, not as a failure.
it('aborts silently when the owner changes during the create await', async () => {
  const { send, submits } = mountSubmit({
    create: async () => {
      $newChatProfile.set('omar')
      $freshSessionRequest.set(4)

      return null
    }
  })

  await act(async () => {
    expect(await send()).toBe(false)
  })

  expect(submits()).toBe(0)
  expect(errorToasts()).toEqual([])
})

// Controls: a served fresh draft sends normally; so does an existing chat.
it('sends from a served fresh draft once the switch is served', async () => {
  const { createBackendSessionForSend, send, submits } = mountSubmit()

  $newChatProfile.set('omar')
  $freshSessionRequest.set(4)
  markFreshSessionServed(4)

  await act(async () => {
    expect(await send()).toBe(true)
  })

  expect(createBackendSessionForSend).toHaveBeenCalledTimes(1)
  expect(submits()).toBe(1)
})

it('sends into an existing chat normally', async () => {
  const { createBackendSessionForSend, send, submits } = mountSubmit({ existing: true })

  await act(async () => {
    expect(await send()).toBe(true)
  })

  expect(createBackendSessionForSend).not.toHaveBeenCalled()
  expect(submits()).toBe(1)
})
