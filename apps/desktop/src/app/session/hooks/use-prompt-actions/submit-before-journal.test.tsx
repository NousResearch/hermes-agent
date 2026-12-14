import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { useSubmitPrompt } from './submit'
import type { GatewayRequest } from './utils'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

type ClientSessionState = ReturnType<typeof createClientSessionState>

const bridge = window as unknown as { hermesDesktop?: unknown }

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
  delete bridge.hermesDesktop
})

// Enter in an existing chat: the prompt goes on the wire synchronously, in the Enter task, before
// the crash-recovery journal write is acknowledged by the Electron main process. Any await first
// (that IPC, an empty attachment sync) let the optimistic render React had just queued (80-120 ms on
// a loaded host) run ahead of the socket send on every turn.
it('sends prompt.submit in the Enter task, before the journal write lands, and retires it after', async () => {
  let state: ClientSessionState = createClientSessionState()
  const writes: Array<[string, null | string]> = []
  let landJournalWrite: () => void = () => undefined

  bridge.hermesDesktop = {
    preparedSubmissions: {
      read: vi.fn(async () => '{}'),
      update: vi.fn((key: string, value: null | string) => {
        writes.push([key, value])

        return value === null ? Promise.resolve() : new Promise<void>(resolve => (landJournalWrite = resolve))
      })
    }
  }

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'runtime-a',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const deps = {
    activeSessionIdRef: { current: 'runtime-a' as string | null },
    selectedStoredSessionIdRef: { current: 'stored-a' as string | null },
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => 'runtime-a',
    getRouteToken: () => 'same-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-a', 'runtime-a']]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn((sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn((_sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      state = updater(state)

      return state
    })
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  // Same task as the Enter: any await before the send hands React's queued render the floor first.
  const sent = result.current('hello there')

  const submitted = () => requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit')

  expect(submitted()).toHaveLength(1)

  await act(async () => {
    for (let i = 0; i < 20; i += 1) {
      await Promise.resolve()
    }
  })
  // The write is under way but unacknowledged; the send did not wait for it.
  expect(writes.map(([, value]) => value === null)).toEqual([false])

  await act(async () => {
    landJournalWrite()
    expect(await sent).toBe(true)
  })

  // Written first, retired after: a retirement racing ahead of its write would leave a stale entry.
  expect(writes.map(([, value]) => value === null)).toEqual([false, true])
  expect(writes[0][0]).toBe(writes[1][0])
  expect(state.messages.filter(message => message.role === 'user')).toHaveLength(1)
})
