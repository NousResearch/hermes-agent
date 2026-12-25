import { act, cleanup, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { getLatestSessionMessages } from '@/hermes'
import { resetInFlightTurnJournalStateForTests } from '@/lib/inflight-turn-journal'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $resumeFailedSessionId,
  $resumeReattachSessionId,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { useSessionActions } from './use-session-actions'
import { useSessionStateCache } from './use-session-state-cache'

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn()
}))
vi.mock('@/store/session-control', () => ({ refreshSupportedSessionControlAfterTurn: vi.fn(async () => undefined) }))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

const storedId = 'slow-stored'

const history: SessionMessage[] = [
  { id: 1, role: 'user', content: 'hello', timestamp: 10 },
  { id: 2, role: 'assistant', content: 'hi there', timestamp: 11 }
] as SessionMessage[]

const resumed = (runtime: string) =>
  ({
    session_id: runtime,
    session_key: storedId,
    resumed: storedId,
    messages: [],
    messages_omitted: true,
    message_count: history.length,
    running: false,
    info: {}
  }) as SessionResumeResult

function mount(requestGateway: (method: string) => Promise<unknown>) {
  return renderHook(() => {
    const busyRef = useRef(false)

    const cache = useSessionStateCache({
      activeSessionId: null,
      selectedStoredSessionId: storedId,
      busyRef,
      setMessages,
      setBusy,
      setAwaitingResponse
    })

    return useSessionActions({
      ...cache,
      activeSessionId: null,
      selectedStoredSessionId: storedId,
      busyRef,
      creatingSessionRef: useRef(false),
      getRouteToken: () => 'slow',
      getRoutedStoredSessionId: () => storedId,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: storedId
    })
  })
}

beforeEach(() => {
  localStorage.clear()
  clearAllSessionStates()
  resetInFlightTurnJournalStateForTests()
  _resetSessionOwnerHintsForTests()
  $activeGatewayProfile.set('default')
  setActiveSessionId(null)
  setSelectedStoredSessionId(storedId)
  setSessions([])
  vi.mocked(getLatestSessionMessages).mockReset()
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: history })
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  setMessages([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  vi.restoreAllMocks()
})

// A slow-but-working gateway: every session.resume answers, just late. The
// stall re-attach must not throw the first valid answer away and then wait on
// its own request; whichever answers first binds, and the loser is ignored.
it('binds the first valid answer across a stall re-attach and ignores the later one', async () => {
  const answers: Array<(value: SessionResumeResult) => void> = []

  const hook = mount(method =>
    method === 'session.resume'
      ? new Promise<SessionResumeResult>(resolve => answers.push(resolve))
      : Promise.resolve({})
  )

  let first: Promise<unknown> = Promise.resolve()
  let reattach: Promise<unknown> = Promise.resolve()

  await act(async () => {
    first = hook.result.current.resumeSession(storedId, true)
    await vi.waitFor(() => expect(answers).toHaveLength(1))
    reattach = hook.result.current.resumeSession(storedId, true, undefined, { fresh: true, reattach: true })
    await vi.waitFor(() => expect(answers).toHaveLength(2))
  })

  await act(async () => {
    answers[0](resumed('runtime-slow-valid'))
    await reattach
    await first
  })

  expect($activeSessionId.get()).toBe('runtime-slow-valid')

  await act(async () => {
    answers[1](resumed('runtime-late'))
    await new Promise(resolve => setTimeout(resolve, 0))
  })

  expect($activeSessionId.get()).toBe('runtime-slow-valid')
  expect($resumeFailedSessionId.get()).toBeNull()
  expect($resumeReattachSessionId.get()).toBeNull()
})
