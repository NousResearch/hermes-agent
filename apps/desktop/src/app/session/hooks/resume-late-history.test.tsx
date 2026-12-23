import { useStore } from '@nanostores/react'
import { act, cleanup, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { getLatestSessionMessages } from '@/hermes'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { resetInFlightTurnJournalStateForTests } from '@/lib/inflight-turn-journal'
import type * as GatewayStore from '@/store/gateway'
import { requestGatewayForProfile } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $messages,
  $resumeFailedSessionId,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import { saveTranscriptTail } from '@/store/transcript-tail-cache'
import type { SessionMessage, SessionMessagesResponse, SessionResumeResult } from '@/types/hermes'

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

// A listed row is default-profile owned, so its session RPCs ride the profile socket; route those to the fake.
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForProfile: vi.fn()
}))

const storedId = 'slow-stored'

const history: SessionMessage[] = [
  { id: 1, role: 'user', content: 'hello', timestamp: 10 },
  { id: 2, role: 'assistant', content: 'hi there', timestamp: 11 }
] as SessionMessage[]

const resumed = (running: boolean, sessionKey = storedId) =>
  ({
    session_id: 'runtime-1',
    session_key: sessionKey,
    resumed: sessionKey,
    messages: [],
    messages_omitted: true,
    message_count: history.length,
    running,
    ...(running ? { inflight: { user: 'next', assistant: 'working on it', streaming: true } } : {}),
    info: {}
  }) as SessionResumeResult

function mount(requestGateway: (method: string) => Promise<unknown>) {
  vi.mocked(requestGatewayForProfile).mockImplementation((_profile, method) => requestGateway(method) as never)

  return renderHook(() => {
    const busyRef = useRef(false)
    const selected = useStore($selectedStoredSessionId)

    const cache = useSessionStateCache({
      activeSessionId: null,
      selectedStoredSessionId: selected,
      busyRef,
      setMessages,
      setBusy,
      setAwaitingResponse
    })

    return useSessionActions({
      ...cache,
      activeSessionId: null,
      selectedStoredSessionId: selected,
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
  vi.useRealTimers()
  cleanup()
  clearAllSessionStates()
  setMessages([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  vi.restoreAllMocks()
})

const texts = () => $messages.get().map(message => chatMessageText(message).trim())

const newerRows = [
  { id: 3, role: 'user', content: 'missed prompt', timestamp: 12 },
  { id: 4, role: 'assistant', content: 'missed reply', timestamp: 13 }
] as SessionMessage[]

// A saturated host: `session.resume` answers, the history page does not (yet).
// The chat has to leave "Reconnecting" on the resume's answer alone, keep every
// row it shows, and still pick up what it missed once a read lands.
it.each([
  { source: 'the chat already on screen', first: 'late', running: false },
  { source: 'the chat already on screen', first: 'late', running: true },
  { source: 'the chat already on screen', first: 'timeout', running: false },
  { source: 'the cached tail of a chat just opened', first: 'late', running: false }
])('binds $source while its history read is $first (turn running: $running)', async ({ source, first, running }) => {
  vi.useFakeTimers()
  const painted: ChatMessage[] = toChatMessages(history)
  let land: (page: SessionMessagesResponse) => void = () => undefined
  const read = vi.mocked(getLatestSessionMessages)
  const page = { session_id: storedId, messages: [...history, ...newerRows] }
  read.mockResolvedValue(page)

  if (first === 'timeout') {
    read.mockRejectedValueOnce(new Error('Timed out connecting to Hermes backend after 30000ms'))
  } else {
    read.mockReturnValueOnce(new Promise(resolve => (land = resolve)))
  }


  if (source.startsWith('the cached')) {
    setSessions([{ id: storedId, profile: 'default', message_count: 2, source: 'desktop' } as never])
    saveTranscriptTail(storedId, painted, 'default')
    setSelectedStoredSessionId(null)
  } else {
    setMessages(painted)
  }

  const hook = mount(async () => resumed(running))

  await act(async () => {
    void hook.result.current.resumeSession(storedId, true)
    await vi.advanceTimersByTimeAsync(2_500)
  })

  expect($activeSessionId.get()).toBe('runtime-1')
  expect($resumeFailedSessionId.get()).toBeNull()
  expect(texts().slice(0, 2)).toEqual(['hello', 'hi there'])
  expect(texts().filter(text => text === 'working on it')).toHaveLength(running ? 1 : 0)

  await act(async () => {
    land(page)
    await vi.advanceTimersByTimeAsync(10_000)
  })

  // The late read and one more behind the bind: what landed is merged, not fetched a third time.
  expect(read).toHaveBeenCalledTimes(2)
  expect(texts().slice(0, 4)).toEqual(['hello', 'hi there', 'missed prompt', 'missed reply'])
  expect(texts().filter(text => text === 'working on it')).toHaveLength(running ? 1 : 0)
  expect($activeSessionId.get()).toBe('runtime-1')
})

// Compaction gave the chat a new id, so its refresh cannot take the warm path and resumes cold. That resume
// has to use the page that landed: reading again, late again, would detach and re-attach the chat for ever.
it('settles after one refresh when the resumed chat continues under a new id', async () => {
  vi.useFakeTimers()
  const page = { session_id: 'child', messages: [...history, ...newerRows] }
  const read = vi.mocked(getLatestSessionMessages)
  read.mockImplementation(() => new Promise(resolve => setTimeout(() => resolve(page), 5_000)))
  const gateway = vi.fn(async () => resumed(false, 'child'))
  setMessages(toChatMessages(history))
  const hook = mount(gateway)

  await act(async () => {
    void hook.result.current.resumeSession(storedId, true)
    await vi.advanceTimersByTimeAsync(120_000)
  })

  expect(read.mock.calls.length).toBeLessThanOrEqual(3)
  expect($activeSessionId.get()).toBe('runtime-1')
  expect(texts()).toEqual(['hello', 'hi there', 'missed prompt', 'missed reply'])
})
