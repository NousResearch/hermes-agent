import { GatewayTransportError } from '@hermes/shared'
import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import { StrictMode, useEffect, useRef } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { getLatestSessionMessages } from '@/hermes'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { resetInFlightTurnJournalStateForTests } from '@/lib/inflight-turn-journal'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $awaitingResponse,
  $busy,
  $messages,
  $turnStartedAt,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessions,
  setTurnStartedAt
} from '@/store/session'
import { $sessionMutationsInFlight } from '@/store/session-removal'
import { $sessionStates, clearAllSessionStates } from '@/store/session-states'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { handleMessageStreamEvent } from './use-message-stream/gateway-event/message-stream'
import type { GatewayEventContext } from './use-message-stream/gateway-event/types'
import { useSessionActions } from './use-session-actions'
import { useSessionStateCache } from './use-session-state-cache'

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn()
}))
// A watch window skips the REST prefetch and takes the resume's own snapshot.
const windowKind = vi.hoisted(() => ({ watch: false }))

vi.mock('@/store/windows', async original => ({
  ...(await original<Record<string, unknown>>()),
  isWatchWindow: () => windowKind.watch
}))
vi.mock('@/store/session-control', () => ({ refreshSupportedSessionControlAfterTurn: vi.fn(async () => undefined) }))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

// The socket dropped while the answer after a tool streamed. The reconnect
// re-resumes cold: its REST page is read before `session.resume` rebinds the
// socket, the turn commits in between, and the tail and message.complete go to
// the dropped socket. Only the idle resume answer says the reply is durable.
const storedId = 'drop-stored'
const runtimeId = 'drop-runtime'

const call = { id: 'call-d', type: 'function', function: { name: 'terminal', arguments: '{}' } }

const beforeCommit: SessionMessage[] = [
  { id: 1, role: 'user', content: 'U1 warm up', timestamp: 10 },
  { id: 2, role: 'assistant', content: 'A1 first answer', timestamp: 11 },
  { id: 3, role: 'user', content: 'U2 across a drop', timestamp: 20 },
  { id: 4, role: 'assistant', content: 'A2i narrating', tool_calls: [call], timestamp: 21 },
  { id: 5, role: 'tool', content: 'core-d', tool_call_id: 'call-d', timestamp: 22 }
] as SessionMessage[]

const committed: SessionMessage[] = [
  ...beforeCommit,
  { id: 6, role: 'assistant', content: 'A2 answer across the drop', timestamp: 23 }
]

const streamingView: ChatMessage[] = [
  ...toChatMessages(beforeCommit.slice(0, 3)),
  {
    id: 'assistant-stream-d',
    role: 'assistant',
    parts: [
      { type: 'text', text: 'A2i narrating' },
      { type: 'tool-call', toolCallId: 'call-d', toolName: 'terminal', result: 'core-d' },
      { type: 'text', text: 'A2 ' }
    ],
    pending: true
  } as ChatMessage
]

const resumedIdle = {
  session_id: runtimeId,
  session_key: storedId,
  resumed: storedId,
  messages: [],
  messages_omitted: true,
  message_count: committed.length,
  running: false,
  info: {}
} as SessionResumeResult

// `beforeResumeAnswers` runs while `session.resume` is in flight, with the
// hook's own view binding (null for the whole of a cold resume).
// `resumeOnMount` resumes once from a mount effect, as use-route-resume does
// when the gateway is already open.
function mount(beforeResumeAnswers?: (activeSessionIdRef: { current: null | string }) => void, resumeOnMount = false) {
  let viewBinding: { current: null | string } = { current: null }
  const getRouteToken = vi.fn(() => 'drop')
  let cache!: ReturnType<typeof useSessionStateCache>
  let resumePending = resumeOnMount

  const requestGateway = vi.fn(async (method: string) => {
    if (method !== 'session.resume') {
      return {}
    }

    beforeResumeAnswers?.(viewBinding)

    return resumedIdle
  })

  const hook = renderHook(() => {
    const busyRef = useRef(false)
    useRef(new QueryClient())

    cache = useSessionStateCache({
      activeSessionId: null,
      selectedStoredSessionId: storedId,
      busyRef,
      setMessages,
      setBusy,
      setAwaitingResponse
    })

    viewBinding = cache.activeSessionIdRef

    const actions = useSessionActions({
      ...cache,
      activeSessionId: null,
      selectedStoredSessionId: storedId,
      busyRef,
      creatingSessionRef: useRef(false),
      getRouteToken,
      getRoutedStoredSessionId: () => storedId,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: storedId
    })

    useEffect(() => {
      if (resumePending) {
        resumePending = false
        void actions.resumeSession(storedId, true)
      }
    }, [actions])

    return actions
  }, { wrapper: StrictMode })

  return { ...hook, cache, getRouteToken, requestGateway }
}

// The turn's message.complete as the new socket's event pump hands it over,
// read against the view binding the hook really has at that moment.
function completeOnNewSocket(activeSessionIdRef: { current: null | string }): void {
  handleMessageStreamEvent({
    deps: {
      activeGatewayProfile: 'default',
      activeSessionIdRef,
      appendAssistantDelta: vi.fn(),
      appendReasoningDelta: vi.fn(),
      compactedTurnRef: { current: new Set() },
      completeAssistantMessage: vi.fn(),
      failAssistantMessage: vi.fn(),
      finalizeInterimAssistantMessage: vi.fn(),
      flushQueuedDeltas: vi.fn(),
      dropQueuedDeltas: vi.fn(),
      hydrateFromStoredSession: vi.fn(async () => undefined),
      lastCwdInfoSessionRef: { current: null },
      nativeSubagentSessionsRef: { current: new Set() },
      queryClient: {} as GatewayEventContext['deps']['queryClient'],
      refreshHermesConfig: vi.fn(async () => undefined),
      scheduleSessionsRefresh: vi.fn(),
      sessionInterrupted: vi.fn(() => false),
      sessionStateByRuntimeIdRef: { current: new Map() },
      updateSessionState: vi.fn(),
      upsertToolCall: vi.fn()
    },
    event: { type: 'message.complete' },
    explicitSid: runtimeId,
    fromActiveSource: () => true,
    isActiveEvent: false,
    occurredAt: Date.now() / 1000,
    payload: { text: 'A2 answer across the drop', status: 'complete' },
    scheduleConfigRefresh: vi.fn(),
    sessionId: runtimeId
  })
}

const answers = (messages: ChatMessage[]) =>
  messages.filter(message => message.role === 'assistant').map(message => chatMessageText(message).replace(/\s+/g, ''))

beforeEach(() => {
  localStorage.clear()
  clearAllSessionStates()
  resetInFlightTurnJournalStateForTests()
  _resetSessionOwnerHintsForTests()
  $activeGatewayProfile.set('default')
  setActiveSessionId(null)
  setSelectedStoredSessionId(storedId)
  setMessages(streamingView)
  setSessions([
    {
      id: storedId,
      title: storedId,
      source: 'desktop',
      message_count: beforeCommit.length,
      tool_call_count: 1,
      is_active: true,
      started_at: 1,
      last_active: 1,
      ended_at: null,
      model: null,
      preview: null,
      input_tokens: 0,
      output_tokens: 0
    }
  ])
  vi.mocked(getLatestSessionMessages).mockReset()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  clearAllSessionStates()
  $sessionMutationsInFlight.set(new Set())
  resetInFlightTurnJournalStateForTests()
  localStorage.clear()
  setSessions([])
  setMessages([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  vi.restoreAllMocks()
})

it('shows the committed reply when the turn finishes between the reconnect page read and the resume', async () => {
  vi.mocked(getLatestSessionMessages)
    .mockResolvedValueOnce({ session_id: storedId, messages: beforeCommit })
    .mockResolvedValue({ session_id: storedId, messages: committed })

  const hook = mount()

  await act(async () => {
    await hook.result.current.resumeSession(storedId, true)
  })

  expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
})

// The complete reaches the NEW socket this time, while the cold resume has the
// view unbound: it settles the runtime but never paints. The view still holds
// the first chunk, so the re-read page must win, not that stale view.
it('shows the whole reply when its message.complete lands while the cold resume has the view unbound', async () => {
  vi.mocked(getLatestSessionMessages)
    .mockResolvedValueOnce({ session_id: storedId, messages: beforeCommit })
    .mockResolvedValue({ session_id: storedId, messages: committed })

  const hook = mount(viewBinding => {
    expect(viewBinding.current).toBeNull()
    completeOnNewSocket(viewBinding)
  })

  await act(async () => {
    await hook.result.current.resumeSession(storedId, true)
  })

  expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
})

it('shows the whole reply in a watch window when its message.complete lands while the view is unbound', async () => {
  windowKind.watch = true
  Object.assign(resumedIdle, { messages: committed, messages_omitted: false })

  try {
    const hook = mount(viewBinding => {
      expect(viewBinding.current).toBeNull()
      completeOnNewSocket(viewBinding)
    })

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true)
    })

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
  } finally {
    windowKind.watch = false
    Object.assign(resumedIdle, { messages: [], messages_omitted: true })
  }
})

// The resume leaves the oldest compacted rows out past its byte budget and flags the first
// row it kept; only the paged history can reach the rest (#175033).
it.each([
  ['reads the paged history', false, ['U1 warm up', 'U2 across a drop']],
  ['keeps the cut snapshot when that read fails', true, ['U2 across a drop']]
] as const)('a watch window whose snapshot lost its oldest rows %s', async (_label, restFails, prompts) => {
  const [first, ...rest] = committed.slice(2)
  windowKind.watch = true
  Object.assign(resumedIdle, { messages: [{ ...first, archived_truncated: true }, ...rest], messages_omitted: false })
  setMessages([])
  const read = vi.mocked(getLatestSessionMessages)
  restFails
    ? read.mockRejectedValue(new Error('rest unavailable'))
    : read.mockResolvedValue({ session_id: storedId, messages: committed })

  try {
    const hook = mount()

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true)
    })

    const shown = $messages.get()
    expect(shown.filter(message => message.role === 'user').map(chatMessageText)).toEqual(prompts)
    expect(answers(shown).at(-1)).toBe('A2inarratingA2answeracrossthedrop')
  } finally {
    windowKind.watch = false
    Object.assign(resumedIdle, { messages: [], messages_omitted: true })
  }
})

// The gateway attaches the viewer before its awaited reads, so a settle can land
// while `session.resume` is still out. Its stale `running: true` snapshot must not
// resurrect the finished chat (Greptile on #174420).
it('keeps a finished chat idle when message.complete lands while session.resume is in flight', async () => {
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: committed })
  resumedIdle.running = true

  try {
    const hook = mount(viewBinding => {
      expect(viewBinding.current).toBeNull()
      completeOnNewSocket(viewBinding)
    })

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true)
    })

    expect($busy.get()).toBe(false)
    expect($sessionStates.get()[runtimeId]).toMatchObject({ busy: false })
  } finally {
    resumedIdle.running = false
  }
})

// Same window, idle `session.info` instead: an identified idle answer settles the
// turn even though the resume has not bound the view yet.
it('keeps a finished chat idle when idle session.info lands while session.resume is in flight', async () => {
  const { renderMessageStream } = await import('./use-message-stream/test-harness')
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: committed })
  resumedIdle.running = true

  const stream = renderMessageStream(null, {
    states: new Map([[runtimeId, { busy: true, messages: streamingView, storedSessionId: storedId } as never]])
  })

  try {
    const hook = mount(viewBinding => {
      expect(viewBinding.current).toBeNull()
      act(() => {
        stream.handleEvent({
          payload: { execution_generation: 2, running: false, stored_session_id: storedId },
          session_id: runtimeId,
          type: 'session.info'
        })
      })
    })

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true)
    })

    expect($busy.get()).toBe(false)
    expect($sessionStates.get()[runtimeId]).toMatchObject({ busy: false })
  } finally {
    resumedIdle.running = false
    cleanup()
  }
})

it('reads the page once when the resume still reports the turn running', async () => {
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: beforeCommit })
  resumedIdle.running = true

  try {
    const hook = mount()

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true)
    })

    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)
  } finally {
    resumedIdle.running = false
  }
})

// The authority pushes the missed tail and message.complete before it answers
// the resume, and that answer still says running with the committed row in its
// snapshot. The page read before the commit must not win over it.
it('paints the resume snapshot over an older prefetch page while the turn still reports running', async () => {
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: beforeCommit })
  Object.assign(resumedIdle, { running: true, messages: committed, messages_omitted: false })

  try {
    const hook = mount()

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true)
    })

    expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
  } finally {
    Object.assign(resumedIdle, { running: false, messages: [], messages_omitted: true })
  }
})

it('finishes a resume that started before StrictMode replayed the mount effects', async () => {
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: committed })
  const { requestGateway } = mount(undefined, true)

  await vi.waitFor(() => expect(requestGateway).toHaveBeenCalledWith('session.resume', expect.any(Object)))
  await vi.waitFor(() =>
    expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
  )
})

async function mountRunningChat(id = storedId) {
  const hook = mount()
  const idle = { ...resumedIdle, session_id: id }
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: beforeCommit })
  hook.requestGateway.mockResolvedValueOnce({ ...idle, running: true })
  await act(() => hook.result.current.resumeSession(storedId, true))
  expect($busy.get()).toBe(true)

  hook.requestGateway.mockClear().mockResolvedValue(idle)
  return hook
}

it.each(['success', 'session not found'])('handles activation after a binding reset (%s)', async outcome => {
  const { result, requestGateway, cache } = await mountRunningChat(runtimeId)
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: committed })
  requestGateway.mockImplementationOnce(async () => {
    cache.runtimeIdByStoredSessionIdRef.current.delete(storedId)
    if (outcome === 'session not found') { throw new Error(outcome) }
    return resumedIdle
  })

  await act(() => result.current.resumeSession(storedId, true))
  expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
  expect($busy.get()).toBe(false)
  expect(requestGateway.mock.calls.map(([method]) => method)).toEqual(
    outcome === 'success' ? ['session.activate'] : ['session.activate', 'session.resume']
  )
})

it.each([
  { outcome: 'recovered', attempts: 2 },
  { outcome: 'turn started during backoff', attempts: 2 },
  { outcome: 'live reply', attempts: 2 },
  { outcome: 'caught up before the timeout', attempts: 2 },
  { outcome: 'newer resume', attempts: 2 },
  { outcome: 'socket closed', attempts: 1 },
  { outcome: 'opened from another chat', attempts: 1 },
  { outcome: 'removed during backoff', attempts: 1 },
  { outcome: 'changed chats', attempts: 1 },
  { outcome: 'unmounted', attempts: 1 }
])('retries a timed-out chat attachment at most once ($outcome)', async ({ outcome, attempts }) => {
  const { result, requestGateway, getRouteToken, unmount, cache } = await mountRunningChat()
  vi.useFakeTimers()
  const timeout = new GatewayTransportError('no_reply', 'No activation response')
  const caughtUp = outcome === 'caught up before the timeout'
  requestGateway.mockImplementationOnce(async () => {
    if (caughtUp) { await new Promise(resolve => setTimeout(resolve, 30_000)) }
    throw outcome === 'socket closed' ? new GatewayTransportError('disconnected', 'Socket closed') : timeout
  })
  if (outcome === 'opened from another chat') { cache.selectedStoredSessionIdRef.current = 'another-chat' }
  if (outcome === 'live reply' || caughtUp) { requestGateway.mockRejectedValueOnce(timeout) }

  await act(async () => {
    const reconnect = result.current.resumeSession(storedId, true)
    await vi.advanceTimersByTimeAsync(500)
    expect(requestGateway).toHaveBeenCalledTimes(1)
    expect(requestGateway).toHaveBeenCalledWith('session.activate', expect.any(Object))

    vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: committed })
    if (outcome === 'turn started during backoff') {
      cache.updateSessionState(storedId, state => ({ ...state, turnStartedAt: Date.now() }), storedId)
    }
    if (outcome === 'live reply' || caughtUp) {
      cache.updateSessionState(storedId, state => ({
        ...state, messages: toChatMessages(committed), busy: false, awaitingResponse: false,
        turnLive: false, turnStartedAt: null, streamId: null
      }), storedId)
    }
    if (outcome === 'newer resume') { await result.current.resumeSession(storedId, true) }
    if (outcome === 'removed during backoff') { $sessionMutationsInFlight.set(new Set([storedId])) }
    if (outcome === 'changed chats') { getRouteToken.mockReturnValue('another-chat') }
    if (outcome === 'unmounted') { unmount() }
    await vi.advanceTimersByTimeAsync(40_000)
    await reconnect
  })

  if (attempts === 2) {
    expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
    expect($busy.get()).toBe(false)
    expect($awaitingResponse.get()).toBe(false)
    expect($turnStartedAt.get()).toBeNull()
  }

  expect(requestGateway.mock.calls.map(([method]) => method)).toEqual(Array(attempts).fill('session.activate'))
})

// #159809: mid-turn WS drop (code 1005) while a mounted session view holds stale
// pre-disconnect busy state; the turn completes server-side while detached,
// keeping the same parked runtime id. Both cold `session.resume` and warm
// `session.activate` returning `running: false` must clear busy/timer and show
// the committed final reply (while still preserving a new turn started mid-RPC).
it.each(['warm', 'cold'] as const)(
  'clears stale pre-drop running state and timer on %s reconnect resume when server reports running:false (#159809)',
  async mode => {
    vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: committed })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'session.activate' || method === 'session.resume') {
        return {
          ...resumedIdle,
          info: { running: false },
          running: false
        }
      }

      return {}
    })

    let cacheRef!: ReturnType<typeof useSessionStateCache>

    const hook = renderHook(() => {
      const busyRef = useRef(true)
      useRef(new QueryClient())

      const cache = useSessionStateCache({
        activeSessionId: mode === 'warm' ? runtimeId : null,
        selectedStoredSessionId: storedId,
        busyRef,
        setMessages,
        setBusy,
        setAwaitingResponse
      })

      cacheRef = cache

      return useSessionActions({
        ...cache,
        activeSessionId: mode === 'warm' ? runtimeId : null,
        selectedStoredSessionId: storedId,
        busyRef,
        creatingSessionRef: useRef(false),
        getRouteToken: () => 'drop',
        getRoutedStoredSessionId: () => storedId,
        navigate: vi.fn(),
        requestGateway: requestGateway as never,
        routedSessionId: storedId
      })
    })

    // Seed the stale pre-disconnect mid-turn state (busy:true, turnStartedAt:10_000, turnLive:true).
    act(() => {
      setBusy(true)
      setAwaitingResponse(true)
      setTurnStartedAt(10_000)

      if (mode === 'warm') {
        setActiveSessionId(runtimeId)
        cacheRef.activeSessionIdRef.current = runtimeId
        cacheRef.runtimeIdByStoredSessionIdRef.current.set(storedId, runtimeId)
      }

      cacheRef.updateSessionState(
        runtimeId,
        state => ({
          ...state,
          awaitingResponse: true,
          busy: true,
          messages: streamingView,
          streamId: 'assistant-stream-d',
          turnLive: true,
          turnStartedAt: 10_000
        }),
        storedId
      )

      if (mode === 'cold') {
        // Mirror invalidateRuntimeBindings() on reconnect while stale runtime state stays cached.
        cacheRef.runtimeIdByStoredSessionIdRef.current.delete(storedId)
      }
    })

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true)
    })

    expect(requestGateway).toHaveBeenCalledWith(
      mode === 'warm' ? 'session.activate' : 'session.resume',
      expect.any(Object)
    )
    expect($busy.get()).toBe(false)
    expect($awaitingResponse.get()).toBe(false)
    expect($turnStartedAt.get()).toBeNull()
    expect($sessionStates.get()[runtimeId]).toMatchObject({
      awaitingResponse: false,
      busy: false,
      turnLive: false,
      turnStartedAt: null
    })
    expect(answers($messages.get())).toEqual(['A1firstanswer', 'A2inarratingA2answeracrossthedrop'])
  }
)

it('keeps a replay gap idle when message.complete lands during the post-attach read', async () => {
  resumedIdle.running = true
  try {
    vi.mocked(getLatestSessionMessages).mockImplementationOnce(async () => {
      completeOnNewSocket({ current: null })

      return { session_id: storedId, messages: committed }
    })
    const hook = mount()

    await act(async () => {
      await hook.result.current.resumeSession(storedId, true, undefined, { authoritativeSnapshot: true })
    })

    expect(answers($messages.get())).toContain('A2inarratingA2answeracrossthedrop')
    expect($sessionStates.get()[runtimeId]).toMatchObject({ busy: false, turnLive: false, awaitingResponse: false })
  } finally {
    resumedIdle.running = false
  }
})

it('recovers a canonical replay gap with omit_messages: true and a post-barrier REST tail page', async () => {
  const order: string[] = []
  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method !== 'session.resume') {
      return {}
    }

    order.push('resume')
    expect(params).toMatchObject({
      defer_history: true,
      omit_messages: true,
      session_id: storedId
    })

    return resumedIdle
  })

  vi.mocked(getLatestSessionMessages).mockImplementationOnce(async () => {
    order.push('rest')

    return {
      messages: committed,
      session_id: storedId,
      total: committed.length
    } as never
  })

  setMessages(streamingView)
  setSessions([{ id: storedId, message_count: committed.length }] as never)

  const hook = renderHook(() => {
    const busyRef = useRef(false)
    useRef(new QueryClient())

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
      getRouteToken: () => 'drop',
      getRoutedStoredSessionId: () => storedId,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: storedId
    })
  })

  await act(async () => {
    await hook.result.current.resumeSession(storedId, true, undefined, { authoritativeSnapshot: true })
  })

  expect(order).toEqual(['resume', 'rest'])
  expect(JSON.stringify($messages.get())).toContain('A2 answer across the drop')
})

it('preserves concurrent view updates and keeps the in-flight journal unread when replay-gap REST fails', async () => {
  const optimistic: ChatMessage = {
    id: 'user-during-gap',
    parts: [{ type: 'text', text: 'sent while reattaching' }],
    pending: true,
    role: 'user'
  }
  let resolveRest!: (value: { messages: SessionMessage[]; session_id: string; total: number }) => void
  const restPromise = new Promise<{ messages: SessionMessage[]; session_id: string; total: number }>(
    resolve => (resolveRest = resolve)
  )

  const requestGateway = vi.fn(async (method: string) => (method === 'session.resume' ? resumedIdle : {}))
  vi.mocked(getLatestSessionMessages).mockReturnValueOnce(restPromise as never)

  setMessages(streamingView)
  setSessions([{ id: storedId, message_count: committed.length }] as never)

  const hook = renderHook(() => {
    const busyRef = useRef(false)
    useRef(new QueryClient())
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
      getRouteToken: () => 'drop',
      getRoutedStoredSessionId: () => storedId,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: storedId
    })
  })

  const resumePromise = hook.result.current.resumeSession(storedId, true, undefined, { authoritativeSnapshot: true })
  await vi.waitFor(() => expect(getLatestSessionMessages).toHaveBeenCalledTimes(1))

  // A view-side message lands while the post-barrier REST read is in flight.
  act(() => {
    setMessages([...$messages.get(), optimistic])
  })
  resolveRest({ messages: committed, session_id: storedId, total: committed.length })
  await act(async () => {
    await resumePromise
  })

  expect(JSON.stringify($messages.get())).toContain('A2 answer across the drop')
  expect($messages.get()).toContainEqual(optimistic)

  // When post-barrier REST fails, reread marks owner.replyUnread so finished journals are not wiped.
  const { rereadPageAfterResumeBarrier } = await import('./use-session-actions/resume-barrier-reread')
  vi.mocked(getLatestSessionMessages).mockRejectedValueOnce(new Error('rest unavailable'))
  const failed = await rereadPageAfterResumeBarrier(
    { messages: [], pending: [{ admission_id: 'a1', status: 'settled' }] as never, running: false },
    null,
    storedId,
    undefined,
    { authoritativeSnapshot: true, previousMessages: () => streamingView }
  )

  expect(failed.page).toBeNull()
  expect(failed.owner?.replyUnread).toBe(true)
})

it('retains painted history across replay gaps larger than five REST pages', async () => {
  const { extendRefreshPageToOverlap } = await import('@/app/chat/transcript-backfill-overlap')
  const row = (id: number): ChatMessage => ({
    id: `${id}-assistant`,
    parts: [{ type: 'text', text: `row ${id}` }],
    role: 'assistant',
    rowId: id
  })
  const painted = Array.from({ length: 10 }, (_, idx) => row(idx + 1))
  const newest = Array.from({ length: 120 }, (_, idx) => row(491 + idx))
  const olderPages = [
    Array.from({ length: 120 }, (_, idx) => row(371 + idx)),
    Array.from({ length: 120 }, (_, idx) => row(251 + idx)),
    Array.from({ length: 120 }, (_, idx) => row(131 + idx)),
    Array.from({ length: 120 }, (_, idx) => row(11 + idx)),
    Array.from({ length: 10 }, (_, idx) => row(1 + idx))
  ]

  let cappedIdx = 0
  const capped = await extendRefreshPageToOverlap(newest, painted, async () => olderPages[cappedIdx++] ?? [])
  expect(capped).toHaveLength(120)

  let gapIdx = 0
  const extended = await extendRefreshPageToOverlap(newest, painted, async () => olderPages[gapIdx++] ?? [], {
    maxPages: Number.POSITIVE_INFINITY
  })
  expect(extended).toHaveLength(610)
  expect(extended[0].rowId).toBe(1)
  expect(extended.at(-1)?.rowId).toBe(610)
})

it('keeps a replay gap idle when error or idle session.info ends the turn during REST', async () => {
  const { captureSettleWatermark, noteTurnSettled, settledRunning, turnSettledSince, turnSettledSinceAnyView } = await import(
    './use-session-actions/settled-turns'
  )
  const { renderMessageStream } = await import('./use-message-stream/test-harness')

  // Preserves prior paintedAt when an off-screen settle (error / idle session.info) lands later.
  // Preserves prior paintedAt AND active fence even after 64+ unrelated background idle settles.
  noteTurnSettled('rt-fence', true, 1000)
  const resumeWatermark = captureSettleWatermark()
  expect(turnSettledSinceAnyView('rt-fence', resumeWatermark)).toBe(false)
  // An off-screen settle (error / idle session.info) still counts for a resume
  // whose viewer is not bound yet.
  noteTurnSettled('rt-fence', false)
  for (let i = 0; i < 70; i += 1) {
    noteTurnSettled(`bg-session-${i}`, false)
  }
  expect(turnSettledSinceAnyView('rt-fence', resumeWatermark)).toBe(true)
  expect(turnSettledSince('rt-fence', 1000)).toBe(true)
  const completedDuringResume = () => turnSettledSinceAnyView('rt-fence', resumeWatermark)
  expect(settledRunning(completedDuringResume, false, true)).toBe(false)
  expect(settledRunning(completedDuringResume, true, true)).toBe(true)

  // Real `error` event and identified idle `session.info` (carrying execution_generation) advance the fence;
  // an unidentified legacy idle `session.info` (no execution_generation) must not override resumed running: true.
  for (const scenario of [
    { expectedBusy: false, initial: { awaitingResponse: true, busy: true, turnLive: true }, terminal: { type: 'error' as const, payload: { message: 'provider timeout' } } },
    { expectedBusy: false, initial: { awaitingResponse: true, busy: true, turnLive: true }, terminal: { type: 'session.info' as const, payload: { execution_generation: 2, running: false, stored_session_id: storedId } } },
    { expectedBusy: false, initial: { awaitingResponse: false, busy: false, turnLive: false }, terminal: { type: 'session.info' as const, payload: { execution_generation: 2, running: false, stored_session_id: storedId } } },
    { expectedBusy: true, initial: { awaitingResponse: false, busy: false, turnLive: false }, terminal: { type: 'session.info' as const, payload: { running: false, stored_session_id: storedId } } }
  ]) {
    const stream = renderMessageStream(null, {
      states: new Map([
        [
          runtimeId,
          {
            ...scenario.initial,
            messages: streamingView,
            storedSessionId: storedId
          } as never
        ]
      ])
    })
    resumedIdle.running = true
    try {
      vi.mocked(getLatestSessionMessages).mockImplementationOnce(async () => {
        act(() => {
          stream.handleEvent({ session_id: runtimeId, ...scenario.terminal })
        })

        return { session_id: storedId, messages: committed }
      })
      const hook = mount()

      await act(async () => {
        await hook.result.current.resumeSession(storedId, true, undefined, { authoritativeSnapshot: true })
      })

      expect($sessionStates.get()[runtimeId]).toMatchObject({ busy: scenario.expectedBusy })
    } finally {
      resumedIdle.running = false
      cleanup()
    }
  }
})

it('propagates older-page overlap read failures during replay-gap recovery instead of dropping painted history', async () => {
  const { extendRefreshPageToOverlap } = await import('@/app/chat/transcript-backfill-overlap')
  const painted: ChatMessage[] = [{ id: '1-user', parts: [{ type: 'text', text: 'first' }], role: 'user', rowId: 1 }]
  const newest: ChatMessage[] = [{ id: '200-assistant', parts: [{ type: 'text', text: 'latest' }], role: 'assistant', rowId: 200 }]

  await expect(
    extendRefreshPageToOverlap(
      newest,
      painted,
      async () => {
        throw new Error('older page network error')
      },
      { maxPages: Number.POSITIVE_INFINITY, propagateError: true }
    )
  ).rejects.toThrow('older page network error')
})
