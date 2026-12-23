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

let route = 'slow'

function mount(requestGateway: (method: string) => Promise<unknown>) {
  vi.mocked(requestGatewayForProfile).mockImplementation((_profile, method) => requestGateway(method) as never)

  return renderHook(() => {
    const busyRef = useRef(false)
    const selected = useStore($selectedStoredSessionId)
    const activeSessionId = useStore($activeSessionId)

    const cache = useSessionStateCache({
      activeSessionId,
      selectedStoredSessionId: selected,
      busyRef,
      setMessages,
      setBusy,
      setAwaitingResponse
    })

    const actions = useSessionActions({
      ...cache,
      activeSessionId,
      selectedStoredSessionId: selected,
      busyRef,
      creatingSessionRef: useRef(false),
      getRouteToken: () => route,
      getRoutedStoredSessionId: () => storedId,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: storedId
    })

    return { ...actions, updateSessionState: cache.updateSessionState }
  })
}

beforeEach(() => {
  route = 'slow'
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

// Every order of "a page is read" and "a turn runs" on the bound chat. The fake server answers a read after 5 s with
// what was stored when the read STARTED, so a page can lack a turn that finished in between.
const row = (id: number, role: 'assistant' | 'user', content: string) =>
  ({ id, role, content, timestamp: Date.now() / 1000 }) as SessionMessage

const events = ['nothing else', 'session.activate failing', 'Settings opened and closed', 'a new id after compaction']

const interleavings = events.flatMap(event =>
  [2_500, 4_500, 6_000, 9_500, 11_000].flatMap(start =>
    [400, 4_000, 20_000].flatMap(length =>
      [true, false].flatMap(receipt => [1, 2].map(turns => ({ event, length, receipt, start, turns })))
    )
  )
)

it.each(interleavings)(
  'keeps every row once: $turns turn(s), the first from $start ms for $length ms, receipt $receipt, $event',
  async ({ event, length, receipt, start, turns }) => {
    vi.useFakeTimers()
    const key = event === 'a new id after compaction' ? 'child' : storedId
    const stored = [...history, ...newerRows]
    vi.mocked(getLatestSessionMessages).mockImplementation(() => {
      const page = { session_id: key, messages: [...stored] }

      return new Promise(resolve => setTimeout(() => resolve(page), 5_000))
    })
    setMessages(toChatMessages(history))
    const hook = mount(async method => {
      if (method === 'session.activate' && event === 'session.activate failing') {
        throw new Error('Request timed out: session.activate')
      }

      return resumed(false, key)
    })
    const setTurn = (busy: boolean, rows: (messages: ChatMessage[]) => ChatMessage[]) =>
      hook.result.current.updateSessionState('runtime-1', state => ({
        ...state,
        busy,
        turnLive: busy,
        turnStartedAt: busy ? Date.now() : null,
        messages: rows(state.messages)
      }))

    const at: Record<number, () => void> = {}

    // The second turn starts 100 ms after the first ends, as /goal does, with the same prompt.
    for (let turn = 0; turn < turns; turn += 1) {
      const id = 5 + turn * 10
      const begin = start + turn * (length + 100)
      const tool = { id: `call-${turn}`, type: 'function', function: { name: 'terminal', arguments: '{}' } }
      const call = { type: 'tool-call', toolCallId: tool.id, toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' }
      const local = (role: 'assistant' | 'user', text: string, stream: object): ChatMessage =>
        ({ id: `${role === 'user' ? 'user' : 'assistant-stream'}-${turn}`, role, parts: role === 'user' ? [{ type: 'text', text }] : [call, { type: 'text', text }], ...stream }) as ChatMessage

      at[begin] = () => {
        stored.push(row(id, 'user', 'continue'))
        setTurn(true, messages => [
          ...messages,
          local('user', 'continue', {}),
          local('assistant', `reply ${turn}`, { pending: true })
        ])
      }

      // The tool round is stored while the turn runs, the reply only when it ends.
      at[begin + 200] = () =>
        stored.push(
          { ...row(id + 1, 'assistant', ''), tool_calls: [tool] } as SessionMessage,
          { ...row(id + 2, 'user', 'ok'), role: 'tool', tool_call_id: tool.id, tool_name: 'terminal' } as SessionMessage
        )

      at[begin + (turn ? 20_000 : length)] = () => {
        stored.push(row(id + 3, 'assistant', `reply ${turn}`))
        const [prompt, reply] = receipt ? [{ rowId: id }, { rowId: id + 3, durableComplete: true }] : [{}, {}]
        setTurn(false, messages => [
          ...messages.slice(0, -2),
          local('user', 'continue', prompt),
          local('assistant', `reply ${turn}`, { pending: false, ...reply })
        ])
      }
    }

    if (event === 'Settings opened and closed') {
      const [opening, closing] = [at[3_000], at[30_000]]
      at[3_000] = () => ((route = '/settings'), opening?.())
      at[30_000] = () => ((route = 'slow'), closing?.())
    }

    const all = ['hello', 'hi there', 'missed prompt', 'missed reply']
    const counts = (rows: string[]) => rows.map((text, index) => `${text} #${rows.slice(0, index).filter(r => r === text).length}`)
    const seen = new Set<string>()
    act(() => void hook.result.current.resumeSession(storedId, true))

    for (let now = 0; now <= 90_000; now += 100) {
      await act(async () => {
        at[now]?.()
        await vi.advanceTimersByTimeAsync(100)
      })
      const shown = counts(texts())
      const sent = [0, 1].filter(turn => turn < turns && now >= start + turn * (length + 100)).length
      expect([...seen].filter(text => !shown.includes(text)), `rows lost at ${now}`).toEqual([])
      expect(shown.filter(text => text.startsWith('continue')), `prompts at ${now}`).toHaveLength(sent)
      expect(shown.filter(text => !text.endsWith('#0') && !text.startsWith('continue')), `twice at ${now}`).toEqual([])
      shown.forEach(text => seen.add(text))
    }

    const sentRows = Array.from({ length: turns }, (_, turn) => ['continue', `reply ${turn}`]).flat()
    expect(texts()).toEqual([...all, ...sentRows])
    expect($activeSessionId.get()).toBe('runtime-1')
    expect(vi.mocked(getLatestSessionMessages).mock.calls.length).toBeLessThanOrEqual(6)
  }
)

// A /goal follow-up starts right after the last reply and puts no prompt on screen. The history has to land while
// such turns keep running, beside a reply that stays one row.
it.each([
  { start: 3_000 },
  { start: 6_000 }
])('merges the history while /goal turns run back to back from $start ms', async ({ start }) => {
  vi.useFakeTimers()
  const stored = [...history, ...newerRows]
  vi.mocked(getLatestSessionMessages).mockImplementation(() => {
    const page = { session_id: storedId, messages: [...stored] }

    return new Promise(resolve => setTimeout(() => resolve(page), 5_000))
  })
  setMessages(toChatMessages(history))
  const hook = mount(async () => resumed(false))
  const length = 12_000
  const turns = 5
  const at: Record<number, () => void> = {}

  const reply = (turn: number, settled: object): ChatMessage => ({
    id: `assistant-stream-${turn}`,
    role: 'assistant',
    parts: [{ type: 'text', text: `reply ${turn}` }],
    pending: true,
    ...settled
  })

  for (let turn = 0; turn < turns; turn += 1) {
    const begin = start + turn * length

    at[begin] = () => {
      stored.push(row(10 + turn * 10, 'user', `goal prompt ${turn}`))
      hook.result.current.updateSessionState('runtime-1', state => ({
        ...state,
        busy: true,
        turnLive: true,
        turnStartedAt: Date.now(),
        // The previous reply settles in the same tick: the chat is never seen idle.
        messages: [
          ...state.messages.map(message =>
            message.id === `assistant-stream-${turn - 1}`
              ? reply(turn - 1, { durableComplete: true, pending: false, rowId: turn * 10 + 1 })
              : message
          ),
          reply(turn, {})
        ]
      }))
    }

    // Stored while it is still streaming here: a page must not bring a second copy of the running reply.
    at[begin + 200] = () => stored.push(row(turn * 10 + 11, 'assistant', `reply ${turn}`))
  }

  const seen = new Set<string>()
  act(() => void hook.result.current.resumeSession(storedId, true))

  for (let now = 0; now < start + turns * length - 200; now += 100) {
    await act(async () => {
      at[now]?.()
      await vi.advanceTimersByTimeAsync(100)
    })
    const shown = texts()
    expect(new Set(shown).size, `a row twice at ${now}: ${shown.join(' | ')}`).toBe(shown.length)
    expect([...seen].filter(text => !shown.includes(text)), `rows lost at ${now}`).toEqual([])
    shown.forEach(text => seen.add(text))
  }

  // Still running, so nothing but a merge beside the live turn can have brought the missed rows.
  const finished = texts().slice(4, -1)
  expect(texts().slice(0, 4)).toEqual(['hello', 'hi there', 'missed prompt', 'missed reply'])
  expect(texts().at(-1)).toBe('reply 4')
  expect(finished.filter(text => text.startsWith('reply'))).toEqual(['reply 0', 'reply 1', 'reply 2', 'reply 3'])
})

it('stops reading and leaves the other chat alone once another chat is selected', async () => {
  vi.useFakeTimers()
  const read = vi.mocked(getLatestSessionMessages)
  read.mockImplementation(id => {
    const messages = id === storedId ? [...history, ...newerRows] : [row(9, 'user', 'other chat')]

    return new Promise(resolve => setTimeout(() => resolve({ session_id: id, messages }), 5_000))
  })
  setMessages(toChatMessages(history))
  let answer = resumed(false)
  const hook = mount(async () => answer)

  await act(async () => {
    void hook.result.current.resumeSession(storedId, true)
    await vi.advanceTimersByTimeAsync(6_000)
    answer = { ...resumed(false, 'other'), session_id: 'runtime-2', message_count: 1 }
    route = 'other'
    void hook.result.current.resumeSession('other', true)
    await vi.advanceTimersByTimeAsync(60_000)
  })

  expect($activeSessionId.get()).toBe('runtime-2')
  expect(texts()).toEqual(['other chat'])
  expect(read.mock.calls.filter(([id]) => id === storedId)).toHaveLength(2)
})
