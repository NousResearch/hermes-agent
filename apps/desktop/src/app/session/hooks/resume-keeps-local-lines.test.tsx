import { act, cleanup, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { getLatestSessionMessages } from '@/hermes'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import {
  $messages,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { useSessionActions } from './use-session-actions'
import { useSessionStateCache } from './use-session-state-cache'

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn()
}))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

const row = (id: number, role: string, content: string) => ({ content, id, role, timestamp: id }) as SessionMessage

const CHAT = [row(1, 'user', 'first'), row(2, 'assistant', 'one'), row(3, 'user', 'second'), row(4, 'assistant', 'two')]

const stored: Record<string, SessionMessage[]> = {
  chat: CHAT,
  other: [row(9, 'user', 'elsewhere'), row(10, 'assistant', 'there')]
}

const line = (id: string, text: string): ChatMessage => ({ id, parts: [{ text, type: 'text' }], role: 'system' })

// What the window drew itself: a command answer after the first turn, a review line at the end.
const USAGE = 'slash:/usage\nTokens: 42'
const REVIEW = 'review:Memory updated'
const kept = ['first', 'one', USAGE, 'second', 'two', REVIEW]

function mount() {
  const requestGateway = async (_method: string, params?: Record<string, unknown>) => {
    const id = String(params?.session_id).replace('run-', '')

    return {
      info: {},
      message_count: stored[id]?.length,
      messages: [],
      messages_omitted: true,
      resumed: id,
      running: false,
      session_id: `run-${id}`,
      session_key: id
    } as unknown as SessionResumeResult
  }

  return renderHook(() => {
    const busyRef = useRef(false)

    const cache = useSessionStateCache({
      activeSessionId: null,
      busyRef,
      selectedStoredSessionId: null,
      setAwaitingResponse,
      setBusy,
      setMessages
    })

    const actions = useSessionActions({
      ...cache,
      activeSessionId: null,
      busyRef,
      creatingSessionRef: useRef(false),
      getRouteToken: () => 'lines',
      getRoutedStoredSessionId: () => null,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: null,
      selectedStoredSessionId: null
    })

    return { ...actions, cache }
  }).result
}

const texts = () => $messages.get().map(message => chatMessageText(message))

async function openWithLines() {
  const result = mount()
  await act(() => result.current.resumeSession('chat'))
  act(() => {
    const next = result.current.cache.updateSessionState('run-chat', state => {
      const at = state.messages.findIndex(message => chatMessageText(message) === 'second')

      return {
        ...state,
        messages: [
          ...state.messages.slice(0, at),
          line('system-1', USAGE),
          ...state.messages.slice(at),
          line('review-1', REVIEW)
        ]
      }
    })
    setMessages(next.messages)
  })
  expect(texts()).toEqual(kept)

  return result
}

beforeEach(() => {
  stored.chat = [...CHAT]
  setSessions(['chat', 'other'].map(id => makeSessionInfo({ id, message_count: stored[id].length })))
  vi.mocked(getLatestSessionMessages).mockImplementation(
    async id => ({ messages: stored[id], session_id: id }) as Awaited<ReturnType<typeof getLatestSessionMessages>>
  )
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  setMessages([])
  setSessions([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
})

it('keeps command output and review lines where they were after a chat switch', async () => {
  const result = await openWithLines()

  await act(() => result.current.resumeSession('other'))
  expect(texts()).toEqual(['elsewhere', 'there'])

  await act(() => result.current.resumeSession('chat'))
  expect(texts()).toEqual(kept)
})

it('keeps them when a reconnect opens the chat again', async () => {
  const result = await openWithLines()

  // The restarted backend minted new runtimes, so the reconnect resumes the open chat from the start.
  result.current.cache.runtimeIdByStoredSessionIdRef.current.clear()
  result.current.cache.sessionStateByRuntimeIdRef.current.clear()

  await act(() => result.current.resumeSession('chat'))
  expect(texts()).toEqual(kept)
})

// While this window was elsewhere, another one worked in the chat. USAGE follows the first turn, REVIEW the second.
it.each([
  ['continued', [...CHAT, row(5, 'user', 'third'), row(6, 'assistant', 'three')], [...kept, 'third', 'three']],
  ['undid the last turn', CHAT.slice(0, 2), ['first', 'one', USAGE]],
  [
    'edited the last prompt',
    [...CHAT.slice(0, 2), row(5, 'user', 'more'), row(6, 'assistant', 'two')],
    ['first', 'one', USAGE, 'more', 'two']
  ],
  [
    'retried the last turn',
    [...CHAT.slice(0, 3), row(6, 'assistant', 'another two')],
    ['first', 'one', USAGE, 'second', 'another two']
  ],
  ['compacted it', [row(7, 'user', 'Summary of the chat'), row(8, 'assistant', 'ok')], ['Summary of the chat', 'ok']]
])('keeps each line at its turn or drops it when another window %s', async (_what, history, expected) => {
  const result = await openWithLines()
  await act(() => result.current.resumeSession('other'))
  stored.chat = history

  await act(() => result.current.resumeSession('chat'))
  expect(texts()).toEqual(expected)

  await act(() => result.current.resumeSession('other'))
  await act(() => result.current.resumeSession('chat'))
  expect(texts()).toEqual(expected)
})
