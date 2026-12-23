// @vitest-environment jsdom
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { chatMessageText } from '@/lib/chat-messages'
import {
  clearInFlightTurnJournal,
  type JournalableSessionState,
  persistInFlightTurnState,
  readInFlightTurnJournal,
  resetInFlightTurnJournalStateForTests
} from '@/lib/inflight-turn-journal'

let now = 0
const requests: { token: string; delayMs: number | null }[] = []
const listeners = new Set<(token: string) => void>()
const currentToken = () => requests.at(-1)?.token ?? ''

const wake = (token = currentToken()) => {
  for (const listener of listeners) {
    listener(token)
  }
}

const recoveredText = () =>
  readInFlightTurnJournal('native-clock')
    ?.messages.map(message => chatMessageText(message))
    .join('\n')

function state(text: string): JournalableSessionState {
  return {
    storedSessionId: 'native-clock',
    busy: true,
    awaitingResponse: false,
    streamId: 'assistant-stream-native',
    turnStartedAt: 1000,
    messages: [
      { id: 'u1', role: 'user', parts: [{ type: 'text', text: 'request' }] },
      { id: 'assistant-stream-native', role: 'assistant', pending: true, parts: [{ type: 'text', text }] }
    ]
  }
}

beforeEach(() => {
  resetInFlightTurnJournalStateForTests()
  vi.useFakeTimers()
  now = 0
  requests.length = 0
  listeners.clear()
  window.localStorage.clear()
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  vi.stubGlobal('window', {
    localStorage: window.localStorage,
    hermesDesktop: {
      scheduleStreamWorkWake: (token: string, delayMs: number | null) => requests.push({ token, delayMs }),
      onStreamWorkWake: (callback: (token: string) => void) => {
        listeners.add(callback)

        return () => listeners.delete(callback)
      }
    }
  })
})

afterEach(() => {
  resetInFlightTurnJournalStateForTests()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

test('a quiet tail reaches the real journal on the native deadline with browser timers parked', () => {
  persistInFlightTurnState(state('first chunk'))
  now = 100
  persistInFlightTurnState(state('quiet tail'))
  now = 399
  wake()
  expect(recoveredText()).toBeUndefined()
  now = 401
  wake()
  expect(recoveredText()).toBe('request\nquiet tail')
  vi.advanceTimersByTime(1000)
  expect(recoveredText()).toBe('request\nquiet tail')
})

test('a cleared turn cannot be resurrected or prematurely checkpoint a replacement by a late native wake', () => {
  persistInFlightTurnState(state('cancelled turn'))
  const staleToken = currentToken()
  clearInFlightTurnJournal('native-clock')
  persistInFlightTurnState(state('replacement turn'))
  wake(staleToken)
  expect(recoveredText()).toBeUndefined()
  now = 401
  wake()
  expect(recoveredText()).toBe('request\nreplacement turn')
})

test('reuses the native wake listener across idle gaps and re-binds when hermesDesktop is replaced', async () => {
  const { scheduleStreamWork } = await import('./stream-work-clock')
  let subscribeCount = 0
  let unsubscribeCount = 0
  const makeBridge = () => {
    const cbs = new Set<(token: string) => void>()

    return {
      cbs,
      onStreamWorkWake: (cb: (token: string) => void) => {
        subscribeCount += 1
        cbs.add(cb)

        return () => {
          unsubscribeCount += 1
          cbs.delete(cb)
        }
      },
      scheduleStreamWorkWake: vi.fn()
    }
  }

  const firstBridge = makeBridge()
  vi.stubGlobal('window', { hermesDesktop: firstBridge, localStorage: window.localStorage })

  let runs = 0

  for (let i = 0; i < 50; i += 1) {
    scheduleStreamWork(() => {
      runs += 1
    }, 40)
    vi.advanceTimersByTime(40)
  }

  expect(runs).toBe(50)
  expect(subscribeCount).toBe(1)
  expect(unsubscribeCount).toBe(0)
  expect(firstBridge.cbs.size).toBe(1)

  // Replacing the preload bridge (e.g., tests or reload) unsubscribes the old one and binds the new one.
  const secondBridge = makeBridge()
  vi.stubGlobal('window', { hermesDesktop: secondBridge, localStorage: window.localStorage })
  const cancel = scheduleStreamWork(() => {}, 40)
  expect(subscribeCount).toBe(2)
  expect(unsubscribeCount).toBe(1)
  expect(firstBridge.cbs.size).toBe(0)
  expect(secondBridge.cbs.size).toBe(1)
  cancel()
})
