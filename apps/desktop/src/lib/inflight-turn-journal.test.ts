// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { mergeCurrentResponseText } from '@/app/session/hooks/use-message-stream/response-parts'
import { appendAssistantTextPart, appendReasoningPart, type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import {
  clearInFlightTurnJournal,
  type JournalableSessionState,
  journalFallbackAnchors,
  mergeInFlightMessages,
  ownerPendingTurns,
  persistInFlightTurnState,
  purgeInFlightTurnJournals,
  readInFlightTurnJournal,
  recoverInFlightTurnJournal,
  resetInFlightTurnJournalStateForTests
} from '@/lib/inflight-turn-journal'

const STORAGE_KEY = 'hermes.desktop.inflightTurnJournal.v1'
const STORAGE_PREFIX = 'hermes.desktop.inflightTurnJournal.v2:'
const MIGRATION_KEY = 'hermes.desktop.inflightTurnJournal.v2.migrated'

const sessionStorageKey = (storedSessionId: string) => `${STORAGE_PREFIX}${encodeURIComponent(storedSessionId)}`

function user(id: string, text: string): ChatMessage {
  return { id, role: 'user', parts: [{ type: 'text', text }] }
}

function assistant(id: string, text: string, extra: Partial<ChatMessage> = {}): ChatMessage {
  return { id, role: 'assistant', parts: [{ type: 'text', text }], ...extra }
}

function assistantWithTool(id: string, text: string, extra: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id,
    role: 'assistant',
    parts: [
      { type: 'tool-call', toolCallId: 'tc-1', toolName: 'terminal', args: { command: 'ls' } },
      { type: 'text', text }
    ],
    ...extra
  }
}

function journalState(overrides: Partial<JournalableSessionState> = {}): JournalableSessionState {
  return {
    awaitingResponse: false,
    busy: true,
    messages: [user('u1', 'do the thing'), assistant('assistant-stream-1', 'partial answer', { pending: true })],
    storedSessionId: 'stored-1',
    streamId: 'assistant-stream-1',
    turnStartedAt: 1000,
    ...overrides
  }
}

beforeEach(() => {
  resetInFlightTurnJournalStateForTests()
  vi.useFakeTimers()
  window.localStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
  clearInFlightTurnJournal('stored-1')
  vi.useRealTimers()
})

describe('persistInFlightTurnState', () => {
  it('sweeps expired and oldest session entries once before the first write', () => {
    const now = Date.now()

    for (let index = 0; index < 25; index += 1) {
      const sessionId = `old-${index}`

      const snapshot = {
        messages: [
          user(`u-${index}`, `prompt-${index}`),
          assistant(`a-${index}`, `partial-${index}`, { pending: true })
        ],
        streamId: `a-${index}`,
        turnStartedAt: index,
        updatedAt: now - index * 1_000
      }

      window.localStorage.setItem(sessionStorageKey(sessionId), JSON.stringify(snapshot))
    }

    window.localStorage.setItem(
      sessionStorageKey('expired'),
      JSON.stringify({
        messages: [user('expired-u', 'expired'), assistant('expired-a', 'expired', { pending: true })],
        streamId: 'expired-a',
        turnStartedAt: 0,
        updatedAt: now - 8 * 24 * 60 * 60 * 1_000
      })
    )

    persistInFlightTurnState(journalState())
    vi.advanceTimersByTime(400)

    const sessionKeys = Array.from({ length: window.localStorage.length }, (_, index) =>
      window.localStorage.key(index)
    ).filter((key): key is string => key?.startsWith(STORAGE_PREFIX) === true)

    expect(sessionKeys).toHaveLength(24)
    expect(window.localStorage.getItem(sessionStorageKey('expired'))).toBeNull()
    expect(window.localStorage.getItem(sessionStorageKey('old-24'))).toBeNull()
    expect(window.localStorage.getItem(sessionStorageKey('stored-1'))).not.toBeNull()
  })

  it('keeps another session snapshot when one session settles', () => {
    persistInFlightTurnState(journalState())
    persistInFlightTurnState(journalState({ storedSessionId: 'stored-2' }))
    vi.advanceTimersByTime(400)

    expect(window.localStorage.getItem(sessionStorageKey('stored-1'))).not.toBeNull()
    expect(window.localStorage.getItem(sessionStorageKey('stored-2'))).not.toBeNull()

    clearInFlightTurnJournal('stored-2')

    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()
    expect(readInFlightTurnJournal('stored-2')).toBeNull()
  })

  it('journals the running turn tail after the throttle window', () => {
    persistInFlightTurnState(journalState())

    expect(readInFlightTurnJournal('stored-1')).toBeNull()

    vi.advanceTimersByTime(400)

    const entry = readInFlightTurnJournal('stored-1')
    expect(entry).not.toBeNull()
    expect(entry?.streamId).toBe('assistant-stream-1')
    expect(entry?.turnStartedAt).toBe(1000)
    expect(entry?.messages.map(m => m.role)).toEqual(['user', 'assistant'])
  })

  it('coalesces rapid updates into one write carrying the latest state', () => {
    persistInFlightTurnState(journalState())
    persistInFlightTurnState(
      journalState({
        messages: [
          user('u1', 'do the thing'),
          assistant('assistant-stream-1', 'partial answer grew', { pending: true })
        ]
      })
    )

    vi.advanceTimersByTime(400)

    const entry = readInFlightTurnJournal('stored-1')
    const tail = entry?.messages.find(m => m.role === 'assistant')
    expect(tail?.parts).toEqual([{ type: 'text', text: 'partial answer grew' }])
  })

  it('checkpoints overdue commits without timer delivery and retains quiet-tail and settle behavior', () => {
    let now = 0
    vi.spyOn(performance, 'now').mockImplementation(() => now)

    const commit = (text: string) =>
      persistInFlightTurnState(
        journalState({
          messages: [user('u1', 'do the thing'), assistant('assistant-stream-1', text, { pending: true })]
        })
      )

    commit('first')
    for (now = 1; now < 400; now += 1) {
      commit(`progress-${now}`)
    }
    expect(window.localStorage.getItem(sessionStorageKey('stored-1'))).toBeNull()

    // Time passed, but Chromium has not delivered the trailing timer.
    commit('checkpoint')
    expect(recoverInFlightTurnJournal('stored-1', [user('u1', 'do the thing')]).messages.map(chatMessageText)).toEqual([
      'do the thing',
      'checkpoint'
    ])

    now = 401
    commit('quiet tail')
    expect(chatMessageText(readInFlightTurnJournal('stored-1')!.messages[1])).toBe('checkpoint')
    vi.advanceTimersByTime(400)
    expect(chatMessageText(readInFlightTurnJournal('stored-1')!.messages[1])).toBe('quiet tail')

    commit('pending before settle')
    persistInFlightTurnState(journalState({ busy: false, streamId: null }))
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
    vi.advanceTimersByTime(400)
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('preserves a long user prompt exactly so recovery still matches its transcript row', () => {
    const prompt = 'prompt '.repeat(8_000)

    persistInFlightTurnState(
      journalState({
        messages: [user('u1', prompt), assistant('assistant-stream-1', 'partial', { pending: true })]
      })
    )
    vi.advanceTimersByTime(400)

    const result = recoverInFlightTurnJournal('stored-1', [user('db-u1', prompt)])

    expect(result.messages.map(message => message.id)).toEqual(['db-u1', 'assistant-stream-1'])
  })

  it('preserves user attachment refs exactly so recovery still matches its transcript row', () => {
    const attachmentRefs = Array.from({ length: 25 }, (_, index) => `@file:/tmp/input-${index}.txt`)
    const prompt = user('u1', 'inspect these files')
    prompt.attachmentRefs = attachmentRefs

    persistInFlightTurnState(
      journalState({ messages: [prompt, assistant('assistant-stream-1', 'partial', { pending: true })] })
    )
    vi.advanceTimersByTime(400)

    const restoredPrompt = user('db-u1', 'inspect these files')
    restoredPrompt.attachmentRefs = attachmentRefs
    const result = recoverInFlightTurnJournal('stored-1', [restoredPrompt])

    expect(result.messages.map(message => message.id)).toEqual(['db-u1', 'assistant-stream-1'])
  })

  it('trims oldest sealed rows when bounded parts exceed the entry cap', () => {
    const text = 'x'.repeat(60 * 1024)

    const messages = [
      user('u1', 'do the thing'),
      assistant('a1', text, { pending: false }),
      assistant('a2', text, { pending: false }),
      assistant('a3', text, { pending: false }),
      assistant('a4', text, { pending: true })
    ]

    persistInFlightTurnState(journalState({ messages, streamId: 'a4' }))
    vi.advanceTimersByTime(400)

    const raw = window.localStorage.getItem(sessionStorageKey('stored-1'))
    const snapshot = JSON.parse(raw!)

    expect(raw?.length).toBeLessThanOrEqual(160 * 1024)
    expect(snapshot.messages.map((message: ChatMessage) => message.id)).toEqual(['u1', 'a3', 'a4'])
  })

  it('keeps an older recoverable snapshot when the newest row alone is too large', () => {
    persistInFlightTurnState(journalState())
    vi.advanceTimersByTime(400)

    const hugeAssistant: ChatMessage = {
      id: 'assistant-stream-1',
      role: 'assistant',
      parts: Array.from({ length: 3 }, () => ({ type: 'text' as const, text: 'x'.repeat(64 * 1024) })),
      pending: true
    }

    persistInFlightTurnState(
      journalState({ messages: [user('u1', 'do the thing'), hugeAssistant], streamId: hugeAssistant.id })
    )
    vi.advanceTimersByTime(400)

    const snapshot = JSON.parse(window.localStorage.getItem(sessionStorageKey('stored-1'))!)

    expect(snapshot.messages[1].parts).toEqual([{ type: 'text', text: 'partial answer' }])
  })

  it('skips a pathological user prompt instead of truncating its recovery join key', () => {
    const prompt = 'x'.repeat(64 * 1024 + 1)

    persistInFlightTurnState(
      journalState({
        messages: [user('u1', prompt), assistant('assistant-stream-1', 'partial', { pending: true })]
      })
    )
    vi.advanceTimersByTime(400)

    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('does not parse the legacy aggregate when a pathological write discards its session', () => {
    const legacy = {
      messages: [user('legacy-u1', 'old prompt'), assistant('legacy-a1', 'old partial', { pending: true })],
      streamId: 'legacy-a1',
      turnStartedAt: 1,
      updatedAt: Date.now()
    }

    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ entries: { 'stored-1': legacy }, version: 1 }))
    const getItem = vi.spyOn(Storage.prototype, 'getItem')
    const prompt = 'x'.repeat(64 * 1024 + 1)

    persistInFlightTurnState(
      journalState({
        messages: [user('u1', prompt), assistant('assistant-stream-1', 'partial', { pending: true })]
      })
    )
    vi.advanceTimersByTime(400)

    expect(getItem).not.toHaveBeenCalledWith(STORAGE_KEY)
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('preserves a tombstone while sweeping before legacy migration', () => {
    const legacy = {
      messages: [user('legacy-u1', 'old prompt'), assistant('legacy-a1', 'old partial', { pending: true })],
      streamId: 'legacy-a1',
      turnStartedAt: 1,
      updatedAt: Date.now()
    }

    window.localStorage.setItem(sessionStorageKey('stored-1'), '0')
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ entries: { 'stored-1': legacy }, version: 1 }))

    expect(readInFlightTurnJournal('stored-1')).toBeNull()
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull()
    expect(window.localStorage.getItem(sessionStorageKey('stored-1'))).toBeNull()
  })

  it('removes tombstones after the one-shot legacy migration has completed', () => {
    const key = sessionStorageKey('stored-1')

    window.localStorage.setItem(MIGRATION_KEY, '1')
    window.localStorage.setItem(key, '0')

    expect(readInFlightTurnJournal('stored-1')).toBeNull()
    expect(window.localStorage.getItem(key)).toBeNull()
  })

  it('strips pathological 5 MiB tool payloads before attempting a storage write', () => {
    const setItem = vi.spyOn(Storage.prototype, 'setItem')

    const oversized: ChatMessage = {
      id: 'assistant-stream-1',
      role: 'assistant',
      parts: [
        {
          type: 'tool-call',
          toolCallId: 'tc-1',
          toolName: 'terminal',
          args: { command: 'x'.repeat(5 * 1024 * 1024) },
          result: 'x'.repeat(5 * 1024 * 1024),
          isError: true
        },
        { type: 'text', text: 'still useful' }
      ],
      pending: true
    }

    persistInFlightTurnState(journalState({ messages: [user('u1', 'do the thing'), oversized] }))
    vi.advanceTimersByTime(400)

    const raw = window.localStorage.getItem(sessionStorageKey('stored-1'))
    const snapshot = JSON.parse(raw!)
    const persistedTool = snapshot.messages[1].parts[0]

    expect(raw?.length).toBeLessThan(256 * 1024)
    expect(persistedTool).toEqual({
      args: {},
      isError: true,
      result: {},
      toolCallId: 'tc-1',
      toolName: 'terminal',
      type: 'tool-call'
    })
    expect(snapshot.messages[1].parts[1]).toEqual({ type: 'text', text: 'still useful' })
    expect(setItem.mock.calls.every(([, value]) => value.length <= 256 * 1024)).toBe(true)
  })

  it('clears the entry the moment the turn settles, cancelling pending writes', () => {
    persistInFlightTurnState(journalState())
    vi.advanceTimersByTime(400)
    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()

    persistInFlightTurnState(journalState({ messages: [] }))
    persistInFlightTurnState(journalState({ busy: false, awaitingResponse: false, streamId: null }))

    expect(readInFlightTurnJournal('stored-1')).toBeNull()

    vi.advanceTimersByTime(1000)
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('does not journal a turn with no recoverable assistant content yet', () => {
    persistInFlightTurnState(journalState({ messages: [user('u1', 'do the thing')], streamId: null }))

    vi.advanceTimersByTime(400)
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('expires entries older than the max age', () => {
    persistInFlightTurnState(journalState())
    vi.advanceTimersByTime(400)

    const key = sessionStorageKey('stored-1')
    const raw = JSON.parse(window.localStorage.getItem(key)!)
    raw.updatedAt = Date.now() - 8 * 24 * 60 * 60 * 1000
    window.localStorage.setItem(key, JSON.stringify(raw))

    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('isolates storage read, write, and removal failures', () => {
    const getItem = vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('read denied')
    })

    expect(() => readInFlightTurnJournal('stored-1')).not.toThrow()
    getItem.mockRestore()

    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('quota')
    })

    expect(() => {
      persistInFlightTurnState(journalState())
      vi.advanceTimersByTime(400)
    }).not.toThrow()
    setItem.mockRestore()

    const removeItem = vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {
      throw new Error('remove denied')
    })

    expect(() => clearInFlightTurnJournal('stored-1')).not.toThrow()
  })

  it('discards malformed optional message metadata instead of throwing during recovery', () => {
    window.localStorage.setItem(
      sessionStorageKey('stored-1'),
      JSON.stringify({
        messages: [
          { id: 'u1', role: 'user', parts: [{ type: 'text', text: 'prompt' }], attachmentRefs: '@file:bad' },
          { id: 'a1', role: 'assistant', parts: [{ type: 'text', text: 'partial' }], pending: true }
        ],
        streamId: 'a1',
        turnStartedAt: 1,
        updatedAt: Date.now()
      })
    )
    const base = [user('db-u1', 'prompt')]

    expect(() => recoverInFlightTurnJournal('stored-1', base)).not.toThrow()
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })
})

describe('legacy journal migration', () => {
  it('migrates the bounded v1 aggregate once and recovers its sessions', () => {
    const first = {
      messages: [user('u1', 'one'), assistant('a1', 'partial one', { pending: true })],
      streamId: 'a1',
      turnStartedAt: 1,
      updatedAt: Date.now()
    }

    const second = {
      messages: [
        user('u2', 'two'),
        {
          id: 'a2',
          role: 'assistant' as const,
          parts: [
            {
              type: 'tool-call' as const,
              toolCallId: 'tc-legacy',
              toolName: 'terminal',
              args: { command: 'large-output' },
              result: 'x'.repeat(1024 * 1024)
            },
            { type: 'text' as const, text: 'partial two' }
          ],
          pending: true
        }
      ],
      streamId: 'a2',
      turnStartedAt: 2,
      updatedAt: Date.now()
    }

    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ entries: { one: first, two: second }, version: 1 }))

    expect(readInFlightTurnJournal('one')).toEqual(first)
    const migratedSecondRaw = window.localStorage.getItem(sessionStorageKey('two'))!
    const migratedSecond = JSON.parse(migratedSecondRaw)

    expect(migratedSecondRaw.length).toBeLessThan(256 * 1024)
    expect(migratedSecond.messages[1].parts).toEqual([
      { args: {}, result: {}, toolCallId: 'tc-legacy', toolName: 'terminal', type: 'tool-call' },
      { text: 'partial two', type: 'text' }
    ])
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull()
    expect(window.localStorage.getItem(MIGRATION_KEY)).toBe('1')

    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ entries: { three: first }, version: 1 }))
    expect(readInFlightTurnJournal('three')).toBeNull()
    expect(window.localStorage.getItem(STORAGE_KEY)).not.toBeNull()
  })

  it('drops an oversized legacy aggregate without parsing it', () => {
    window.localStorage.setItem(STORAGE_KEY, 'x'.repeat(2 * 1024 * 1024 + 1))

    expect(readInFlightTurnJournal('stored-1')).toBeNull()
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull()
    expect(window.localStorage.getItem(MIGRATION_KEY)).toBe('1')
  })

  it('does not overwrite a newer per-session snapshot while migrating another legacy session', () => {
    persistInFlightTurnState(journalState())
    vi.advanceTimersByTime(400)

    const legacyCurrent = {
      messages: [user('legacy-u1', 'old prompt'), assistant('legacy-a1', 'old partial', { pending: true })],
      streamId: 'legacy-a1',
      turnStartedAt: 1,
      updatedAt: Date.now() - 1_000
    }

    const legacyOther = {
      messages: [user('u2', 'other prompt'), assistant('a2', 'other partial', { pending: true })],
      streamId: 'a2',
      turnStartedAt: 2,
      updatedAt: Date.now()
    }

    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ entries: { 'stored-1': legacyCurrent, other: legacyOther }, version: 1 })
    )

    expect(readInFlightTurnJournal('other')).toEqual(legacyOther)
    expect(readInFlightTurnJournal('stored-1')?.messages[0]).toEqual(user('u1', 'do the thing'))
  })

  it('does not resurrect a legacy entry after that session settles before migration', () => {
    const legacyCurrent = {
      messages: [user('legacy-u1', 'old prompt'), assistant('legacy-a1', 'old partial', { pending: true })],
      streamId: 'legacy-a1',
      turnStartedAt: 1,
      updatedAt: Date.now()
    }

    const legacyOther = {
      messages: [user('u2', 'other prompt'), assistant('a2', 'other partial', { pending: true })],
      streamId: 'a2',
      turnStartedAt: 2,
      updatedAt: Date.now()
    }

    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ entries: { 'stored-1': legacyCurrent, other: legacyOther }, version: 1 })
    )

    persistInFlightTurnState(journalState({ busy: false, awaitingResponse: false, streamId: null }))

    expect(readInFlightTurnJournal('stored-1')).toBeNull()
    expect(readInFlightTurnJournal('other')).toEqual(legacyOther)
  })
})

describe('recoverInFlightTurnJournal', () => {
  function journalEntry(messages: ChatMessage[]) {
    persistInFlightTurnState(journalState({ messages, streamId: messages.at(-1)?.id ?? null }))
    vi.advanceTimersByTime(400)
  }

  it('is a reference-preserving no-op when nothing is journaled', () => {
    const base = [user('u1', 'do the thing')]
    const result = recoverInFlightTurnJournal('stored-1', base)

    expect(result.applied).toBe(false)
    expect(result.messages).toBe(base)
  })

  it('appends the full tail when the base transcript never saw the turn', () => {
    journalEntry([
      user('u1', 'do the thing'),
      assistantWithTool('assistant-stream-1', 'working on it', { pending: true })
    ])

    const base = [user('u0', 'earlier turn'), assistant('a0', 'earlier reply')]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.applied).toBe(true)
    expect(result.messages.map(m => m.id)).toEqual(['u0', 'a0', 'u1', 'assistant-stream-1'])
    expect(result.streamId).toBe('assistant-stream-1')
  })

  it('appends only the assistant tail when the user row was persisted', () => {
    journalEntry([
      user('u1', 'do the thing'),
      assistantWithTool('assistant-stream-1', 'working on it', { pending: true })
    ])

    const base = [user('db-u1', 'do the thing')]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false })

    expect(result.applied).toBe(true)
    expect(result.messages.map(m => m.id)).toEqual(['db-u1', 'assistant-stream-1'])
    // Idle resume: the assistant-tail append path must not resurrect the
    // stream target either, or the journal entry re-folds on every open.
    expect(result.streamId).toBeNull()
    const tail = result.messages.at(-1)!
    expect(tail.pending).toBe(false)
    expect(tail.parts[0]).toMatchObject({ type: 'tool-call' })
  })

  it('detects a committed reply as caught up and clears the entry', () => {
    journalEntry([user('u1', 'do the thing'), assistant('assistant-stream-1', 'partial', { pending: true })])

    const base = [user('db-u1', 'do the thing'), assistant('db-a1', 'full committed reply')]
    const result = recoverInFlightTurnJournal('stored-1', base)

    expect(result.applied).toBe(false)
    expect(result.caughtUp).toBe(true)
    expect(result.messages).toBe(base)
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('picks the live tail projection row, not a sealed interim row that precedes it', () => {
    // finalizeInterimAssistantMessage seals an interim bubble IN PLACE,
    // keeping its assistant-stream-* id (message.interim events fire on
    // ordinary "text alongside tool calls" output, not an edge case) — so a
    // turn that streams interim text and then keeps going leaves TWO rows
    // matching isLiveProjectionRow after the user row: the sealed one first,
    // the genuinely live tail second. projectionIndex must pick the second.
    journalEntry([
      user('u1', 'do the thing'),
      assistantWithTool('assistant-stream-new', 'more content from the journal', { pending: true })
    ])

    const base = [
      user('db-u1', 'do the thing'),
      // Sealed interim row: pending is already false, but the id still
      // starts with assistant-stream- (finalizeInterimAssistantMessage does
      // not rename it on seal).
      assistant('assistant-stream-old', 'sealed interim text', { interim: true, pending: false }),
      // The genuinely live tail that opened after the seal.
      assistant('assistant-stream-new', 'live tail text', { pending: true })
    ]

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.applied).toBe(true)
    expect(result.caughtUp).toBe(false)
    // The sealed row must survive untouched, and the overlay must land on
    // the live tail (assistant-stream-new), not clobber the sealed one.
    const sealed = result.messages.find(m => m.id === 'assistant-stream-old')
    expect(sealed).toBeDefined()
    expect(sealed!.parts[0]).toMatchObject({ text: 'sealed interim text' })
    const overlaid = result.messages.find(m => m.id === 'assistant-stream-new')
    expect(overlaid).toBeDefined()
    expect(overlaid!.pending).toBe(true)
    // No duplicate ids in the merged transcript.
    const ids = result.messages.map(m => m.id)
    expect(new Set(ids).size).toBe(ids.length)
  })

  it('does not duplicate a sealed row the base transcript already holds by id', () => {
    // The resume-replays-a-still-journaled-turn race: the journal's tail and
    // the base transcript can both carry the same sealed row. Splicing
    // sealedRows in unfiltered puts a duplicate id in the transcript, which
    // assistant-ui's MessageRepository rejects by throwing.
    journalEntry([
      user('u1', 'do the thing'),
      assistant('assistant-stream-sealed', 'sealed text', { interim: true, pending: false }),
      assistantWithTool('assistant-stream-new', 'live tail text', { pending: true })
    ])

    const base = [
      user('db-u1', 'do the thing'),
      // Base already holds this exact sealed row by id.
      assistant('assistant-stream-sealed', 'sealed text', { interim: true, pending: false }),
      assistant('assistant-stream-new', 'live tail text', { pending: true })
    ]

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.applied).toBe(true)
    const ids = result.messages.map(m => m.id)
    expect(new Set(ids).size).toBe(ids.length)
    expect(ids.filter(id => id === 'assistant-stream-sealed')).toHaveLength(1)
  })

  it('overlays the backend text-only projection instead of dropping local tool progress', () => {
    // Sweeper regression on #44339: a backend `inflight` assistant snapshot
    // (text only) used to mark the richer local tail "caught up" and delete
    // locally recorded tool calls. After #76444, longer text wins only when it
    // is a strict extension of the journal answer (flat thinking dumps must
    // not replace structured answer text).
    journalEntry([
      user('u1', 'do the thing'),
      assistantWithTool('assistant-stream-old', 'local part', { pending: true })
    ])

    const base = [
      user('db-u1', 'do the thing'),
      assistant('assistant-stream-rt9', 'local part and more from the backend snapshot', { pending: true })
    ]

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.applied).toBe(true)
    expect(result.caughtUp).toBe(false)
    expect(result.messages).toHaveLength(2)

    const merged = result.messages.at(-1)!
    // Keeps the BASE projection row id so live deltas keep landing on it.
    expect(merged.id).toBe('assistant-stream-rt9')
    expect(result.streamId).toBe('assistant-stream-rt9')
    // Journal structure survives; strict-extension backend text wins.
    expect(merged.parts[0]).toMatchObject({ type: 'tool-call', toolName: 'terminal' })
    expect(merged.parts[1]).toMatchObject({ type: 'text', text: 'local part and more from the backend snapshot' })
    // Still in flight — the journal must NOT be cleared.
    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()
  })

  it('keeps prose written after a tool behind it when the backend text is newer (#175671)', () => {
    const tool = assistantWithTool('a', 'x').parts[0]
    const parts: ChatMessage['parts'] = [{ type: 'text', text: 'Before. ' }, tool, { type: 'text', text: 'After. ' }]

    journalEntry([user('u1', 'do the thing'), { ...assistant('assistant-stream-old', '', { pending: true }), parts }])

    const base = [
      user('db-u1', 'do the thing'),
      assistant('assistant-stream-rt9', 'Before. After. Final.', { pending: true })
    ]

    const merged = recoverInFlightTurnJournal('stored-1', base, { keepPending: true }).messages.at(-1)!

    expect(merged.parts.map(part => (part.type === 'text' ? part.text : part.type))).toEqual([
      'Before. ',
      'tool-call',
      'After. Final.'
    ])
  })

  it('keeps journal answer text when a longer flat dump is not a strict extension (#76444)', () => {
    journalEntry([user('u1', 'do the thing'), assistantWithTool('assistant-stream-old', 'partial', { pending: true })])

    const base = [
      user('db-u1', 'do the thing'),
      assistant(
        'assistant-stream-rt9',
        'thinking chatter\nRan terminal\npartial and unrelated dump longer than answer',
        { pending: true }
      )
    ]

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })
    const merged = result.messages.at(-1)!

    expect(merged.parts[0]).toMatchObject({ type: 'tool-call', toolName: 'terminal' })
    expect(merged.parts[1]).toMatchObject({ type: 'text', text: 'partial' })
  })

  it('keeps the journal text when it is longer than the projection text', () => {
    journalEntry([
      user('u1', 'do the thing'),
      assistantWithTool('assistant-stream-old', 'a much longer locally journaled partial answer', { pending: true })
    ])

    const base = [user('db-u1', 'do the thing'), assistant('assistant-stream-rt9', 'thin', { pending: true })]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    const merged = result.messages.at(-1)!
    expect(merged.id).toBe('assistant-stream-rt9')
    expect(merged.parts[1]).toMatchObject({ type: 'text', text: 'a much longer locally journaled partial answer' })
  })

  // ── Scrambled-transcript regression (duplicate trailing answers) ───────────
  // The journal can outlive the turn it recorded (reclaim/reconnect/restart
  // races skip the settle that would clear it). On resume the fold then
  // re-appends content that the committed transcript ALREADY holds, rendering
  // the same answers twice at the end of the conversation. Reported on the
  // desktop as "the answer was already there, but it was inputted again".

  it('does not re-append committed answers when the journaled user row never persisted', () => {
    // A resume projection can journal a `user-inflight-*` row that was never
    // written to the DB (and may even belong to a different conversation).
    // Because no base user matches it, the fold used to treat the whole tail
    // as unknown and append it — duplicating the assistant answers below.
    // Live rows never carry a durable id; the last committed turn's equal
    // reply is what proves them stale.
    journalEntry([
      user('user-inflight-a3c2beb1', 'a stray user bubble that never persisted'),
      assistant('assistant-stream-1', 'the committed answer')
    ])

    const base = [user('db-u1', 'the real prompt'), assistant('db-a1', 'the committed answer', { rowId: 42 })]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false })

    expect(result.caughtUp).toBe(true)
    expect(result.applied).toBe(false)
    expect(result.messages).toBe(base)
    expect(result.messages.map(m => m.id)).toEqual(['db-u1', 'db-a1'])
    // The stale entry is cleared so the next resume stays clean.
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  // A steer typed before the first token journals `[prompt, steer, assistant]`.
  // When only the prompt persisted, the prompt is the anchor: the steer and
  // the partial reply are recovered under it, and the prompt is not repeated.
  it('anchors a pre-token steer tail on the persisted prompt', () => {
    journalEntry([
      user('user-1', 'remove the session counts'),
      user('user-2', 'hurry up'),
      assistant('assistant-stream-1', 'Moving.')
    ])

    const base = [user('db-u1', 'remove the session counts')]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false })

    expect(result.applied).toBe(true)
    expect(result.messages.map(message => `${message.role}:${chatMessageText(message)}`)).toEqual([
      'user:remove the session counts',
      'user:hurry up',
      'assistant:Moving.'
    ])
  })

  it('retires a journal row by durable identity regardless of turn position', () => {
    journalEntry([assistant('assistant-old', 'the committed answer', { rowId: 42 })])

    const base = [
      user('db-u1', 'the real prompt'),
      assistant('db-a1', 'the committed answer', { rowId: 42 }),
      user('db-u2', 'and then?'),
      assistant('db-a2', 'done', { rowId: 43 })
    ]

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false })

    expect(result.caughtUp).toBe(true)
    expect(result.messages).toEqual(base)
  })

  it('does not re-append committed answers when the journal tail has no user row', () => {
    // A tail captured after a partial hydrate can end on assistant rows with
    // no user prompt before them. The old code appended them verbatim, so the
    // transcript ended with a duplicate of an answer that was already settled.
    journalEntry([assistant('assistant-stream-1', 'the committed answer')])

    const base = [user('db-u1', 'the real prompt'), assistant('db-a1', 'the committed answer', { rowId: 42 })]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false })

    expect(result.caughtUp).toBe(true)
    expect(result.messages).toBe(base)
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('keeps appending a genuinely unknown turn (crash recovery still works)', () => {
    // The staleness check must not swallow a tail the base never saw: that is
    // the crash-recovery path the journal exists for.
    journalEntry([user('u1', 'the live prompt'), assistant('assistant-stream-1', 'partial answer', { pending: true })])

    const base = [user('db-u0', 'an earlier turn'), assistant('db-a0', 'earlier reply')]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.applied).toBe(true)
    expect(result.caughtUp).toBe(false)
    expect(result.messages.map(m => m.id)).toEqual(['db-u0', 'db-a0', 'u1', 'assistant-stream-1'])
    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()
  })

  // ── The owner's pending list decides whether a journaled turn finished ──────
  // A browser that died mid-turn keeps that turn's journal. When the session
  // moves on elsewhere, resume folds against the newest REST page only: the
  // journaled prompt can be older than that page, no base user matches, and
  // the whole old turn used to be appended below the newest reply. The reopen
  // snapshot lists every admission the owner has not finished (queued,
  // running, or lost in a crash) under the client's submission id.

  const SUBMISSION = '5e0c1a2b-7d3f-4c8e-9a1b-2c3d4e5f6a7b'

  it('does not retire a new send against a legacy answer behind a different submission', () => {
    const base = [
      { ...user('legacy', 'again'), rowId: 1 },
      assistant('old-answer', 'done', { rowId: 2 }),
      { ...user('db-u', 'again'), rowId: 3, submissionId: 'a1ae35d2-1d86-4cf4-87c2-f1cda3461b23' },
      assistantWithTool('db-a', 'checking', { rowId: 4, durableComplete: false })
    ]
    journalEntry([
      user(`user-${SUBMISSION}`, 'again'),
      assistant('assistant-stream-1', 'new progress', { pending: true })
    ])

    const anchors = journalFallbackAnchors('stored-1', base)
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.streamId).toBe('assistant-stream-1')
    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()
    expect([...anchors.submissionIds]).toEqual([SUBMISSION])
  })

  it('prefers the completed submission over a later text-only repeat', () => {
    const base = [
      { ...user('db-u', 'again'), rowId: 1, submissionId: SUBMISSION },
      assistant('db-a', 'done', { rowId: 2 }),
      { ...user('repeat', 'again'), rowId: 3 }
    ]
    journalEntry([user(`user-${SUBMISSION}`, 'again'), assistant('assistant-stream-1', 'checking', { pending: true })])

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.messages).toEqual(base)
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('keeps the stored image when a live preview and the saved prompt share a submission', () => {
    const stored = {
      ...user('db-u1', 'describe it'),
      rowId: 1,
      submissionId: SUBMISSION,
      attachmentRefs: ['@image:/native-inputs/retained.png']
    }
    journalEntry([
      { ...user(`user-${SUBMISSION}`, 'describe it'), attachmentRefs: ['![image.png](blob:null/preview)'] },
      assistant('assistant-stream-1', 'checking', { pending: true })
    ])

    const result = recoverInFlightTurnJournal('stored-1', [stored], { keepPending: true })

    expect(result.messages).toEqual([stored, expect.objectContaining({ id: 'assistant-stream-1', pending: true })])
    expect(result.streamId).toBe('assistant-stream-1')
  })

  it.each([
    assistant('db-a1', 'done', { rowId: 2 }),
    assistant('db-a1', 'checking', { rowId: 2 }),
    assistantWithTool('db-a1', 'checking', { rowId: 2, durableComplete: false })
  ])('keeps a repeated send even when its progress matches a different submission (case %#)', previous => {
    const base = [
      { ...user('db-u1', 'again'), rowId: 1, submissionId: 'a1ae35d2-1d86-4cf4-87c2-f1cda3461b23' },
      previous
    ]
    journalEntry([user(`user-${SUBMISSION}`, 'again'), assistant('assistant-stream-1', 'checking', { pending: true })])

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true })

    expect(result.messages.map(m => m.id)).toEqual(['db-u1', 'db-a1', `user-${SUBMISSION}`, 'assistant-stream-1'])
    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()
  })

  /** The dead tab's journal as a live send leaves it: the prompt under its
   *  submission id, the reply up to the moment the socket dropped. */
  function journalSentTurn(promptId = `user-${SUBMISSION}`) {
    journalEntry([
      user(promptId, 'Summarize the open issues.'),
      assistantWithTool('assistant-stream-1', 'Reading the issue list:', { pending: true })
    ])
  }

  /** The newest stored page after two newer turns; the journaled prompt is older. */
  const newerPage = (): ChatMessage[] => [
    { ...user('db-u300', 'group them by area'), rowId: 300 },
    { ...assistant('db-a301', 'Grouped.'), rowId: 301 },
    { ...user('db-u400', 'draft a note for the team'), rowId: 400 },
    { ...assistant('db-a401', 'Drafted the note.'), rowId: 401 }
  ]

  const listed = (status: string, inputId = SUBMISSION) =>
    ownerPendingTurns([{ admission_id: 'adm-1', input_id: inputId, status }])

  it('retires a journaled turn the owner no longer lists, though its prompt is outside the loaded page', () => {
    journalSentTurn()
    const base = newerPage()

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false, owner: ownerPendingTurns([]) })

    expect(result.applied).toBe(false)
    expect(result.caughtUp).toBe(true)
    expect(result.messages).toBe(base)
    // Cleared, so the next open does not fold it again.
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('retires a journaled turn the owner no longer lists while another turn runs', () => {
    journalSentTurn()
    const base = newerPage()

    const result = recoverInFlightTurnJournal('stored-1', base, {
      keepPending: true,
      owner: listed('started', '0b6f3c1e-5d2a-4e8f-9c7b-1a2b3c4d5e6f')
    })

    expect(result.caughtUp).toBe(true)
    expect(result.messages).toBe(base)
    expect(result.streamId).toBeNull()
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })

  it('recovers a journaled turn the owner lists as lost in a crash', () => {
    journalSentTurn()
    // The prompt was stored at admission; the streamed reply died with the backend.
    const base = [{ ...user('db-u1', 'Summarize the open issues.'), rowId: 1 }]

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false, owner: listed('unknown') })

    expect(result.applied).toBe(true)
    expect(result.messages.map(message => message.id)).toEqual(['db-u1', 'assistant-stream-1'])
    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()
  })

  it('keeps folding a journaled turn the owner is still running', () => {
    journalSentTurn()
    const base = [{ ...user('db-u1', 'Summarize the open issues.'), rowId: 1 }]

    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: true, owner: listed('started') })

    expect(result.applied).toBe(true)
    expect(result.streamId).toBe('assistant-stream-1')
    expect(readInFlightTurnJournal('stored-1')).not.toBeNull()
  })

  it('leaves the transcript to judge when the owner sends no pending list', () => {
    journalSentTurn()

    const result = recoverInFlightTurnJournal('stored-1', newerPage(), {
      keepPending: false,
      owner: ownerPendingTurns(undefined)
    })

    expect(result.applied).toBe(true)
    expect(result.messages.at(-1)?.id).toBe('assistant-stream-1')
  })

  it.each([
    ['nothing is listed', [], true],
    ['another admission is listed', [{ admission_id: 'adm-2', input_id: SUBMISSION, status: 'started' }], false]
  ])('judges a prompt that names no admission finished only when %s', (_case, pending, finished) => {
    // A tile action or a session's first message has an id that is no submission id.
    journalSentTurn('user-1793499069406-k3x9q2')

    const result = recoverInFlightTurnJournal('stored-1', newerPage(), {
      keepPending: false,
      owner: ownerPendingTurns(pending)
    })

    expect(result.caughtUp).toBe(finished)
    expect(readInFlightTurnJournal('stored-1') === null).toBe(finished)
  })

  it('does not resurrect the journal streamId on a not-running resume (journal self-clear)', () => {
    // The fold used to carry the stale entry's streamId onto the resumed state
    // even when the backend reported the session idle. persistInFlightTurnState
    // then re-wrote the journal instead of clearing it, so the same stale tail
    // was folded again on every open — the scramble never healed.
    journalEntry([user('u1', 'do the thing'), assistant('assistant-stream-1', 'partial answer', { pending: true })])

    const base = [user('db-u0', 'an earlier turn'), assistant('db-a0', 'earlier reply')]
    const result = recoverInFlightTurnJournal('stored-1', base, { keepPending: false })

    expect(result.applied).toBe(true)
    expect(result.streamId).toBeNull()
  })
})

describe('mergeInFlightMessages', () => {
  it('does not recover a submitted prompt twice when its ID belongs to the same durable batch', () => {
    const first = { ...user('first', 'Read this'), submissionId: 'first-send' }
    const second = { ...user('second', 'Summarize it'), submissionId: 'second-send' }
    const batch = {
      ...user('batch', 'Read this\n\nSummarize it'),
      submissionId: 'first-send',
      submissionIds: ['first-send', 'second-send']
    }
    const partial = assistant('assistant-stream', 'Reading', { pending: true })

    const result = mergeInFlightMessages([batch], [first, second, partial])

    expect(result.messages.map(chatMessageText)).toEqual(['Read this\n\nSummarize it', 'Reading'])
  })

  it('treats an error-bearing assistant row as recoverable content', () => {
    const tail = [user('u1', 'do the thing'), assistant('a-err', '', { error: 'provider exploded' })]
    const result = mergeInFlightMessages([user('db-u1', 'do the thing')], tail)

    expect(result.applied).toBe(true)
    expect(result.messages.at(-1)?.error).toBe('provider exploded')
  })

  it('ignores hidden rows when extracting nothing to recover', () => {
    const result = mergeInFlightMessages([], [user('u1', 'x')])

    expect(result.applied).toBe(false)
    expect(result.caughtUp).toBe(false)
  })
})

function journalCuts(saved: ChatMessage[], parts: ChatMessage['parts']) {
  const id = `saved-${saved.filter(row => row.role === 'assistant').length}`
  return parts.flatMap((part, i) => {
    const ends = part.type === 'reasoning' || part.type === 'text'
      ? [{ ...part, text: part.text.slice(0, 4) }, part] : [part]
    return ends.map(end => [...saved, assistant(id, '', { parts: [...parts.slice(0, i), end] })])
  })
}

function* journalLayouts() {
  for (let corrections = 0; corrections <= 3; corrections++) {
    for (const tools of ['before', 'after', 'both', 'none']) {
      const stored = [user('prompt', 'Look')]
      const saved = [stored[0]]
      const cuts = [saved.slice()]
      for (let i = 0; i <= corrections; i++) {
        if (i) {
          stored.push(user(`user-inflight-correction-${i}-rt`, `Change${i}`))
          saved.push(stored.at(-1)!)
          cuts.push(saved.slice())
        }
        const sealed = i < corrections
        const parts: ChatMessage['parts'] = [{ type: 'reasoning', text: `Thinking${i}` }]
        if (tools === 'both' || tools === (sealed ? 'before' : 'after')) {
          parts.push({ type: 'tool-call', toolName: 'terminal', toolCallId: `call${i}`, args: {}, result: 'ok' })
          stored.push(assistant(`history-${i}`, '', { rowId: i + 1, durableComplete: false, parts: [...parts] }))
        }
        const reply = assistant(sealed ? `inflight-assistant-segment-${i}-rt` : 'assistant-stream-rt', `Answer${i}`, {
          interim: sealed, pending: !sealed
        })
        if (parts.length === 1) { reply.parts.unshift(parts[0]) }
        stored.push(reply)
        parts.push(reply.parts.at(-1)!)
        cuts.push(...journalCuts(saved, parts))
        saved.push(assistant(`saved-${i}`, '', { parts }))
      }
      yield { stored, cuts }
    }
  }

  // The wire projects prose separately, even when it streamed between
  // tool rounds. History can fold all rounds into one assistant bubble.
  for (let rounds = 1; rounds <= 3; rounds++) {
    for (let proseAt = 0; proseAt <= rounds; proseAt++) {
      for (const folded of [false, true]) {
        const prompt = user('prompt', 'Look')
        const stored = [prompt]
        const reply = assistant('assistant-stream-rt', 'Answer', { pending: true })
        const live: ChatMessage['parts'] = []
        for (let i = 0; i < rounds; i++) {
          const parts: ChatMessage['parts'] = [
            { type: 'reasoning', text: 'Review.' + ' More.'.repeat(i) },
            { type: 'tool-call', toolName: 'terminal', toolCallId: `call${i}`, args: {}, result: 'ok' }
          ]
          if (folded && i) {
            stored.at(-1)!.parts.push(...parts)
          } else {
            stored.push(assistant(`history-${i}`, '', { rowId: i + 1, durableComplete: false, parts }))
          }
          live.push(...parts)
        }
        stored.push(reply)
        live.splice(proseAt * 2, 0, ...reply.parts)
        const cuts: ChatMessage[][] = []
        // A thought absent from the journal cannot shift later rounds.
        if (rounds > 1) {
          const first = live.findIndex(part => part.type === 'reasoning')
          cuts.push(...journalCuts([prompt], live.toSpliced(first, 1)))
        }
        cuts.push(...journalCuts([prompt], live))
        yield { stored, cuts }

        // The projection is one Markdown block, even when tools interrupted it.
        if (proseAt === rounds) { continue }
        for (const [before, after] of [
          ['| File | Status |\n| --- | --- |', '\n| config | OK |'],
          ['Use **blue', ' now**.'],
          ['See [the guide]', '(https://example.org/guide).']
        ]) {
          const split = live.with(proseAt * 2, { type: 'text', text: before })
          split.push({ type: 'text', text: after })
          const answer: ChatMessage = { ...reply, parts: [{ type: 'text', text: before + after, timestamp: 1 }] }
          const fragments = journalCuts([prompt], split)
          yield { stored: stored.with(-1, answer), cuts: fragments }
          // A previous recovery may already have inserted the tools into the answer row.
          if (folded) {
            yield { stored: [prompt, { ...answer, parts: [...stored[1].parts, ...answer.parts] }], cuts: fragments }
          }
        }
      }
    }
  }
}

describe('mid-turn redirect corrections', () => {
  it('renders the further cut of a turn once, including mid-thought and mid-answer', () => {
    const view = renderHook((rows: ChatMessage[]) => useRuntimeMessageRepository(rows), { initialProps: [] as ChatMessage[] })
    const options = { sameActiveTurn: true, keepPending: true }
    function checkRendered(messages: ChatMessage[], stored: ChatMessage[]) {
      view.rerender(messages)
      const rendered = view.result.current.messages.flatMap(({ message }) => message.content.map(p =>
        p.type === 'tool-call' ? p.toolCallId : 'text' in p ? p.text : p.type))
      expect(rendered).toEqual(stored.flatMap(row => row.parts.map(p =>
        p.type === 'tool-call' ? p.toolCallId : 'text' in p ? p.text : p.type)))
    }
    for (const { stored, cuts } of journalLayouts()) {
      for (const cut of cuts) {
        const { messages } = mergeInFlightMessages(structuredClone(stored), cut, options)
        expect(messages.map(row => row.parts)).toStrictEqual(stored.map(row => row.parts))
        expect(messages).toEqual(stored)
        expect(mergeInFlightMessages(messages, cut, options).messages).toEqual(stored)
        checkRendered(messages, stored)
        const last = cut.at(-1)!
        if (last.role === 'assistant') {
          const progress = assistantWithTool('extra', '').parts[0]
          const live = cut.with(-1, { ...last, parts: [...last.parts, progress] })
          // For divergent live progress, distinguish stored prose from an
          // unverified text-only backend dump (#76444).
          const durable = stored.map((row, i) => row.pending ? { ...row, rowId: i + 1 } : row)
          const merged = mergeInFlightMessages(durable, live, { sameActiveTurn: true, keepPending: true })
          expect(merged.messages.flatMap(row => row.parts)).toEqual(expect.arrayContaining([
            ...stored.flatMap(row => row.parts), progress
          ]))
        }
      }
      // The journal may also be ahead of a durable tool round. Extending
      // that thought in place must be stable on subsequent recovery.
      const earlier = stored.map(row => row.durableComplete === false ? {
        ...row, parts: row.parts.map(part => part.type === 'reasoning' ? { ...part, text: part.text.slice(0, 4) } : part)
      } : row)
      const full = cuts.at(-1)!
      const recovered = mergeInFlightMessages(earlier, full, options).messages
      expect.soft(recovered).toEqual(stored)
      expect(mergeInFlightMessages(recovered, full, options).messages).toEqual(recovered)
      // Unrelated thoughts in that slot are separate occurrences, not
      // extensions. Neither can be deleted or added again on replay.
      const distinct = earlier.map(row => row.durableComplete === false ? {
        ...row, parts: row.parts.map(part => part.type === 'reasoning' ? { ...part, text: 'Different' } : part)
      } : row)
      const combined = mergeInFlightMessages(distinct, full, options).messages
      expect(mergeInFlightMessages(combined, full, options).messages).toEqual(combined)
      expect(combined.flatMap(row => row.parts)).toEqual(expect.arrayContaining([
        ...distinct.flatMap(row => row.parts), ...stored.flatMap(row => row.parts)
      ]))
    }

    // Cut the same turn twice, in both orders, including mid-response.
    const prompt = user('prompt', 'Look')
    const reply = (parts: ChatMessage['parts']) => assistant('assistant-stream-rt', '', { pending: true, parts })
    const merge = (base: ChatMessage['parts'], snapshot: ChatMessage['parts']) =>
      mergeInFlightMessages([prompt, reply(base)], [prompt, reply(snapshot)], options).messages
    const turn: ChatMessage['parts'] = [{ type: 'text', text: 'Checking the file.' }]
    for (let i = 1; i <= 3; i++) {
      const answer = `Result ${i}`
      turn.push(
        { type: 'reasoning', text: `Thinking ${i}` },
        { type: 'tool-call', toolName: 'terminal', toolCallId: `call${i}`, args: {}, result: 'ok' },
        { type: 'text', text: answer }
      )
      const cuts = [[], ...journalCuts([prompt], turn).map(rows => rows[1].parts)]
      for (const [t1, stored] of cuts.entries()) {
        for (const [t2, snapshot] of cuts.entries()) {
          const recovered = merge(stored, snapshot)
          expect(recovered).toStrictEqual([prompt, reply(cuts[Math.max(t1, t2)])])
          expect(merge(recovered[1].parts, snapshot)).toEqual(recovered)
          const caught = merge(turn, recovered[1].parts)
          expect(caught).toStrictEqual([prompt, reply(turn)])
          checkRendered(caught, [prompt, reply(turn)])
        }
        // The wire may already include both responses while all tools
        // are journal-only. Resume, then settle just the last response.
        const flat = [{ type: 'text' as const, text: chatMessageText(reply(stored)) }]
        const reopened = merge(flat, turn)[1]
        expect(reopened.parts).toStrictEqual(turn)
        const continued = appendAssistantTextPart(reopened.parts, ' here')
        const final = mergeCurrentResponseText(continued, answer + ' here.', 1)
        expect(final).toEqual([...turn.slice(0, -1), expect.objectContaining({ text: answer + ' here.' })])
        checkRendered(merge(final, turn), [prompt, reply(final)])
      }
      // A throttled journal can also stop right after the call or in
      // the middle of its reply while the flat buffer has advanced.
      const full = [{ type: 'text' as const, text: chatMessageText(reply(turn)) }]
      for (const cut of cuts.slice(-3)) {
        expect(merge(full, cut)[1].parts).toEqual(turn)
      }
    }
    view.unmount()
  })

  it('only overlays matching sealed intervals and never targets a closed reply', () => {
    const prompt = user('prompt', 'Look')
    const sealed = assistant('inflight-assistant-segment-0-runtime', 'First. Second.', { interim: true })
    const steer = user('user-inflight-correction-0-runtime', 'Change')
    const closed = assistant('assistant-stream-runtime', 'Done.', { pending: false })
    const saved = [prompt, assistantWithTool('one', 'First. '), assistant('two', 'Second.')]
    const options = { sameActiveTurn: true, keepPending: true }
    const result = mergeInFlightMessages([prompt, sealed, steer, closed], saved, options)
    expect(result.messages[1].parts).toEqual([saved[1].parts[0], ...sealed.parts])
    expect(mergeInFlightMessages(result.messages, saved, options).messages).toEqual(result.messages)
    expect(result.messages).toHaveLength(4)
    expect(result.streamId).toBeNull()

    // A sealed document is no longer a target for post-tool deltas.
    const link = assistant(sealed.id, 'See [the guide](https://example.org).', { interim: true })
    const split = [prompt, assistant('intro', 'See [the guide]'), assistantWithTool('end', '(https://example.org).')]
    const linked = mergeInFlightMessages([prompt, link, steer, closed], split, options)
    expect(linked.messages[1].parts).toEqual([...link.parts, split[2].parts[0]])
    expect(mergeInFlightMessages(linked.messages, split, options).messages).toEqual(linked.messages)

    for (const unmatched of [
      { ...sealed, id: 'other' },
      { ...sealed, id: 'durable', interim: false },
      assistant(sealed.id, 'Different.', { interim: true })
    ]) {
      const open = { ...closed, pending: true }
      const recovery = mergeInFlightMessages([prompt, unmatched, steer, open], saved, options)
      expect(recovery.messages.find(row => row.id === unmatched.id)).toEqual(unmatched)
      expect(recovery.streamId).not.toBe(open.id)
    }
  })

  it('keeps completed tools in their sealed segments and targets only the newest reply across corrections', () => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const first = assistantWithTool('saved-1', 'First.', { interim: true, pending: false })
    Object.assign(first.parts[0], { result: 'ok', completedAt: 42 })
    const second = assistant('saved-2', 'Rebuilt.', { pending: true })
    const live = assistant('assistant-stream-runtime', 'New direction.', { pending: true })
    const segment = (n: number, text: string) => assistant(`inflight-assistant-segment-${n}-runtime`, text, {
      interim: true, pending: false
    })
    const base = [
      prompt, segment(0, 'First.'), user('user-inflight-correction-0-runtime', 'Change'),
      segment(1, 'Rebuilt.'), user('user-inflight-correction-1-runtime', 'Again'), live,
      user('user-queued-runtime', 'Next')
    ]
    const tail = [prompt, first, user('steer', 'Change'), second]
    const options = { keepPending: true, sameActiveTurn: true }

    const durable = { ...first, id: 'history-2', rowId: 2, interim: false, durableComplete: false,
      parts: [first.parts[1], first.parts[0]] }
    const stored = base.with(1, durable)
      .with(2, { ...base[2], id: 'history-5', rowId: 5 })
    const toolOnly = tail.with(1, { ...first, parts: first.parts.slice(0, 1) })
    // REST has the call/result, but the following prose is still projected.
    const storedCall = { ...assistantWithTool('history-2', '').parts[0], result: 'ok' }
    const split = base.toSpliced(1, 0, { ...durable, parts: [storedCall] })
    persistInFlightTurnState(journalState({ messages: tail, streamId: second.id }))
    vi.runAllTimers()
    const serialized = readInFlightTurnJournal('stored-1')!.messages
    expect(serialized[1].parts[0]).toMatchObject({ result: {}, completedAt: 42 })
    for (const owner of [base, stored, split]) {
      const snapshots = [tail.slice(0, 2), tail, toolOnly.slice(0, 2), toolOnly]
      if (owner !== base) { snapshots.push(serialized) }
      for (const saved of snapshots) {
        const result = mergeInFlightMessages(owner, saved, options)
        expect.soft(result.messages.map(chatMessageText)).toEqual(owner.map(chatMessageText))
        expect.soft(result.messages[1]).toMatchObject(owner === base ? { ...owner[1], parts: first.parts } : owner[1])
        expect.soft(result.messages.flatMap(row => row.parts).filter(part => part.type === 'tool-call'))
          .toEqual([first.parts[0]])
        expect.soft(result.streamId).toBe(live.id)
        expect.soft(mergeInFlightMessages(result.messages, saved, options)).toEqual(result)
      }
    }
  })

  beforeEach(() => {
    window.localStorage.clear()
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it.each([
    { sameActiveTurn: undefined, live: 'New image', expected: 'New image analysis' },
    { sameActiveTurn: true, live: 'Updated', expected: 'Updated' }
  ])('keeps corrected reply progress on resume: $live', ({ sameActiveTurn, live, expected }) => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const steer = user('steer', 'hurry up')
    const saved = assistantWithTool('saved', 'New image analysis')
    saved.parts.unshift({ type: 'reasoning', text: 'Checking the image' })
    const result = mergeInFlightMessages(
      [{ ...prompt, rowId: 1 }, { ...steer, rowId: 2 }, assistant('live', live, { pending: true })],
      [prompt, steer, saved],
      { keepPending: true, sameActiveTurn }
    )
    expect(result.messages.map(chatMessageText)).toEqual(['Look', 'hurry up', expected])
    expect(result.streamId).toBe('live')
    expect(result.messages.at(-1)).toMatchObject({
      id: 'live', pending: true, parts: [...saved.parts.slice(0, 2), { type: 'text', text: expected }]
    })
  })

  it('merges ordered snapshots without losing progress or duplicating stable identities', () => {
    let seed = 938
    const choose = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return seed > 0x7fffffff
    }
    for (let n = 0; n < 96; n++) {
      const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
      const active = choose()
      const corrected = choose()
      const rewrite = choose()
      const sameId = choose()
      const storedB = { ...user('dbB', 'B'), submissionId: choose() ? 'second' : undefined }
      const run = corrected ? [user('a', 'A'), { ...storedB, id: 'b' }, user('c', 'C')] : []
      const stored = corrected ? [storedB, user('dbC', 'C')] : []
      const live = assistantWithTool('assistant-stream-runtime', rewrite ? 'Updated reply' : 'New image', { pending: true })
      const saved = assistantWithTool(sameId ? live.id : 'saved', 'New image analysis')
      const checking = { type: 'reasoning' as const, text: 'Checking' }
      saved.parts[0] = { type: 'tool-call', toolName: 'terminal', toolCallId: 'tc-1', args: {} }
      saved.parts.unshift(checking)
      saved.parts.splice(2, 0, checking)
      const completed = { ...live.parts[0], result: 'done', completedAt: 100, isError: false }
      live.parts = [checking, completed, live.parts[1]]
      const preface = n % 2 ? [{ type: 'text' as const, text: 'preface' }] : []
      live.parts.unshift(...preface)
      saved.parts.unshift(...preface)
      const tail = [prompt, ...run, saved, ...(choose() ? [user('user-queued-runtime', 'Next')] : [])]
      const options = { sameActiveTurn: active, keepPending: true }
      const merged = mergeInFlightMessages([prompt, ...stored, live], tail, options)
      const replies = merged.messages.filter(m => m.role === 'assistant')
      const ambiguous = corrected && !active && rewrite && sameId
      if (ambiguous) {
        expect.soft(replies.map(chatMessageText)).toEqual([saved, live].map(chatMessageText))
      } else if (!rewrite || active || !corrected) {
        expect.soft(replies).toHaveLength(1)
        expect.soft(replies[0].parts.slice(preface.length, preface.length + 3)).toEqual([checking, completed, checking])
      }
      if (active && corrected) {
        expect.soft(merged.messages.slice(0, 4).map(chatMessageText)).toEqual(['Look', 'A', 'B', 'C'])
      }
      expect.soft(merged.streamId).toBe(live.id)
      expect.soft(merged.messages.at(-1)?.parts).toContainEqual(completed)
      const replay = mergeInFlightMessages(merged.messages, tail, options)
      expect.soft(replay).toEqual(merged)
      if (corrected) {
        const final = assistant('final', 'New image analysis', { rowId: 23, durableComplete: true })
        const next = { ...user('next', ['B', 'C'][n % 2]), submissionId: n % 3 ? 'later-send' : undefined }
        const history = [prompt, ...stored, final, next, live]
        expect.soft(mergeInFlightMessages(history, tail).messages).toEqual(history)

        // A steer can also follow an already streamed segment. Exercise the
        // write path: the nearest user alone cannot identify this turn.
        const segment = assistant('inflight-assistant-segment-0-runtime', 'First.', { interim: true })
        const steer = user('user-inflight-correction-0-runtime', chatMessageText(next))
        const messages = [prompt, segment, steer, saved]
        persistInFlightTurnState(journalState({ messages, streamId: saved.id }))
        vi.advanceTimersByTime(400)
        expect.soft(readInFlightTurnJournal('stored-1')?.messages[0]).toEqual(prompt)
        const later = [
          prompt,
          assistant('db-start', 'First.', { rowId: 21, durableComplete: [undefined, false][n % 2] }),
          { ...steer, id: 'db-steer', rowId: 22 },
          final,
          next,
          assistant(live.id, 'New answer', { pending: true })
        ]
        expect.soft(recoverInFlightTurnJournal('stored-1', later, { keepPending: true }).messages).toEqual(later)
      }
    }
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const progress = assistantWithTool('saved', '')
    const dump = assistant('live', 'thinking chatter\nRan terminal', { pending: true })
    const result = mergeInFlightMessages([prompt, dump], [prompt, user('a', 'A'), progress], { sameActiveTurn: true })
    expect(chatMessageText(result.messages.at(-1)!)).toBe('')
    const open = mergeInFlightMessages([prompt, dump], [prompt, progress], { sameActiveTurn: true, keepPending: true })
    expect(chatMessageText(open.messages.at(-1)!)).toBe('')
    expect(open.messages.at(-1)?.parts).toContainEqual(progress.parts[0])
  })

  it('anchors repeated corrections on the latest stored occurrence on REST fallback', async () => {
    const { recoverFallbackInFlightTurn } = await import('@/app/session/hooks/use-session-actions/fallback-journal-recovery')
    const prompt = user('user-00000000-0000-0000-0000-000000000001', 'Look')
    const messages = [prompt, user('a', 'A'), user('b', 'B'), user('a2', 'A'), assistant('assistant-stream-1', 'reply')]
    persistInFlightTurnState(journalState({ messages }))
    vi.advanceTimersByTime(400)
    const base = [prompt, user('dbA', 'A'), user('dbB', 'B')]
    const result = await recoverFallbackInFlightTurn('stored-1', null, { messages: [] }, base, () => true, () => base)
    expect(result.messages.map(chatMessageText)).toEqual(['Look', 'A', 'B', 'A', 'reply'])
  })

  it('keeps divergent snapshots separate without active confirmation', () => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const result = mergeInFlightMessages(
      [{ ...prompt, rowId: 1 }, assistant('live', 'Updated', { pending: true })],
      [prompt, user('steer', 'hurry up'), assistantWithTool('saved', 'New image analysis')],
      { keepPending: true }
    )
    expect(result.messages.map(chatMessageText)).toEqual(['Look', 'New image analysis', 'Updated'])
    expect(result.messages[1]).toMatchObject({ pending: false, parts: [{ type: 'tool-call' }, { type: 'text' }] })
    expect(result.streamId).toBe('live')
  })

  it.each(['Updated', 'Original continued'])('keeps folded progress once alongside %s', text => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const saved = assistantWithTool('saved', 'Original')
    const live = assistantWithTool('live', text, { pending: true })
    saved.parts.unshift({ type: 'reasoning', text: 'Checking' })
    live.parts.unshift({ type: 'reasoning', text: 'Checking' })
    live.parts.push({ type: 'tool-call', toolCallId: 'tc-2', toolName: 'search', args: {} })
    const result = mergeInFlightMessages([prompt, live], [prompt, user('steer', 'first'), saved], {
      sameActiveTurn: true, keepPending: true
    })
    expect(result.messages.at(-1)?.parts).toEqual(live.parts)
  })

  it.each(['first', 'second'])('restores an earlier missing correction (%s) before a stored one', first => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const second = user('stored', 'second')
    const result = mergeInFlightMessages(
      [prompt, second, assistant('live', 'reply', { pending: true })],
      [prompt, user('missing', first), user('local', 'second'), assistant('saved', 'reply')],
      { sameActiveTurn: true, keepPending: true }
    )
    expect(result.messages.map(m => m.id)).toEqual(['prompt', 'missing', 'stored', 'live'])
  })

  it('matches stored corrections in order when the final correction repeats an earlier one', () => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const result = mergeInFlightMessages(
      [prompt, user('dbA', 'A'), user('dbB', 'B'), assistant('live', 'reply', { pending: true })],
      [prompt, user('a1', 'A'), user('b', 'B'), user('a2', 'A'), assistant('saved', 'reply')],
      { sameActiveTurn: true, keepPending: true }
    )
    expect(result.messages.map(m => m.id)).toEqual(['prompt', 'dbA', 'dbB', 'a2', 'live'])
    expect(result.streamId).toBe('live')
  })

  it.each(['Original continued', 'Updated'])('extends reasoning in place on resume: %s', text => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const saved = assistantWithTool('saved', 'Original')
    const live = assistantWithTool('live', text, { pending: true })
    const reasoning = appendReasoningPart([], 'Checking')
    saved.parts.unshift(...reasoning)
    live.parts.unshift(...appendReasoningPart(reasoning, ' the image'))
    const result = mergeInFlightMessages([prompt, live], [prompt, user('steer', 'first'), saved], {
      sameActiveTurn: true, keepPending: true
    })
    expect(result.messages.at(-1)?.parts).toEqual(live.parts)
  })

  it('aligns repeated corrections inside a stored run without skipping the middle row', () => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const result = mergeInFlightMessages(
      [prompt, user('dbA', 'A'), user('dbB', 'B'), user('dbC', 'C'), assistant('live', 'reply', { pending: true })],
      [prompt, user('a1', 'A'), user('b', 'B'), user('a2', 'A'), user('c', 'C'), assistant('saved', 'reply')],
      { sameActiveTurn: true, keepPending: true }
    )
    expect(result.messages.map(m => m.id)).toEqual(['prompt', 'dbA', 'dbB', 'a2', 'dbC', 'live'])
  })

  it('recovers a split batch exactly like its consolidated prompt', () => {
    const first = { ...user('first', 'A'), submissionId: 'one' }
    const second = { ...user('second', 'B'), submissionId: 'two' }
    const batch = { ...user('batch', 'A B'), submissionId: 'one', submissionIds: ['one', 'two'] }
    const resume = (users: ChatMessage[]) => mergeInFlightMessages(
      [batch, assistant('live', 'Updated', { pending: true })], [...users, assistant('saved', 'Original analysis')]
    )
    expect(resume([first, second])).toEqual(resume([batch]))
  })

  it('keeps equal reasoning from different parents', () => {
    const prompt = { ...user('prompt', 'Look'), submissionId: 'first-send' }
    const saved = assistant('saved', 'Original')
    const live = assistant('live', 'Updated', { pending: true })
    saved.parts.unshift({ type: 'reasoning', text: 'Checking', parentId: 'A' })
    live.parts.unshift({ type: 'reasoning', text: 'Checking', parentId: 'B' })
    const result = mergeInFlightMessages([prompt, live], [prompt, user('steer', 'first'), saved], {
      sameActiveTurn: true, keepPending: true
    })
    expect(result.messages.at(-1)?.parts).toEqual([saved.parts[0], ...live.parts])
  })

  // A redirect inserts its correction as a second user row directly before the
  // live reply, so the turn opens with a RUN of user rows. Journaling only back
  // to the nearest one lost the prompt that actually started the turn — the
  // vanishing user bubble.
  it('journals the whole user run, not just the correction', () => {
    persistInFlightTurnState({
      awaitingResponse: false,
      busy: true,
      messages: [
        user('user-1', 'remove the session counts'),
        user('user-2', 'hurry up'),
        assistant('assistant-stream-1', 'Moving.', { pending: true })
      ],
      storedSessionId: 'stored-redirect',
      streamId: 'assistant-stream-1',
      turnStartedAt: Date.now()
    })
    vi.advanceTimersByTime(400)

    const journaled = readInFlightTurnJournal('stored-redirect')?.messages ?? []

    expect(journaled.map(message => message.parts.map(part => (part as { text: string }).text).join(''))).toEqual([
      'remove the session counts',
      'hurry up',
      'Moving.'
    ])
  })

  it('still stops at an assistant boundary so prior turns are not journaled', () => {
    persistInFlightTurnState({
      awaitingResponse: false,
      busy: true,
      messages: [
        user('user-old', 'an earlier turn'),
        assistant('assistant-old', 'an earlier answer'),
        user('user-1', 'the live prompt'),
        assistant('assistant-stream-1', 'Moving.', { pending: true })
      ],
      storedSessionId: 'stored-boundary',
      streamId: 'assistant-stream-1',
      turnStartedAt: Date.now()
    })
    vi.advanceTimersByTime(400)

    const journaled = readInFlightTurnJournal('stored-boundary')?.messages ?? []

    expect(journaled.map(message => message.id)).toEqual(['user-1', 'assistant-stream-1'])
  })
})

describe('purgeInFlightTurnJournals', () => {
  it("clears a busy session's journaled tail from localStorage (delete must reach the local copy)", () => {
    persistInFlightTurnState(journalState())
    vi.advanceTimersByTime(400)

    expect(readInFlightTurnJournal('stored-1')?.messages.length).toBeGreaterThan(0)

    purgeInFlightTurnJournals(['stored-1'])

    expect(readInFlightTurnJournal('stored-1')).toBeNull()
    expect(window.localStorage.getItem(sessionStorageKey('stored-1'))).toBeNull()
  })

  it('drains every id it is given, not just the stored tip', () => {
    persistInFlightTurnState(journalState({ storedSessionId: 'stored-tip' }))
    persistInFlightTurnState(journalState({ storedSessionId: 'lineage-root' }))
    vi.advanceTimersByTime(400)

    purgeInFlightTurnJournals(['stored-tip', 'lineage-root', null, undefined])

    expect(readInFlightTurnJournal('stored-tip')).toBeNull()
    expect(readInFlightTurnJournal('lineage-root')).toBeNull()
  })

  it('drops a pending throttled write so the tail cannot land after the purge', () => {
    persistInFlightTurnState(journalState())

    expect(window.localStorage.getItem(sessionStorageKey('stored-1'))).toBeNull()

    purgeInFlightTurnJournals(['stored-1'])
    vi.advanceTimersByTime(400)

    expect(window.localStorage.getItem(sessionStorageKey('stored-1'))).toBeNull()
    expect(readInFlightTurnJournal('stored-1')).toBeNull()
  })
})
