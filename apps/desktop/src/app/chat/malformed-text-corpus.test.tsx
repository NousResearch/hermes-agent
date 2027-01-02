import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { clearOwnedSpeechTurnsForTests, useAutoSpeakReplies } from '@/app/chat/composer/hooks/use-auto-speak-replies'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import {
  type ChatMessage,
  type ChatMessagePart,
  chatMessageText,
  lastTextPartText,
  mergeFinalAssistantText,
  partsText,
  textFromUnknown,
  toChatMessages,
  withStringText
} from '@/lib/chat-messages'
import { withoutCoveredAssistantPrefix } from '@/lib/chat-messages/coverage'
import { createClientSessionState, toRuntimeMessage } from '@/lib/chat-runtime'
import {
  persistInFlightTurnState,
  readInFlightTurnJournal,
  resetInFlightTurnJournalStateForTests
} from '@/lib/inflight-turn-journal'
import { clearSpokenRepliesForTests } from '@/lib/spoken-reply'
import { loadTranscriptTail, saveTranscriptTail } from '@/store/transcript-tail-cache'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import type { SessionMessage } from '@/types/hermes'

vi.mock('@/lib/voice-playback', async original => ({
  ...(await original<object>()),
  playSpeechText: vi.fn(async () => true)
}))

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  window.localStorage.clear()
  $autoSpeakReplies.set(false)
  clearSpokenRepliesForTests()
  clearOwnedSpeechTurnsForTests()
  resetInFlightTurnJournalStateForTests()
})

// `text` is typed string. These are the shapes a stale or corrupt payload can put there instead:
// every JSON kind, plus an object no implicit string conversion can read.
const SHAPES: [string, unknown][] = [
  ['a number', 42],
  ['null', null],
  ['an object', { rigBroken: true }],
  ['a list', ['first', 'second']],
  ['an object that cannot be joined', { toString: 'x' }]
]

const SID = 'session-1'

const part = (type: 'reasoning' | 'text', text: unknown) => ({ type, text }) as ChatMessagePart

const row = (id: string, role: ChatMessage['role'], ...parts: ChatMessagePart[]): ChatMessage => ({ id, parts, role })

const proseOf = (messages: readonly ChatMessage[]): unknown[] =>
  messages.flatMap(message =>
    message.parts.flatMap(item => (item.type === 'text' || item.type === 'reasoning' ? [item.text as unknown] : []))
  )

const allText = (messages: readonly ChatMessage[]) => proseOf(messages).every(text => typeof text === 'string')

/** Journal a running turn the way a commit past the write throttle does: inside the commit itself,
 *  before the new state is published. A throw here is a throw out of the session-state write. */
function journalRunningTurn(...messages: ChatMessage[]) {
  const state = {
    awaitingResponse: false,
    busy: true,
    messages,
    storedSessionId: 'stored-1',
    streamId: 'live',
    turnStartedAt: 1
  }

  const clock = vi.spyOn(performance, 'now')

  clock.mockReturnValue(0)
  persistInFlightTurnState(state)
  clock.mockReturnValue(60_000)
  persistInFlightTurnState(state)
  clock.mockRestore()
}

const journaled = () => readInFlightTurnJournal('stored-1')?.messages ?? []

describe('malformed text is made text once, where it enters the chat', () => {
  it.each(SHAPES)('a stored reply whose reasoning is %s hydrates to text', (_name, shape) => {
    for (const field of ['reasoning', 'reasoning_content', 'display_reasoning']) {
      const [reply] = toChatMessages([
        { content: 'reply', [field]: shape, role: 'assistant' }
      ] as unknown as SessionMessage[])

      expect(allText([reply])).toBe(true)

      // What reconciles a reopened chat against the rows it already shows, and a final against its draft.
      const shown = row('shown', 'assistant', part('reasoning', 'earlier thought'), part('text', 'reply'))

      expect(() => withoutCoveredAssistantPrefix([reply], [shown])).not.toThrow()
      expect(() => mergeFinalAssistantText(reply.parts, 'a different final')).not.toThrow()

      // Converted once at hydration: each later render hands the same parts on and serializes nothing.
      const serialized = vi.spyOn(JSON, 'stringify')

      for (let render = 0; render < 30; render += 1) {
        expect(toRuntimeMessage(reply).content).toBe(reply.parts)
      }

      expect(serialized).toHaveBeenCalledTimes(0)
      serialized.mockRestore()
    }
  })

  it.each(SHAPES)('a cached transcript holding %s is read back as text', (_name, shape) => {
    saveTranscriptTail('stored-1', [
      row('cached', 'assistant', part('reasoning', shape), part('text', shape), part('text', 'kept'))
    ])

    const cached = loadTranscriptTail('stored-1') ?? []

    expect(cached).toHaveLength(1)
    expect(allText(cached)).toBe(true)
  })

  it.each(SHAPES)('a reply sealed and finished over a row holding %s settles as text', async (_name, shape) => {
    const live = { ...row('live', 'assistant', part('reasoning', shape), part('text', shape)), pending: true }

    const states = new Map([
      [
        SID,
        {
          ...createClientSessionState(),
          busy: true,
          messages: [row('u', 'user', part('text', 'ask')), live],
          streamId: 'live'
        }
      ]
    ])

    const stream = renderMessageStream(SID, { states })

    await act(() =>
      stream.handleEvent({ payload: { text: 'sealed answer' }, session_id: SID, type: 'message.interim' })
    )
    await act(() =>
      stream.handleEvent({ payload: { text: 'final answer' }, session_id: SID, type: 'message.complete' })
    )

    expect(allText(stream.state().messages)).toBe(true)
    expect(stream.state().messages.some(message => message.pending)).toBe(false)
  })

  // A row put in the store some other way is still raw. Its plain text is read by listeners that run
  // inside the store write itself, so a throw there fails the write, not one message's render.
  it.each(SHAPES)('a stored row holding %s reads as plain text, also from the auto-speak listener', (_name, shape) => {
    const shown = textFromUnknown(shape)
    const reply = row('reply', 'assistant', part('reasoning', 'private'), part('text', 'said'), part('text', shape))

    $autoSpeakReplies.set(true)
    const $messages = atom<ChatMessage[]>([])

    // The selector use-composer-voice.ts hands this hook.
    const pendingReply = () => {
      const last = $messages.get().findLast(message => message.role === 'assistant' && !message.hidden)
      const text = last ? chatMessageText(last).trim() : ''

      return last && text ? { id: last.id, pending: false, segmentText: lastTextPartText(last), text } : null
    }

    renderHook(
      () =>
        useAutoSpeakReplies({
          conversationActive: false,
          failureLabel: 'read-aloud failed',
          markSpoken: () => {},
          pendingReply,
          sessionId: SID
        }),
      {
        wrapper: ({ children }) => (
          <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>
        )
      }
    )

    expect(() => act(() => $messages.set([reply]))).not.toThrow()

    // The text parts only, each as text: never the reasoning, `[object Object]` or a comma-joined list.
    expect(partsText(reply.parts)).toBe(`said${shown}`)
    expect(lastTextPartText(reply)).toBe(shown.trim() || 'said')
  })

  it.each(SHAPES)('a running turn holding %s beside a valid reply is journaled as text', (_name, shape) => {
    const ask = row('u', 'user', part('text', 'ask'))
    const live = row('live', 'assistant', part('reasoning', shape), part('text', shape), part('text', 'valid reply'))

    expect(() => journalRunningTurn(ask, live)).not.toThrow()

    expect(journaled().map(message => message.id)).toEqual(['u', 'live'])
    expect(proseOf(journaled())).toEqual(['ask', textFromUnknown(shape), textFromUnknown(shape), 'valid reply'])
  })

  it.each(SHAPES)('a turn the journal cannot take (%s) leaves the last good snapshot', (_name, shape) => {
    const progress = row('live', 'assistant', part('text', 'first progress'))

    journalRunningTurn(row('u', 'user', part('text', 'ask')), progress)

    // The prompt's text is the key recovery joins on: one that is not text is no key, so nothing is written.
    expect(() => journalRunningTurn(row('u', 'user', part('text', shape)), progress)).not.toThrow()
    expect(proseOf(journaled())).toEqual(['ask', 'first progress'])

    // A part the journal cannot read at all (here a tool call with no name beside the bad text).
    const nameless = { args: {}, type: 'tool-call' } as unknown as ChatMessagePart
    const broken = row('live', 'assistant', nameless, part('text', shape), part('text', 'later progress'))

    expect(() => journalRunningTurn(row('u', 'user', part('text', 'ask')), broken)).not.toThrow()
    expect(proseOf(journaled())).toEqual(['ask', 'first progress'])
  })

  it('well-formed parts keep their array, and a healthy part beside a malformed one keeps its object', () => {
    const healthy = [part('reasoning', 'thinking'), part('text', 'reply')]

    expect(withStringText(healthy)).toBe(healthy)
    expect(toRuntimeMessage({ id: 'ok', parts: healthy, role: 'assistant' }).content).toBe(healthy)

    const mixed = withStringText([part('reasoning', { thought: 1 }), healthy[1]])

    expect(mixed[1]).toBe(healthy[1])
    expect(mixed[0]).toEqual({ text: '{"thought":1}', type: 'reasoning' })
  })
})
