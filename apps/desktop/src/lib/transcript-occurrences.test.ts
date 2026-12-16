// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import {
  mergeInFlightMessages,
  persistInFlightTurnState,
  readInFlightTurnJournal,
  recoverInFlightTurnJournal,
  resetInFlightTurnJournalStateForTests
} from '@/lib/inflight-turn-journal'
import type { SessionMessage } from '@/types/hermes'

const prompt: SessionMessage = { id: 1, role: 'user', content: 'Inspect each phase', timestamp: 1 }

const round = (id: number, text: string): SessionMessage[] => [
  {
    id,
    role: 'assistant',
    content: text,
    timestamp: id,
    tool_calls: [{ id: `tool-${id}`, type: 'function', function: { name: 'read_file', arguments: '{}' } }]
  },
  { id: id + 1, role: 'tool', content: 'result', timestamp: id + 1, tool_call_id: `tool-${id}` }
]

const assistantTexts = (rows: ChatMessage[]) => rows.filter(row => row.role === 'assistant').map(chatMessageText)

beforeEach(() => {
  vi.useFakeTimers()
  localStorage.clear()
  resetInFlightTurnJournalStateForTests()
})
afterEach(() => {
  resetInFlightTurnJournalStateForTests()
  localStorage.clear()
  vi.useRealTimers()
})

// Equal commentary across tool rounds is authored twice and must hydrate in
// step with the live stream. Only the provider echo folds: a final stop row
// re-sending the previous tool round's prose verbatim (d690e0220e).
it('hydrates repeated tool-round commentary but folds the stop-row echo', () => {
  const first = round(2, 'Status unchanged.')
  const second = round(4, 'Status unchanged.')
  const final: SessionMessage = { id: 6, role: 'assistant', content: 'Status unchanged.', timestamp: 6 }
  const messages = toChatMessages([prompt, ...first, ...second, final])
  const textParts = messages.flatMap(row => row.parts.filter(part => part.type === 'text'))

  expect(textParts.map(part => part.text)).toEqual(['Inspect each phase', 'Status unchanged.', 'Status unchanged.'])
  expect(textParts.at(-1)?.sourceRowId).toBe(6)
  expect(
    toChatMessages([prompt, ...first, ...second, { ...final, content: 'Done.' }])
      .flatMap(row => row.parts.filter(part => part.type === 'text'))
      .map(part => part.text)
  ).toEqual(['Inspect each phase', 'Status unchanged.', 'Status unchanged.', 'Done.'])
  expect(messages.at(-1)?.durableComplete).toBe(true)
  expect(toChatMessages([prompt, ...first, ...second]).at(-1)?.durableComplete).toBe(false)
  // The same physical row is not another authored occurrence.
  expect(assistantTexts(toChatMessages([prompt, ...first, first[0]]))).toEqual(['Status unchanged.'])
})

it('recovers only the uncommitted journal suffix until the complete reply becomes durable', () => {
  const stored = toChatMessages([prompt, ...round(2, 'Checking the file.')])

  const tail: ChatMessage = {
    id: 'assistant-stream-runtime',
    role: 'assistant',
    pending: true,
    parts: [{ type: 'text', text: 'The unfinished conclusion.' }]
  }

  const state = {
    storedSessionId: 'occurrence-session',
    busy: true,
    awaitingResponse: false,
    streamId: tail.id,
    turnStartedAt: 1000,
    messages: [...stored, tail]
  }

  persistInFlightTurnState(state)
  vi.advanceTimersByTime(400)

  const first = recoverInFlightTurnJournal(state.storedSessionId, stored)
  expect(first.caughtUp).toBe(false)
  expect(assistantTexts(first.messages)).toEqual(['Checking the file.', 'The unfinished conclusion.'])
  expect(first.streamId).toBeNull()
  // Publishing idle recovered state must not delete its only persistent copy.
  persistInFlightTurnState({ ...state, messages: first.messages, busy: false, streamId: null })
  vi.advanceTimersByTime(400)
  resetInFlightTurnJournalStateForTests()
  const reopened = recoverInFlightTurnJournal(state.storedSessionId, stored)
  expect(assistantTexts(reopened.messages)).toEqual(assistantTexts(first.messages))
  expect(readInFlightTurnJournal(state.storedSessionId)).not.toBeNull()

  const completed = toChatMessages([
    prompt,
    ...round(2, 'Checking the file.'),
    { id: 4, role: 'assistant', content: 'The unfinished conclusion. Now complete.', timestamp: 4 }
  ])

  expect(recoverInFlightTurnJournal(state.storedSessionId, completed).caughtUp).toBe(true)
  expect(readInFlightTurnJournal(state.storedSessionId)).toBeNull()
})

it('retires a rewritten journal prompt by durable identity after the transcript advances', () => {
  const base = toChatMessages([
    prompt,
    ...round(2, 'Checking the file.'),
    { id: 4, role: 'assistant', content: 'Done.', timestamp: 4 },
    { id: 5, role: 'user', content: 'The next question', timestamp: 5 },
    ...round(6, 'Still working.')
  ])

  const journaled: ChatMessage[] = [
    {
      id: 'user-inflight-old',
      rowId: prompt.id,
      role: 'user',
      attachmentRefs: ['@file:client-notes.txt'],
      parts: [{ type: 'text', text: 'The client-side prompt before rewriting' }]
    },
    {
      id: 'assistant-stream-old-sealed',
      role: 'assistant',
      interim: true,
      parts: [
        { type: 'text', text: 'Checking the file.' },
        { type: 'tool-call', toolCallId: 'tool-2', toolName: 'read_file', args: {} }
      ]
    },
    { id: 'assistant-stream-old-tail', role: 'assistant', pending: true, parts: [{ type: 'text', text: 'Done.' }] }
  ]

  persistInFlightTurnState({
    storedSessionId: 'advanced-session',
    messages: journaled,
    busy: true,
    awaitingResponse: false,
    streamId: journaled.at(-1)!.id,
    turnStartedAt: 1000
  })
  vi.advanceTimersByTime(400)

  const result = recoverInFlightTurnJournal('advanced-session', base, { keepPending: true })
  expect(result.caughtUp).toBe(true)
  expect(result.applied).toBe(false)
  expect(result.messages).toBe(base)
  expect(result.streamId).toBeNull()
  expect(readInFlightTurnJournal('advanced-session')).toBeNull()
  expect(recoverInFlightTurnJournal('advanced-session', base).messages).toBe(base)
})

it('preserves an unknown journal occurrence despite older matching prose or reused tool ids', () => {
  const base = toChatMessages([
    prompt,
    ...round(2, 'Checking the file.'),
    { id: 4, role: 'assistant', content: 'Done.', timestamp: 4 },
    { id: 5, role: 'user', content: 'The next question', timestamp: 5 },
    ...round(6, 'Still working.')
  ])

  for (const [toolCallId, conclusion, rowId] of [
    ['new-tool', 'Done.', undefined],
    ['tool-2', 'Done.', undefined],
    ['tool-2', 'An uncommitted conclusion', undefined],
    ['tool-2', 'Done.', 99]
  ] as const) {
    const tail: ChatMessage = {
      id: 'assistant-stream-new',
      role: 'assistant',
      rowId,
      pending: true,
      parts: [
        { type: 'text', text: 'Checking the file.' },
        { type: 'tool-call', toolCallId, toolName: 'read_file', args: {} },
        { type: 'text', text: conclusion }
      ]
    }

    const unknownPrompt: ChatMessage = {
      id: 'new-user',
      rowId: 99,
      role: 'user',
      parts: [{ type: 'text', text: prompt.content as string }]
    }

    const result = mergeInFlightMessages(base, [unknownPrompt, tail], { keepPending: true })
    expect(result.caughtUp).toBe(false)
    expect(result.messages.at(-1)?.parts).toEqual(tail.parts)
    expect(result.streamId).toBe(tail.id)
  }
})

it.each(['missing prompt', 'repeated prompt', 'no prompt'])(
  'does not clear an unknown journal occurrence by global text: %s',
  shape => {
    // The equal reply belongs to an OLDER turn; only the most recently
    // committed turn can prove a live journal row stale.
    const older = toChatMessages([
      prompt,
      { id: 2, role: 'assistant', content: 'Still working.', timestamp: 2 },
      { id: 3, role: 'user', content: 'And then?', timestamp: 3 },
      { id: 4, role: 'assistant', content: 'Done.', timestamp: 4 }
    ])

    const user: ChatMessage = {
      id: 'new-user',
      rowId: 5,
      role: 'user',
      parts: [{ type: 'text', text: shape === 'repeated prompt' ? 'Inspect each phase' : 'A new question' }]
    }

    const answer: ChatMessage = {
      id: 'assistant-stream-new',
      role: 'assistant',
      pending: true,
      parts: [{ type: 'text', text: 'Still working.' }]
    }

    persistInFlightTurnState({
      storedSessionId: 'repeated-session',
      messages: [...(shape === 'no prompt' ? [] : [user]), answer],
      busy: true,
      awaitingResponse: false,
      streamId: answer.id,
      turnStartedAt: 3000
    })
    vi.advanceTimersByTime(400)
    const recovered = recoverInFlightTurnJournal('repeated-session', older)
    expect(recovered.caughtUp).toBe(false)
    expect(assistantTexts(recovered.messages)).toEqual(['Still working.', 'Done.', 'Still working.'])
    expect(readInFlightTurnJournal('repeated-session')).not.toBeNull()
  }
)

it.each([true, false])('journal replay preserves sealed occurrences (live projection: %s)', hasLiveProjection => {
  const user = toChatMessages([prompt])[0]

  const sealed: ChatMessage = {
    id: 'assistant-stream-sealed',
    role: 'assistant',
    interim: true,
    pending: false,
    parts: [{ type: 'text', text: 'Checking.' }]
  }

  const live: ChatMessage = {
    id: 'assistant-stream-live',
    role: 'assistant',
    pending: true,
    parts: [{ type: 'text', text: 'Still working.' }]
  }

  const base = [user, sealed, live]
  const recovered = mergeInFlightMessages(hasLiveProjection ? base : base.slice(0, -1), base, { keepPending: true })
  expect(recovered.messages.map(row => row.id)).toEqual(base.map(row => row.id))
  expect(assistantTexts(recovered.messages)).toEqual(assistantTexts(base))
  expect(recovered.streamId).toBe(live.id)
})
