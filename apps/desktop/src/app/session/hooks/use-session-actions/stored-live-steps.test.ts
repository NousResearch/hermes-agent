import { expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { type ChatMessage, type ChatMessagePart, toChatMessages } from '@/lib/chat-messages'
import { mergeInFlightMessages } from '@/lib/inflight-turn-journal'
import type { SessionMessage } from '@/types/hermes'

import { withoutStoredLiveSteps } from './stored-live-steps'
import { overlayConcurrentMessageChanges, preserveLocalPendingTurnMessages } from './utils'

const LINE = 'Checking the next part.'

/** Each step is a line of text and its calls; a call with no result yet has no tool row. */
const step = (id: number, calls: string[], results: string[] = calls): SessionMessage[] => [
  {
    id,
    role: 'assistant',
    content: LINE,
    timestamp: id,
    tool_calls: calls.map(call => ({ id: call, type: 'function', function: { name: 'terminal', arguments: '{}' } }))
  },
  ...results.map((call, index) => ({
    id: id + index + 1,
    role: 'tool' as const,
    content: 'ok',
    tool_call_id: call,
    timestamp: id + index + 1
  }))
]

const prompt: SessionMessage = { id: 1, role: 'user', content: 'check the build', timestamp: 1 }

const call = (id: string, result?: string): ChatMessagePart =>
  ({ type: 'tool-call', toolCallId: id, toolName: 'terminal', args: {}, argsText: '{}', result }) as ChatMessagePart

const text = (value: string): ChatMessagePart => ({ type: 'text', text: value }) as ChatMessagePart

const live = (parts: ChatMessagePart[], extra: Partial<ChatMessage> = { pending: true }): ChatMessage => ({
  id: 'assistant-stream-1',
  role: 'assistant',
  parts,
  ...extra
})

const drawn = (messages: ChatMessage[]) =>
  messages.flatMap(message =>
    message.role === 'assistant'
      ? message.parts.map(part =>
          part.type === 'tool-call'
            ? `${part.toolCallId}${part.result === undefined ? ' running' : ''}`
            : part.type === 'text' && part.text.trim()
        )
      : []
  )

it.each([
  ['the running call', step(4, ['t2'], []), [call('t2')], ['t2 running']],
  ['a call and text typed after it', step(4, ['t2']), [call('t2', 'ok'), text('\n\nAll gr')], ['t2', 'All gr']],
  // Parallel calls get their rows together, so only the screen knows t2 ended.
  ['a result with no row yet', step(4, ['t2', 't3'], []), [call('t2', 'ok'), call('t3')], ['t2', 't3 running']]
])('draws a running turn once and loses nothing: %s', (_name, newest, parts, tail) => {
  const page = toChatMessages([prompt, ...step(2, ['t1']), ...newest])
  const earlier = toChatMessages([prompt, ...step(2, ['t1'])])
  const shown = [...earlier, live(parts)]
  const expected = [LINE, 't1', LINE, ...tail]

  expect(drawn(preserveLocalPendingTurnMessages(page, shown))).toEqual(expected)

  // The bubble streamed on while the page was being read.
  const before = [...earlier, live([text('Al')])]
  const composed = preserveLocalPendingTurnMessages(page, before)

  expect(drawn(overlayConcurrentMessageChanges(composed, before, shown))).toEqual(expected)
})

it('draws a long turn once when the refreshed page starts inside it', () => {
  // The send already has its row number, and the window still shows the turn's oldest steps.
  const steps = Array.from({ length: 6 }, (_, index) => step(2 + index * 2, [`t${index + 1}`])).flat()

  const shown = [
    ...toChatMessages([prompt, ...steps.slice(0, 8)]),
    live([text(LINE)], { interim: true }),
    { ...live([call('t5', 'ok'), text(LINE)], { interim: true }), id: 'assistant-stream-2' },
    { ...live([call('t6', 'ok'), text('All gr')]), id: 'assistant-stream-3' }
  ]

  const page = toChatMessages(steps.slice(4))
  const refreshed = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, shown), shown)
  const parts = drawn(refreshed)

  expect(parts.filter(part => String(part).startsWith('t'))).toEqual([
    ...new Set(parts.filter(part => String(part).startsWith('t')))
  ])
  expect(parts.slice(-5)).toEqual([LINE, 't5', LINE, 't6', 'All gr'])
})

it('never takes a repeated line or a reused call id for a stored step', () => {
  // The model says the same line at every step; the copy after t2 has no row yet.
  const page = toChatMessages([prompt, ...step(2, ['t1']), ...step(4, ['t2'])])
  const repeated = live([call('t2', 'ok'), text(LINE)])

  expect(drawn(withoutStoredLiveSteps([...page, repeated], [page[0], repeated]))).toEqual([
    LINE,
    't1',
    LINE,
    't2',
    LINE
  ])

  // Some providers count call ids from the start of every turn.
  const earlier = toChatMessages([{ ...prompt, content: 'an earlier prompt' }, ...step(2, ['t1'])])
  const shown = [{ id: 'user-new', role: 'user' as const, parts: [text('check the build')] }, live([call('t1')])]

  expect(drawn(withoutStoredLiveSteps([...earlier, ...shown], shown))).toEqual([LINE, 't1', 't1 running'])
  expect(drawn(withoutStoredLiveSteps([...earlier, ...shown], [...earlier, ...shown]))).toEqual([
    LINE,
    't1',
    't1 running'
  ])
})

it('drops a half sentence a reload saved once the store has the whole one, and only then', () => {
  const earlier = [prompt, ...step(2, ['t1'])]
  const saved = [...toChatMessages(earlier), live([text('Checking the ne')])]
  const reopened = (rows: SessionMessage[]) =>
    drawn(mergeInFlightMessages(toChatMessages(rows), saved, { keepPending: true }).messages)

  expect(reopened([...earlier, ...step(4, ['t2'])])).toEqual([LINE, 't1', LINE, 't2'])
  expect(reopened(earlier)).toEqual([LINE, 't1', 'Checking the ne'])
})
