import { describe, expect, it } from 'vitest'

import { extendRefreshPageToOverlap, graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import {
  preserveLocalPendingTurnMessages,
  reconcileDurableHistory
} from '@/app/session/hooks/use-session-actions/utils'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

/**
 * #162028: while a turn runs, a refresh whose newest page does not anchor at the
 * front of the window goes through the stored-id merge. Rows the window drew
 * live with no stored id were re-appended after the fresh tail even when the
 * page held them, so an earlier answer and the running prompt drew again at the
 * bottom of the transcript. Two ways the window holds such rows: the backend
 * stores the prompt without a send id, and a finished turn's receipt names no
 * final row (its reply bubble keeps no stored id) while the page starts inside
 * that turn.
 */

const at = (id: number) => 1_000 + id

const user = (id: number, text: string): SessionMessage =>
  ({ id, role: 'user', content: text, timestamp: at(id) }) as SessionMessage

const narration = (id: number, call: string): SessionMessage =>
  ({
    id,
    role: 'assistant',
    content: '',
    timestamp: at(id),
    tool_calls: [{ id: call, type: 'function', function: { name: 'terminal', arguments: '{"command":"echo"}' } }]
  }) as SessionMessage

const tool = (id: number, call: string): SessionMessage =>
  ({ id, role: 'tool', content: 'ok', tool_call_id: call, tool_name: 'terminal', timestamp: at(id) }) as SessionMessage

const answer = (id: number, text: string): SessionMessage =>
  ({ id, role: 'assistant', content: text, timestamp: at(id) }) as SessionMessage

/** A tool-heavy turn: the prompt, `rounds` tool rounds, then the answer. */
const turn = (first: number, tag: string, rounds: number): SessionMessage[] => [
  user(first, `${tag} prompt`),
  ...Array.from({ length: rounds }, (_, round) => [
    narration(first + 1 + round * 2, `${tag}-${round}`),
    tool(first + 2 + round * 2, `${tag}-${round}`)
  ]).flat(),
  answer(first + 1 + rounds * 2, `${tag} answer`)
]

const count = (messages: ChatMessage[], needle: string) =>
  messages.filter(message => chatMessageText(message).includes(needle)).length

/** Every tool card on screen, by call id. */
const toolCards = (messages: ChatMessage[]) =>
  messages.flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))

/** Each of the turn's tool cards is drawn exactly once. */
const expectEachCardOnce = (merged: ChatMessage[], rows: SessionMessage[]) => {
  const cards = toolCards(merged)

  for (const call of rows.flatMap(row => ((row.tool_calls ?? []) as { id: string }[]).map(c => c.id))) {
    expect(
      cards.filter(id => id === call),
      call
    ).toHaveLength(1)
  }
}

const liveCall = (toolCallId: string) => ({
  type: 'tool-call' as const,
  toolCallId,
  toolName: 'terminal',
  args: { command: 'echo' } as never,
  argsText: '{"command":"echo"}',
  result: 'ok',
  completedAt: 2_000
})

/** The send and the streaming reply of the running turn, as the live stream drew them. */
const runningTurn = (text: string): ChatMessage[] => [
  { id: 'user-sub-live', role: 'user', parts: [{ type: 'text', text }], timestamp: at(100), attachmentRefs: [] },
  { id: 'assistant-stream-1', role: 'assistant', pending: true, parts: [{ type: 'text', text: 'working on it' }] }
]

/**
 * A finished turn the window watched live, settled by its completion receipt. Without
 * `final_assistant_row_id` the reply bubble keeps no stored id; the prompt is bound.
 */
const watchedTurn = (rows: SessionMessage[], tag: string, finalRow: boolean): ChatMessage[] => {
  const ids = rows.map(row => row.id as number)
  const last = ids[ids.length - 1]

  const calls = rows
    .flatMap(row => (row.role === 'assistant' ? ((row.tool_calls ?? []) as { id: string }[]) : []))
    .map(call => call.id)

  return [
    {
      id: `user-${tag}`,
      role: 'user',
      parts: [{ type: 'text', text: String(rows[0].content) }],
      timestamp: at(ids[0]),
      attachmentRefs: [],
      rowId: ids[0]
    },
    {
      id: `assistant-${tag}`,
      role: 'assistant',
      pending: false,
      completedAt: at(last),
      durableComplete: finalRow,
      persistedTurn: {
        row_ids: ids,
        complete: finalRow,
        user_row_id: ids[0],
        user_row_ids: [ids[0]],
        ...(finalRow ? { final_assistant_row_id: last } : {})
      } as never,
      ...(finalRow ? { rowId: last } : {}),
      parts: [
        ...calls.map(liveCall),
        { type: 'text', text: `${tag} answer`, ...(finalRow ? { sourceRowId: last } : {}) }
      ]
    }
  ]
}

const compositions = {
  // use-background-sync's sessions.changed / post-turn reads.
  'a background refresh': (page: ChatMessage[], window: ChatMessage[]) =>
    preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, window), window),
  // The warm reopen of the chat (use-session-actions' session.activate branch).
  'a warm reopen': (page: ChatMessage[], window: ChatMessage[]) =>
    reconcileDurableHistory(graftRefreshedTailOntoBackfill(page, window), window)
}

const older = turn(1, 'old-a', 2) // rows 1..6
const watched = turn(7, 'old-b', 6) // rows 7..20: longer than the page reaches back
const next = turn(21, 'old-c', 1) // rows 21..24
const PROMPT = 'old-d prompt'
const stored = user(25, PROMPT)
// The newest page starts inside old-b and shares old-c's prompt with the window.
const page = (rows: SessionMessage[] = watched) => toChatMessages([...rows.slice(5), ...next, stored])

describe('a mid-turn refresh against rows the window drew live (#162028)', () => {
  describe.each(Object.entries(compositions))('through %s', (_label, refresh) => {
    it('draws the running prompt once when its stored row carries no send id', () => {
      // The earlier turns were watched live and settled by complete receipts.
      const window = [
        ...toChatMessages(older),
        ...watchedTurn(watched, 'old-b', true),
        ...watchedTurn(next, 'old-c', true),
        ...runningTurn(PROMPT)
      ]

      const merged = refresh(page(), window)

      expect(count(merged, PROMPT)).toBe(1)
      expect(count(merged, 'old-b answer')).toBe(1)
      expect(count(merged, 'working on it')).toBe(1)
      expect(merged.findIndex(m => chatMessageText(m).includes(PROMPT))).toBeLessThan(
        merged.findIndex(m => chatMessageText(m).includes('working on it'))
      )
    })

    it('keeps a live send whose words match a prompt the window already holds', () => {
      // The same words were sent before (old-c); this send has no row on the page yet.
      const repeat = turn(21, PROMPT.replace('prompt', '').trim(), 1)
      const window = [...toChatMessages([...older, ...watched, ...repeat]), ...runningTurn(PROMPT)]
      const merged = refresh(toChatMessages([...watched.slice(5), ...repeat]), window)

      expect(count(merged, PROMPT)).toBe(2)
      expect(merged.at(-2)?.id).toBe('user-sub-live')
    })

    it('draws an earlier answer once when its receipt names no final row and the page starts inside its turn', () => {
      const window = [
        ...toChatMessages(older),
        ...watchedTurn(watched, 'old-b', false),
        ...watchedTurn(next, 'old-c', true),
        ...runningTurn(PROMPT)
      ]

      const merged = refresh(page(), window)

      expect(count(merged, 'old-b answer')).toBe(1)
      expect(count(merged, 'old-b prompt')).toBe(1)
      expect(count(merged, 'old-c answer')).toBe(1)
      expect(count(merged, PROMPT)).toBe(1)
      // In order: old-b, old-c, then the running prompt and its stream.
      const at = (text: string) => merged.findIndex(m => chatMessageText(m).includes(text))

      expect(at('old-b prompt')).toBeLessThan(at('old-b answer'))
      expect(at('old-b answer')).toBeLessThan(at('old-c prompt'))
      expect(at('old-c answer')).toBeLessThan(at(PROMPT))
      expect(merged.at(-1)?.id).toBe('assistant-stream-1')
      // The tool cards of old-b's rows before the page boundary stay on screen.
      expectEachCardOnce(merged, [...watched, ...next])
    })

    it('keeps the live answer when its reply never stored', () => {
      // The final answer failed to store: the receipt and the page end on old-b's last tool row.
      const unstored = watched.slice(0, -1)

      const window = [
        ...toChatMessages(older),
        ...watchedTurn(unstored, 'old-b', false),
        ...watchedTurn(next, 'old-c', true),
        ...runningTurn(PROMPT)
      ]

      const merged = refresh(page(unstored), window)
      const at = (text: string) => merged.findIndex(m => chatMessageText(m).includes(text))

      expect(count(merged, 'old-b answer')).toBe(1)
      expect(at('old-b answer')).toBeLessThan(at('old-c prompt'))
      expectEachCardOnce(merged, [...unstored, ...next])
    })

    // Shared window for the same-words cases: old-b cut by the boundary, old-c stored.
    const settled = () => [
      ...toChatMessages(older),
      ...watchedTurn(watched, 'old-b', false),
      ...watchedTurn(next, 'old-c', true)
    ]

    it('keeps the running prompt when an earlier unbound send of the same words is the one the page stores', () => {
      // An earlier "continue" stopped before any receipt bound it; the running "continue"
      // has no row yet. The page stores only the earlier one.
      const window: ChatMessage[] = [
        ...settled(),
        {
          id: 'user-sub-old',
          role: 'user',
          parts: [{ type: 'text', text: 'continue' }],
          timestamp: at(25),
          attachmentRefs: []
        },
        {
          id: 'assistant-stopped',
          role: 'assistant',
          interrupted: true,
          parts: [liveCall('stopped-call'), { type: 'text', text: 'partial' }]
        },
        {
          id: 'user-sub-live',
          role: 'user',
          parts: [{ type: 'text', text: 'continue' }],
          timestamp: at(100),
          attachmentRefs: []
        },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [{ type: 'text', text: 'working on it' }]
        },
        {
          id: 'user-sub-next',
          role: 'user',
          parts: [{ type: 'text', text: 'queued follow-up' }],
          timestamp: at(101),
          attachmentRefs: []
        }
      ]

      const merged = refresh(
        toChatMessages([...watched.slice(5), ...next, user(25, 'continue'), answer(26, 'partial')]),
        window
      )

      expect(merged.some(m => m.id === 'user-sub-live')).toBe(true)
      // The earlier send's reply: the page draws its stored copy (row 26), the live one goes.
      expect(count(merged, 'partial')).toBe(1)
      expect(toolCards(merged)).toContain('stopped-call')
      expect(count(merged, 'continue')).toBe(2)
      expect(count(merged, 'working on it')).toBe(1)
      expect(count(merged, 'queued follow-up')).toBe(1)
      expect(merged.findIndex(m => m.id === 'user-sub-live')).toBeLessThan(
        merged.findIndex(m => chatMessageText(m).includes('working on it'))
      )
    })

    it('keeps an interrupted reply with its own prompt when the stored text extends it', () => {
      const window: ChatMessage[] = [
        ...settled(),
        { ...runningTurn('first')[0], id: 'user-first' },
        {
          id: 'assistant-stopped',
          role: 'assistant',
          interrupted: true,
          parts: [liveCall('stopped-call'), { type: 'text', text: 'partial' }]
        },
        ...runningTurn('second')
      ]
      const merged = refresh(
        toChatMessages([
          ...watched.slice(5),
          ...next,
          user(25, 'first'),
          answer(26, 'partial continued'),
          user(27, 'second')
        ]),
        window
      )
      expect(toolCards(merged)).toContain('stopped-call')
      expect(merged.slice(-4).map(chatMessageText)).toEqual(['first', 'partial continued', 'second', 'working on it'])
    })

    it.each([true, false])('pairs a receiptless reply by its bound prompt (narration: %s)', narrated => {
      const sent = toChatMessages([next[0]])
      const step: ChatMessage = {
        id: 'i1',
        role: 'assistant',
        interim: true,
        parts: [{ type: 'text', text: 'Checking' }, liveCall('shared')]
      }
      const final: ChatMessage = {
        id: 'f',
        role: 'assistant',
        pending: false,
        parts: [{ type: 'text', text: 'answer c' }]
      }
      const window = [
        ...toChatMessages(older),
        ...watchedTurn(watched, 'old-b', false),
        ...sent,
        ...(narrated ? [step] : []),
        final,
        ...runningTurn(PROMPT)
      ]
      const rows = narrated ? [{ ...narration(22, 'shared'), content: 'Checking' }, tool(23, 'shared')] : []
      const merged = refresh(
        toChatMessages([...watched.slice(5), next[0], ...rows, answer(24, 'answer c'), stored]),
        window
      )
      expect(count(merged, 'answer c')).toBe(1)
      expect(merged.slice(-2).map(chatMessageText)).toEqual([PROMPT, 'working on it'])
      expect(toolCards(merged).filter(id => id === 'shared')).toHaveLength(narrated ? 1 : 0)
    })

    it('keeps a just-sent prompt with no reply drawn yet after an earlier paired send', () => {
      const window: ChatMessage[] = [
        ...settled(),
        {
          id: 'user-sub-old',
          role: 'user',
          parts: [{ type: 'text', text: 'continue' }],
          timestamp: at(25),
          attachmentRefs: []
        },
        { id: 'assistant-stopped', role: 'assistant', interrupted: true, parts: [{ type: 'text', text: 'partial' }] },
        {
          id: 'user-sub-live',
          role: 'user',
          parts: [{ type: 'text', text: 'continue' }],
          timestamp: at(100),
          attachmentRefs: []
        }
      ]

      const merged = refresh(
        toChatMessages([...watched.slice(5), ...next, user(25, 'continue'), answer(26, 'partial')]),
        window
      )

      expect(merged.some(m => m.id === 'user-sub-live')).toBe(true)
      expect(count(merged, 'continue')).toBe(2)
      expect(count(merged, 'partial')).toBe(1)
    })

    it('keeps the running prompt when the page reaches back to an older send of the same words', () => {
      // The window was opened at old-c; the page reaches further back and holds an old
      // "continue" (rows 15..16) the window never drew. The running "continue" has no row yet.
      const window = [...toChatMessages(next), ...runningTurn('continue')]
      const merged = refresh(toChatMessages([user(15, 'continue'), answer(16, 'old reply'), ...next]), window)

      expect(merged.some(m => m.id === 'user-sub-live')).toBe(true)
      expect(count(merged, 'continue')).toBe(2)
      expect(count(merged, 'working on it')).toBe(1)
    })

    it('keeps pending answer text after a silent stored tool step', () => {
      const stream = runningTurn('continue')
      stream[1].parts.unshift(liveCall('one-call'))
      const tail = toChatMessages([
        ...watched.slice(5),
        ...next,
        user(25, 'continue'),
        narration(26, 'one-call'),
        tool(27, 'one-call')
      ])
      const merged = refresh(tail, [...settled(), ...stream])

      expect(count(merged, 'working on it')).toBe(1)
      expect(toolCards(merged).filter(id => id === 'one-call')).toHaveLength(1)
      expect(count(merged, 'continue')).toBe(1)
    })

    it.each(['working on it', 'working', ''])(
      'reconciles stored step %s before an identical queued follow-up',
      content => {
        const stream = runningTurn('continue')
        stream[1].parts.unshift(liveCall('one-call'))
        const queued = { ...stream[0], id: 'user-sub-next' }
        const step = { ...narration(26, 'one-call'), content, reasoning: 'thinking' }
        const tail = toChatMessages([...watched.slice(5), ...next, user(25, 'continue'), step, tool(27, 'one-call')])
        const merged = refresh(tail, [...settled(), ...stream, queued])
        for (const result of [merged, refresh(tail, merged)]) {
          expect(result.slice(-3).map(chatMessageText)).toEqual(['continue', 'working on it', 'continue'])
          expect(toolCards(result).filter(id => id === 'one-call')).toHaveLength(1)
          expect(count(result, 'continue')).toBe(2)
          expect(result.at(-1)?.id).toBe(queued.id)
        }
      }
    )

    it('keeps a narrated reply with the earlier send that owns it', () => {
      const window: ChatMessage[] = [
        ...settled(),
        { ...runningTurn('first')[0], id: 'user-first' },
        { id: 'i1', role: 'assistant', interim: true, parts: [{ type: 'text', text: 'Checking' }, liveCall('shared')] },
        { id: 'f', role: 'assistant', pending: false, parts: [{ type: 'text', text: 'result' }] },
        ...runningTurn('second')
      ]
      const page = toChatMessages([
        ...watched.slice(5),
        ...next,
        user(25, 'first'),
        { ...narration(26, 'shared'), content: 'Checking' },
        tool(27, 'shared'),
        answer(28, 'result'),
        user(29, 'second')
      ])
      const merged = refresh(page, window)
      expect(count(merged, 'result')).toBe(1)
      expect(toolCards(merged).filter(id => id === 'shared')).toHaveLength(1)
      expect(merged.slice(-2).map(chatMessageText)).toEqual(['second', 'working on it'])
    })

    it('keeps a queued follow-up with the same words as the running prompt', () => {
      const window: ChatMessage[] = [
        ...settled(),
        ...runningTurn('continue'),
        {
          id: 'user-sub-next',
          role: 'user',
          parts: [{ type: 'text', text: 'continue' }],
          timestamp: at(101),
          attachmentRefs: []
        }
      ]

      const merged = refresh(toChatMessages([...watched.slice(5), ...next, user(25, 'continue')]), window)

      // The stored running prompt and the queued one: twice, in order, stream between.
      expect(count(merged, 'continue')).toBe(2)
      expect(count(merged, 'working on it')).toBe(1)
      expect(merged.findIndex(m => chatMessageText(m).includes('working on it'))).toBeLessThan(
        merged.findLastIndex(m => chatMessageText(m).includes('continue'))
      )
      expect(merged.at(-1)?.id).toBe('user-sub-next')
    })
  })
})

describe('a turn the page cut at its boundary keeps the window bubble (#162028)', () => {
  // old-b's reply never stored: the page's copy of the turn is a tool-only fold with no stored id.
  const unstored = watched.slice(0, -1)

  it('takes the fresh tool result even when the live answer already holds the call', () => {
    const live = watchedTurn(watched, 'old-b', true)
    live[1].parts = live[1].parts.map(part =>
      part.type === 'tool-call' && part.toolCallId === 'old-b-5'
        ? { ...part, result: undefined, completedAt: undefined }
        : part
    )
    const window = [...live, ...watchedTurn(next, 'old-c', true)]
    const merged = graftRefreshedTailOntoBackfill(page(), window)
    const actual = merged.flatMap(m => m.parts).find(part => part.type === 'tool-call' && part.toolCallId === 'old-b-5')

    expect(actual).toMatchObject({ result: 'ok' })
    expectEachCardOnce(merged, [...watched, ...next])
  })

  it('keeps call arguments and failure state when a refresh begins with its result', () => {
    const live = watchedTurn(watched, 'old-b', true)
    live[1].parts = live[1].parts.map(part =>
      part.type === 'tool-call' && part.toolCallId === 'old-b-2' ? { ...part, isError: true } : part
    )
    const tail = toChatMessages([...watched.slice(6), ...next])
    const merged = graftRefreshedTailOntoBackfill(tail, [...live, ...toChatMessages(next)])
    const call = merged.flatMap(m => m.parts).find(part => part.type === 'tool-call' && part.toolCallId === 'old-b-2')

    expect(call).toMatchObject({ args: { command: 'echo' }, isError: true })
    expect(call).not.toHaveProperty('unpairedStoredToolResult', true)
    expectEachCardOnce(merged, [...watched, ...next])
  })

  it('joins a tool result split across the two pages fetched for a refresh', async () => {
    const first = toChatMessages(next.slice(0, 2))
    const extended = await extendRefreshPageToOverlap(toChatMessages(next.slice(2)), first, async () => first)

    expectEachCardOnce(extended, next)
    expect(extended.flatMap(row => row.parts).find(part => part.type === 'tool-call')?.result).toBe('ok')
    expect(count(extended, 'old-c answer')).toBe(1)
  })

  it('keeps a tool-only fold carrying a card the live bubble does not hold', () => {
    const window = [...watchedTurn(unstored, 'old-b', false), ...toChatMessages(next)]
    const extra = [narration(19, 'other-call'), tool(20, 'other-call')]
    const merged = graftRefreshedTailOntoBackfill(toChatMessages([...unstored.slice(5), ...extra, ...next]), window)

    expect(toolCards(merged)).toContain('other-call')
    expect(count(merged, 'old-b answer')).toBe(1)
  })

  it.each(['stored', 'live', 'missing'])('keeps a %s reply once across two changing page boundaries', mode => {
    // Each page starts on a different silent tool call. Only the answer has a text row.
    const rows = watched.map(row => (row.tool_calls ? { ...row, reasoning: 'checking' } : row))
    const previous = mode === 'stored' ? toChatMessages(rows) : watchedTurn(rows, 'old-b', mode === 'live')

    if (mode === 'missing') {
      delete previous[1].persistedTurn
    }

    let window = [...toChatMessages(older), ...previous, ...watchedTurn(next, 'old-c', true)]

    for (const start of [5, 7, 7, rows.length - 1]) {
      const tail = toChatMessages([...rows.slice(start), ...next])
      window = graftRefreshedTailOntoBackfill(tail, window)
      expect(window.map(chatMessageText).filter(Boolean)).toEqual([
        'old-a prompt',
        'old-a answer',
        'old-b prompt',
        'old-b answer',
        'old-c prompt',
        'old-c answer'
      ])
      expectEachCardOnce(window, [...watched, ...next])
    }
  })

  it('retires the unbound tool reply only if its own prompt, cards and answer are stored', () => {
    const earlier = watched.map(row => (row.tool_calls ? { ...row, reasoning: 'checking' } : row))
    const last = watchedTurn(next, 'old-c', false)
    delete last[1].persistedTurn
    const window = [...toChatMessages(earlier), ...last]
    const page = toChatMessages([...earlier.slice(5), ...next])
    const merged = graftRefreshedTailOntoBackfill(page, window)
    expect(count(merged, 'old-c answer')).toBe(1)
    expectEachCardOnce(merged, [...earlier, ...next])

    const incomplete = toChatMessages([...earlier.slice(5), ...next.slice(0, -1)])
    expect(count(graftRefreshedTailOntoBackfill(incomplete, window), 'old-c answer')).toBe(1)
  })

  it('does not bind a different answer with the same words or discard an unpersisted reply', () => {
    const previous = watchedTurn(watched, 'old-b', false)
    delete previous[1].persistedTurn
    const window = [...previous, ...watchedTurn(next, 'old-c', true)]
    const unrelated = turn(7, 'other', 6).slice(5, -1)
    const tail = toChatMessages([...unrelated, answer(20, 'old-b answer'), ...next])
    const merged = graftRefreshedTailOntoBackfill(tail, window)
    expect(count(merged, 'old-b answer')).toBe(2)
    expectEachCardOnce(merged, [...watched, ...unrelated, ...next])
  })

  it('keeps identical replies with reused call ids on their own turns', () => {
    const first = watchedTurn(watched, 'old-b', false)
    delete first[1].persistedTurn
    const prior = first.map((row, index) => ({ ...row, id: 'earlier-' + index, rowId: index ? undefined : 1 }))
    const window = [...prior, ...watchedTurn(watched, 'old-b', false), ...toChatMessages(next)]
    const merged = graftRefreshedTailOntoBackfill(page(), window)
    expect(merged[1].id).toBe(prior[1].id)
    expect(count(merged, 'old-b answer')).toBe(2)
  })

  it('keeps the bubble when the page anchors on a row the window holds after an earlier prefix', () => {
    // graft's prefix branch: the page's first stored row (old-c's prompt, 21) is one the window
    // holds after an earlier prefix (old-a, then old-b's live bubble).
    const held = watchedTurn(unstored, 'old-b', false)
    held[1].parts = held[1].parts.map(part =>
      part.type === 'tool-call' && part.toolCallId === 'old-b-5'
        ? { ...part, result: undefined, completedAt: undefined }
        : part
    )
    const window = [...toChatMessages(older), ...held, ...toChatMessages(next)]
    const merged = graftRefreshedTailOntoBackfill(toChatMessages([...unstored.slice(5), ...next]), window)
    const at = (text: string) => merged.findIndex(m => chatMessageText(m).includes(text))

    expectEachCardOnce(merged, [...unstored, ...next])
    expect(
      merged.flatMap(m => m.parts).find(part => part.type === 'tool-call' && part.toolCallId === 'old-b-5')
    ).toMatchObject({ result: 'ok' })
    expect(count(merged, 'old-b answer')).toBe(1)
    expect(count(merged, 'old-c prompt')).toBe(1)
    expect(at('old-b prompt')).toBeLessThan(at('old-b answer'))
    expect(at('old-b answer')).toBeLessThan(at('old-c prompt'))
    expect(at('old-c prompt')).toBeLessThan(at('old-c answer'))
  })
})
