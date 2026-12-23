import type { PersistedTurn } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { windowOrder, withStrays } from '@/app/chat/transcript-settled-turns'
import {
  preserveLocalPendingTurnMessages,
  reconcileDurableHistory
} from '@/app/session/hooks/use-session-actions/utils'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

/**
 * #162028: an old answer drew again below the newest prompt. The window held the reply
 * as it streamed; an in-place compaction then re-inserted the turn under fresh ids, so
 * the refreshed page shared no address with it.
 */

const row = (id: number, role: SessionMessage['role'], content: string, extra: Partial<SessionMessage> = {}) =>
  ({ id, role, content, timestamp: 1_000 + id, ...extra }) as SessionMessage

/** A stored turn: the prompt, `rounds` narrated tool rounds, the answer. */
const turn = (first: number, tag: string, rounds = 2): SessionMessage[] => [
  row(first, 'user', `${tag} prompt`, { display_metadata: { submission_id: tag } as never }),
  ...Array.from({ length: rounds }, (_, n) => [
    row(first + 1 + n * 2, 'assistant', `${tag} step ${n}.`, {
      tool_calls: [{ id: `${tag}-${n}`, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    }),
    row(first + 2 + n * 2, 'tool', 'ok', { tool_call_id: `${tag}-${n}`, tool_name: 'terminal' })
  ]).flat(),
  row(first + 1 + rounds * 2, 'assistant', `${tag} answer`)
]

const card = (id: string) => ({
  type: 'tool-call' as const,
  toolCallId: id,
  toolName: 'terminal',
  args: {} as never,
  argsText: '{}',
  result: 'ok'
})

/**
 * The same turn as the stream drew it: one bubble per narrated step, then the answer,
 * each opening with the step before's tool card. The receipt names the stored rows but,
 * unless a case says so, not the final one.
 */
const watched = (rows: SessionMessage[], tag: string, receipt: null | Partial<PersistedTurn> = {}): ChatMessage[] => {
  const steps = rows.filter(r => r.role === 'tool').length

  return [
    {
      id: `user-${tag}`,
      role: 'user',
      parts: [{ type: 'text', text: `${tag} prompt` }],
      ...(receipt ? { rowId: rows[0].id } : {})
    },
    ...Array.from({ length: steps }, (_, n): ChatMessage => ({
      id: `assistant-stream-${tag}-${n}`,
      role: 'assistant',
      interim: false,
      parts: [...(n ? [card(`${tag}-${n - 1}`)] : []), { type: 'text', text: `${tag} step ${n}.` }]
    })),
    {
      id: `assistant-stream-${tag}`,
      role: 'assistant',
      pending: false,
      ...(receipt ? { persistedTurn: { row_ids: rows.map(r => r.id as number), complete: false, ...receipt } } : {}),
      ...(receipt?.final_assistant_row_id ? { rowId: receipt.final_assistant_row_id } : {}),
      parts: [card(`${tag}-${steps - 1}`), { type: 'text', text: `${tag} answer` }]
    }
  ]
}

const running = (tag: string): ChatMessage[] => [
  { id: `user-${tag}`, role: 'user', parts: [{ type: 'text', text: `${tag} prompt` }] },
  { id: `assistant-stream-${tag}`, role: 'assistant', pending: true, parts: [{ type: 'text', text: 'working on it' }] }
]

/** Compaction keeps `rows` but stores them again under ids from `first` on. */
const resaved = (rows: SessionMessage[], first: number) => rows.map((r, n) => ({ ...r, id: first + n }))

const compositions = {
  'a background refresh': (page: ChatMessage[], window: ChatMessage[]) =>
    preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, window), window),
  'a warm reopen': (page: ChatMessage[], window: ChatMessage[]) =>
    reconcileDurableHistory(graftRefreshedTailOntoBackfill(page, window), window)
}

/** Prompts and answers in the order they draw, however the bubbles fold. */
const drawn = (messages: ChatMessage[]) =>
  messages
    .filter(message => !message.hidden)
    .flatMap(message => chatMessageText(message).match(/\w+ (?:prompt|answer)|working on it/g) ?? [])

const summary = (id: number) => row(id, 'user', 'summary', { display_kind: 'hidden' })

describe.each(Object.entries(compositions))('finished turns the window drew live, through %s', (_label, refresh) => {
  // The page starts inside turn z, as the newest page of a long chat does, and shares turn a.
  const z = turn(1, 'z')
  const a = turn(7, 'a')
  const b = turn(13, 'b')

  it.each([
    ['names no final row', {}],
    ['is missing', null]
  ])('keeps the old answer above the running prompt after a compaction when the receipt %s', (_case, receipt) => {
    const window = [...toChatMessages([...z, ...a]), ...watched(b, 'b', receipt), ...running('c')]
    const page = toChatMessages([
      ...z.slice(3),
      ...a,
      summary(30),
      ...resaved(b, 31),
      row(50, 'user', 'c prompt', { display_metadata: { submission_id: 'c' } as never })
    ])

    expect(drawn(refresh(page, window))).toEqual([
      'z prompt',
      'z answer',
      'a prompt',
      'a answer',
      'b prompt',
      'b answer',
      'c prompt',
      'working on it'
    ])
  })

  it('keeps the page order when a compacted row holds an old slot under a new id', () => {
    const c = turn(19, 'c')
    const window = [...toChatMessages([...z, ...a, ...b]), ...watched(c, 'c', { final_assistant_row_id: 24 })]
    // Turn b's prompt was stored again as row 90 and still reads at its old place.
    const page = toChatMessages([...z.slice(3), ...a, { ...b[0], id: 90 }, ...b.slice(1), ...c])

    expect(drawn(refresh(page, window))).toEqual([
      'z prompt',
      'z answer',
      'a prompt',
      'a answer',
      'b prompt',
      'b answer',
      'c prompt',
      'c answer'
    ])
  })

  it('keeps a re-saved prompt above its reply when the page is too new to hold either', () => {
    const c = turn(19, 'c')
    const window = [...toChatMessages([...z, { ...a[0], id: 90 }, ...a.slice(1), ...b, ...c]), ...running('d')]
    const page = toChatMessages([
      ...c,
      row(91, 'user', 'd prompt', { display_metadata: { submission_id: 'd' } as never })
    ])

    expect(drawn(refresh(page, window))).toEqual([
      'z prompt',
      'z answer',
      'a prompt',
      'a answer',
      'b prompt',
      'b answer',
      'c prompt',
      'c answer',
      'd prompt',
      'working on it'
    ])
  })

  it('keeps a finished answer the page was read too early to hold', () => {
    const window = [...toChatMessages([...z, ...a]), ...watched(b, 'b', null)]
    const page = toChatMessages([...z.slice(3), ...a, ...b.slice(0, -1)])

    expect(drawn(refresh(page, window)).filter(text => text === 'b answer')).toHaveLength(1)
  })

  it('keeps an answer that never stored directly after its own turn', () => {
    const c = turn(40, 'c')
    const window = [...toChatMessages([...z, ...a]), ...watched(b, 'b', null), ...toChatMessages(c)]
    const page = toChatMessages([...z.slice(3), ...a, summary(30), ...resaved(b.slice(0, -1), 31), ...c])

    expect(drawn(refresh(page, window))).toEqual([
      'z prompt',
      'z answer',
      'a prompt',
      'a answer',
      'b prompt',
      'b answer',
      'c prompt',
      'c answer'
    ])
  })

  it('keeps a reply newer than the page', () => {
    const window = [...toChatMessages([...z, ...a]), ...watched(b, 'b', { final_assistant_row_id: 18 })]
    // Read before the turn's last rows were stored.
    const page = toChatMessages([...z.slice(3), ...a, ...b.slice(0, 3)])

    expect(drawn(refresh(page, window)).filter(text => text === 'b answer')).toHaveLength(1)
  })

  it('draws a turn longer than the page once when the page starts inside it', () => {
    const long = turn(13, 'long', 8)
    const window = [...toChatMessages([...z, ...a]), ...watched(long, 'long', null), ...running('c')]
    const page = toChatMessages([
      ...long.slice(9),
      row(60, 'user', 'c prompt', { display_metadata: { submission_id: 'c' } as never })
    ])

    expect(drawn(refresh(page, window))).toEqual([
      'z prompt',
      'z answer',
      'a prompt',
      'a answer',
      'long prompt',
      'long answer',
      'c prompt',
      'working on it'
    ])
  })
})

describe('withStrays', () => {
  const [anchor, next] = toChatMessages([row(1, 'assistant', 'a answer'), row(2, 'user', 'b prompt')])
  const reply: ChatMessage = {
    id: 'assistant-stream-a',
    role: 'assistant',
    parts: [{ type: 'text', text: 'unstored' }]
  }

  it('finds the row a merge step rebuilt', () => {
    expect(withStrays([{ ...anchor }, next], new Map([[anchor, [reply]]])).map(m => m.id)).toEqual([
      anchor.id,
      reply.id,
      next.id
    ])
  })

  it('never drops a reply whose row is gone', () => {
    expect(withStrays([next], new Map([[anchor, [reply]]]))).toContain(reply)
  })
})

describe('windowOrder', () => {
  const ids = (...rows: number[]) =>
    rows.map(rowId => ({ id: `m${rowId}`, role: 'user', parts: [], rowId }) as ChatMessage)

  it('does not let an old row glued on below newer ones pull them up', () => {
    expect([...windowOrder(ids(10, 50, 91, 50))]).toEqual([])
  })
})
