import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { preserveLocalPendingTurnMessages } from '@/app/session/hooks/use-session-actions/utils'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

const user = (id: number, content: string): SessionMessage =>
  ({ id, role: 'user', content, message_uid: `uid-${content}`, timestamp: 1_000 + id }) as SessionMessage

const reply = (id: number, content: string): SessionMessage =>
  ({ id, role: 'assistant', content, message_uid: `uid-${content}`, timestamp: 1_000 + id }) as SessionMessage

/** Narration, its tool call and the result: two stored rows. */
const step = (id: number, content: string): SessionMessage[] => [
  {
    ...reply(id, content),
    tool_calls: [{ id: `call-${content}`, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
  } as SessionMessage,
  { id: id + 1, role: 'tool', content: 'ok', tool_call_id: `call-${content}`, timestamp: 1_001 + id } as SessionMessage
]

const lines = (messages: ChatMessage[]) =>
  messages.flatMap(message => message.parts.flatMap(part => (part.type === 'text' ? [part.text.trim()] : [])))

describe('a refreshed chat after a compaction saved kept messages under new row ids', () => {
  it('shows an opening exchange once when only its row ids changed', () => {
    const middle = [reply(5, 'first answer'), user(6, 'second ask'), reply(7, 'second answer')]
    const before = toChatMessages([user(1, 'first ask'), ...step(2, 'looking'), ...middle])
    const page = toChatMessages([user(20, 'first ask'), ...step(21, 'looking'), ...middle, user(30, 'third ask')])

    expect(lines(graftRefreshedTailOntoBackfill(page, before))).toEqual([
      'first ask',
      'looking',
      'first answer',
      'second ask',
      'second answer',
      'third ask'
    ])
  })

  it('replaces the live bubbles of a turn whose saved answer moved to a new row id', () => {
    const live = (id: string, text: string, extra: Partial<ChatMessage>): ChatMessage =>
      ({ id, role: 'assistant', parts: [{ type: 'text', text }], ...extra }) as ChatMessage

    const window: ChatMessage[] = [
      ...toChatMessages([user(1, 'old ask'), ...step(2, 'early'), ...step(4, 'later'), reply(6, 'old answer')]),
      { id: 'user-send', role: 'user', rowId: 7, parts: [{ type: 'text', text: 'long ask' }] } as ChatMessage,
      live('assistant-stream-1', 'step one', { interim: true }),
      live('assistant-stream-2', 'long answer', {
        rowId: 10,
        persistedTurn: {
          complete: false,
          final_assistant_row_id: 10,
          row_ids: [7, 8, 9, 10],
          submission_id: 'send',
          user_row_id: 7
        }
      } as Partial<ChatMessage>),
      { id: 'user-next', role: 'user', rowId: 21, parts: [{ type: 'text', text: 'next ask' }] } as ChatMessage
    ]

    // The page opens inside the older reply, so the rows merge by id instead of replacing the window.
    const page = toChatMessages([
      ...step(4, 'later'),
      reply(6, 'old answer'),
      user(7, 'long ask'),
      ...step(8, 'step one'),
      reply(20, 'long answer'),
      user(21, 'next ask'),
      reply(22, 'next answer')
    ])

    expect(lines(graftRefreshedTailOntoBackfill(page, window))).toEqual([
      'old ask',
      'early',
      'later',
      'old answer',
      'long ask',
      'step one',
      'long answer',
      'next ask',
      'next answer'
    ])
  })

  it('joins a long reply the page opens inside with the part the window holds', () => {
    const window = toChatMessages([user(1, 'ask'), ...step(2, 'one'), ...step(4, 'two'), ...step(6, 'three')])
    const page = toChatMessages([...step(4, 'two'), ...step(6, 'three'), ...step(8, 'four'), reply(10, 'answer')])

    expect(lines(graftRefreshedTailOntoBackfill(page, window))).toEqual([
      'ask',
      'one',
      'two',
      'three',
      'four',
      'answer'
    ])
  })
})

describe('a reconnect after a compaction saved only the end of a finished turn again', () => {
  it('does not leave that old answer below the newest prompt', () => {
    const oldAnswer = {
      id: 'assistant-stream-1',
      role: 'assistant',
      rowId: 6,
      parts: [{ type: 'text', text: 'old answer', sourceRowId: 6 }],
      persistedTurn: { complete: false, final_assistant_row_id: 6, row_ids: [3, 4, 5, 6], user_row_id: 3 }
    } as ChatMessage

    const page = toChatMessages([
      user(3, 'old ask'),
      ...step(4, 'step one'),
      reply(20, 'old answer'),
      user(21, 'new ask')
    ])
    const unsaved = { id: 'user-new', role: 'user', parts: [{ type: 'text', text: 'new ask' }] } as ChatMessage
    const window = [...toChatMessages([user(3, 'old ask')]), oldAnswer, unsaved]

    const shown = lines(preserveLocalPendingTurnMessages(page, window))

    expect(shown.filter(line => line === 'old answer')).toHaveLength(1)
    expect(shown.at(-1)).toBe('new ask')
  })
})

describe('a reply the provider cut off and continued', () => {
  const rows = [
    user(3, 'long ask'),
    ...step(4, 'one'),
    ...step(6, 'two'),
    reply(8, 'first half'),
    reply(10, 'second half')
  ]

  /** The live turn: its prompt, the narration sealed before each tool, then the joined answer. */
  const live = (rowIds: number[]) => {
    const bubble = (id: number, text: string, tool: string | undefined, extra: Partial<ChatMessage>) =>
      ({
        id: `assistant-stream-${id}`,
        role: 'assistant',
        parts: [
          ...(tool
            ? [{ type: 'tool-call', toolCallId: `call-${tool}`, toolName: 'terminal', args: {}, result: 'ok' }]
            : []),
          { type: 'text', text }
        ],
        ...extra
      }) as ChatMessage

    return [
      ...toChatMessages(rows.slice(0, 1)),
      bubble(1, 'one', undefined, { interim: true }),
      bubble(2, 'two', 'one', { interim: true }),
      bubble(3, 'first half second half', 'two', {
        persistedTurn: { complete: false, row_ids: rowIds, user_row_id: 3 }
      })
    ]
  }

  it('is not drawn again under its saved pieces', () => {
    const shown = lines(preserveLocalPendingTurnMessages(toChatMessages(rows), live([3, 4, 5, 6, 7, 8, 9, 10])))

    expect(shown).toEqual(['long ask', 'one', 'two', 'first half', 'second half'])
  })

  it('is not drawn again when other saved lines sit between its pieces', () => {
    const cut = [
      user(3, 'long ask'),
      reply(4, 'first half'),
      ...step(6, 'one'),
      ...step(8, 'two'),
      reply(10, 'second half')
    ]
    const shown = lines(preserveLocalPendingTurnMessages(toChatMessages(cut), live([3, 4, 5, 6, 7, 8, 9, 10])))

    expect(shown).toEqual(['long ask', 'first half', 'one', 'two', 'second half'])
  })

  it('stays on screen when only its tool steps were saved', () => {
    const shown = lines(preserveLocalPendingTurnMessages(toChatMessages(rows.slice(0, 5)), live([3, 4, 5, 6, 7])))

    expect(shown).toContain('first half second half')
  })
})

describe('a finished reply the refreshed page does not have', () => {
  const refresh = (page: ChatMessage[], held: ChatMessage[]) =>
    lines(preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, held), held))

  const live = (id: number, text: string, receipt: Partial<NonNullable<ChatMessage['persistedTurn']>>) =>
    ({
      id: `assistant-stream-${id}`,
      role: 'assistant',
      rowId: receipt.final_assistant_row_id,
      parts: [{ type: 'text', text, sourceRowId: receipt.final_assistant_row_id }],
      durableComplete: receipt.complete,
      persistedTurn: { complete: false, row_ids: [], ...receipt }
    }) as ChatMessage

  it.each([
    ['an earlier turn', 'All done.', 'other answer', false],
    ['an earlier turn, complete receipt', 'All done.', 'other answer', true],
    ['a later turn', 'first answer', 'I am not done.', false],
    ['a later turn, complete receipt', 'first answer', 'I am not done.', true],
    ['a later turn in the very same words', 'first answer', 'done.', false]
  ])('stays when its words only appear in %s', (_, first, later, complete) => {
    const held = [
      ...toChatMessages([user(1, 'ask'), reply(2, first), user(8, 'continue')]),
      live(1, 'done.', { complete, final_assistant_row_id: 10, row_ids: [8, 10], user_row_id: 8 })
    ]

    const page = toChatMessages([
      user(1, 'ask'),
      reply(2, first),
      user(8, 'continue'),
      user(11, 'again'),
      reply(12, later)
    ])

    expect(refresh(page, held).filter(line => line === 'done.')).toHaveLength(later === 'done.' ? 2 : 1)
  })

  it('stays when the page runs past its row without any copy of it', () => {
    const older = [user(1, 'older ask'), ...step(2, 'one'), ...step(4, 'two'), reply(6, 'older answer')]

    const held = [
      ...toChatMessages([...older, user(7, 'ask')]),
      {
        id: 'assistant-stream-1',
        role: 'assistant',
        interim: true,
        parts: [{ type: 'text', text: 'three' }]
      } as ChatMessage,
      live(2, 'Unique conclusion', { final_assistant_row_id: 10, row_ids: [7, 8, 9, 10], user_row_id: 7 }),
      ...toChatMessages([user(11, 'next ask')])
    ]

    const page = toChatMessages([
      ...older.slice(3),
      user(7, 'ask'),
      ...step(8, 'three'),
      user(11, 'next ask'),
      reply(12, 'next')
    ])
    const shown = refresh(page, held)

    expect(shown).toContain('Unique conclusion')
    expect(shown.indexOf('Unique conclusion')).toBeLessThan(shown.indexOf('next ask'))
  })

  it.each([false, true])('stays when only its first part was saved (with its tool card: %s)', withTool => {
    const rows = [user(1, 'ask'), ...step(2, 'Checking'), reply(4, 'First part')]
    const answer = live(3, 'First part plus an unsaved conclusion', { row_ids: [1, 2, 3, 4], user_row_id: 1 })
    const [, checking] = toChatMessages(rows.slice(0, 3))
    const tool = checking.parts.filter(part => part.type === 'tool-call')

    const held = [
      ...toChatMessages(rows.slice(0, 1)),
      {
        id: 'assistant-stream-2',
        role: 'assistant',
        interim: true,
        parts: [{ type: 'text', text: 'Checking' }]
      } as ChatMessage,
      withTool ? { ...answer, parts: [...tool, ...answer.parts] } : answer
    ]

    expect(refresh(toChatMessages(rows), held)).toContain('First part plus an unsaved conclusion')
  })
})
