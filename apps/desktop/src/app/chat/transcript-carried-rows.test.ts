import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill, mergeOlderTranscriptPage } from '@/app/chat/transcript-backfill'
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

describe('two saved lines under one uid', () => {
  const shared = (first: number) => [
    { ...reply(first, 'first line'), message_uid: 'shared' },
    { ...reply(first + 2, 'second line'), message_uid: 'shared' }
  ]
  const held = () => toChatMessages([user(1, 'old ask'), reply(2, 'old answer'), user(3, 'ask'), ...shared(4)])
  const next = [user(30, 'next')]

  it('are both followed to their own new row', () => {
    const page = toChatMessages([user(3, 'ask'), ...shared(24), ...next])

    expect(lines(graftRefreshedTailOntoBackfill(page, held()))).toEqual([
      'old ask',
      'old answer',
      'ask',
      'first line',
      'second line',
      'next'
    ])
  })

  it('leave no gap when the page opens on the second one', () => {
    const page = toChatMessages([shared(24)[1], ...next])

    // The page stands alone, so scrolling back reads the first line again.
    expect(graftRefreshedTailOntoBackfill(page, held())).toEqual(page)
  })
})

describe('a long reply the page opens inside', () => {
  const window = () =>
    toChatMessages([user(1, 'ask'), reply(2, 'answer'), ...hidden, ...step(4, 'one'), ...step(6, 'two')])
  const hidden = [{ ...user(3, 'go on'), display_kind: 'hidden' } as SessionMessage]

  it('stays the start of its own turn when a hidden prompt started it', () => {
    const first = toChatMessages([...step(6, 'two'), ...step(8, 'three')])
    const second = toChatMessages([...step(8, 'three'), ...step(10, 'four'), reply(12, 'end')])
    const shown = graftRefreshedTailOntoBackfill(second, graftRefreshedTailOntoBackfill(first, window()))

    expect(lines(shown)).toEqual(['ask', 'answer', 'one', 'two', 'three', 'four', 'end'])
    expect(shown.map(message => Boolean(message.afterHiddenPrompt))).toEqual([false, false, true])
  })

  it('keeps the whole tool result the window holds', () => {
    const page = toChatMessages([...step(6, 'two'), ...step(8, 'three'), reply(10, 'end')]).map(message => ({
      ...message,
      parts: message.parts.map(part =>
        part.type === 'tool-call' ? { ...part, result: 'o', resultTruncated: true } : part
      )
    })) as ChatMessage[]

    const card = graftRefreshedTailOntoBackfill(page, window())
      .flatMap(message => message.parts)
      .find(part => part.type === 'tool-call' && part.toolCallId === 'call-two')

    expect(card).not.toHaveProperty('resultTruncated')
  })
})

describe('the older versions of a regenerated answer', () => {
  const branchGroupId = 'branch:ask'

  it.each([
    [2, 0],
    [2, 1],
    [3, 0],
    [3, 1],
    [3, 2]
  ])('stay after a compaction: %i versions, number %i open', (count, open) => {
    const rows = [user(7, 'ask'), reply(8, 'version 0'), reply(9, 'version 1'), reply(10, 'version 2')].slice(
      0,
      count + 1
    )

    const held = toChatMessages([user(1, 'old ask'), reply(2, 'old'), ...rows]).map((message, index) =>
      index > 2 ? { ...message, branchGroupId, hidden: index - 3 !== open } : message
    )

    const newest = rows.at(-1)!
    const page = toChatMessages([
      user(1, 'old ask'),
      reply(2, 'old'),
      { ...rows[0], id: 20 },
      { ...newest, id: 21 },
      user(22, 'next')
    ] as SessionMessage[])
    let shown = held

    for (let refresh = 0; refresh < 2; refresh += 1) {
      shown = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, shown), shown)
      expect(lines(shown)).toEqual(['old ask', 'old', 'ask', ...rows.slice(1).map(row => row.content), 'next'])
      expect(lines(shown.filter(message => message.branchGroupId && !message.hidden))).toEqual([`version ${open}`])
    }
  })

  it('go with a live newest version the page holds under a new row', () => {
    const held = [
      ...toChatMessages([user(1, 'old ask'), ...step(2, 'one'), reply(4, 'old'), user(7, 'ask')]),
      { ...toChatMessages([reply(8, 'version 0')])[0], branchGroupId, hidden: true },
      { ...toChatMessages([reply(9, 'version 1')])[0], messageUid: undefined, branchGroupId },
      ...toChatMessages([user(10, 'next')])
    ].map(message => ({
      ...message,
      parts: message.parts.map(part => (message.rowId === 9 ? { ...part, sourceMessageUid: undefined } : part))
    })) as ChatMessage[]

    const page = toChatMessages([
      reply(4, 'old'),
      { ...user(7, 'ask'), id: 20 },
      reply(21, 'version 1'),
      { ...user(10, 'next'), id: 22 }
    ] as SessionMessage[])

    expect(lines(graftRefreshedTailOntoBackfill(page, held))).not.toContain('version 0')
  })
})

describe('a joined reply that is released', () => {
  const rows = [
    user(1, 'ask'),
    ...step(2, 'one'),
    ...step(4, ''),
    ...step(6, 'two'),
    ...step(8, 'three'),
    reply(10, 'end'),
    user(11, 'next'),
    reply(12, 'new')
  ]

  it.each([
    [7, 9],
    [9, 7],
    [9, 10]
  ])('is read back whole: a window of %i rows, a page of %i', (held, size) => {
    const page = toChatMessages(rows.slice(-size))
    const window = graftRefreshedTailOntoBackfill(page, toChatMessages(rows.slice(0, held)))
    const covered = window.slice(0, 2).reduce((sum, message) => sum + (message.serverRowSpan ?? 1), 0)

    expect(lines(window)).toEqual(['ask', 'one', 'two', 'three', 'end', 'next', 'new'])
    expect(covered).toBe(10)

    const readBack = mergeOlderTranscriptPage(window.slice(2), toChatMessages(rows.slice(0, covered)))

    expect(readBack).toEqual(toChatMessages(rows))
  })
})

describe('a live turn whose rows a compaction saved again', () => {
  const older = [user(1, 'old ask'), ...step(2, 'old'), ...step(4, 'mid'), reply(6, 'middle')]

  const bubble = (id: number, text: string, extra: Partial<ChatMessage> = {}) =>
    ({ id: `assistant-stream-${id}`, role: 'assistant', parts: [{ type: 'text', text }], ...extra }) as ChatMessage

  it('shows once when only its prompt has a uid to follow', () => {
    const persistedTurn = { complete: true, final_assistant_row_id: 10, row_ids: [9, 10], user_row_id: 9 }
    let shown = [
      ...toChatMessages([...older, user(9, 'ask')]),
      bubble(1, 'answer', { rowId: 10, durableComplete: true, persistedTurn } as Partial<ChatMessage>)
    ]
    const page = toChatMessages([
      ...older.slice(3),
      user(20, 'ask'),
      reply(21, 'answer'),
      user(22, 'next'),
      reply(23, 'new')
    ])

    for (let refresh = 0; refresh < 2; refresh += 1) {
      shown = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, shown), shown)
      expect(lines(shown)).toEqual(['old ask', 'old', 'mid', 'middle', 'ask', 'answer', 'next', 'new'])
    }
  })

  const persistedTurn = {
    complete: true,
    final_assistant_row_id: 14,
    row_ids: [7, 8, 9, 10, 11, 12, 13, 14],
    user_row_id: 7
  }

  /** A turn longer than the page, after a refresh gave its answer the stored row and left it its receipt. */
  const longTurn = () =>
    [
      ...toChatMessages([user(7, 'ask')]),
      bubble(1, 'one', { interim: true }),
      bubble(2, 'two', { interim: true, parts: [call('one'), { type: 'text', text: 'two' }] }),
      bubble(3, 'three', { interim: true, parts: [call('two'), { type: 'text', text: 'three' }] }),
      {
        ...toChatMessages([reply(14, 'end')])[0],
        persistedTurn,
        parts: [call('three'), ...toChatMessages([reply(14, 'end')])[0].parts]
      }
    ] as ChatMessage[]

  const call = (name: string) =>
    ({
      type: 'tool-call',
      toolCallId: `call-${name}`,
      toolName: 'terminal',
      args: {},
      result: 'ok'
    }) as ChatMessage['parts'][number]

  const calls = (messages: ChatMessage[]) =>
    messages.flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))

  it.each([
    ['at the end', []],
    ['above a turn that kept its older ids', [user(15, 'next'), reply(16, 'new')]]
  ])('shows each step of a turn longer than the page once, %s', (_, below) => {
    const page = toChatMessages([...step(22, 'two'), ...step(24, 'three'), reply(26, 'end'), ...below])
    let shown = [...longTurn(), ...toChatMessages(below)]

    for (let refresh = 0; refresh < 2; refresh += 1) {
      shown = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, shown), shown)
      expect(lines(shown)).toEqual(['ask', 'one', 'two', 'three', 'end', ...lines(toChatMessages(below))])
      expect(calls(shown)).toEqual(['call-one', 'call-two', 'call-three'])
    }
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

  const row = (id: number, role: string, content: string, extra: object = {}) =>
    ({ id, role, content, message_uid: `uid-${id}`, timestamp: 1_000 + id, ...extra }) as SessionMessage

  const typed = (display_kind: string) => [row(11, 'user', 'typed row', { display_kind })]

  const summary = row(11, 'user', '[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns', { display_kind: 'hidden' })

  it.each<[string, SessionMessage[]]>([
    ['a prompt', [user(11, 'again')]],
    ['a group room speaker', [row(11, 'user', '[Ben] what about this?')]],
    ['a finished background job', typed('process_complete')],
    ['finished background agents', typed('async_delegation_complete')],
    ['a heartbeat', typed('hidden')],
    ['a heartbeat from an older backend', [row(11, 'user', '[Background process p1 heartbeat #2 still running]')]],
    ['a compaction summary and a heartbeat', [summary, row(12, 'user', 'check in', { display_kind: 'hidden' })]],
    ['a heartbeat and a compaction summary', [...typed('hidden'), { ...summary, id: 12 }]],
    ['a resumed turn', typed('auto_continue')],
    ['a refused prompt', typed('content_refused')],
    ...['model_switch', 'personality_switch', 'plugin_card', 'failed_turn'].map(
      (display_kind): [string, SessionMessage[]] => [
        `a heartbeat and then a ${display_kind} notice`,
        [...typed('hidden'), row(12, 'user', 'notice', { display_kind })]
      ]
    )
  ])('stays when the same words only come after %s', (_, between) => {
    const saved = [user(7, 'ask'), ...step(8, 'looking')]
    const page = toChatMessages([...saved, ...between, reply(20, 'done.')])
    const interim = { ...live(1, 'looking', {}), interim: true, persistedTurn: undefined } as ChatMessage
    const answer = live(2, 'done.', { final_assistant_row_id: 10, row_ids: [7, 8, 9, 10], user_row_id: 7 })
    const older = [user(1, 'older ask'), ...step(2, 'one'), ...step(4, 'two'), reply(6, 'older answer')]
    const held = [...toChatMessages(saved.slice(0, 1)), interim, answer]
    // The page opens inside an older reply, so the rows merge by id.
    const overlapping = toChatMessages([...older.slice(3), ...saved, ...between, reply(20, 'done.')])

    for (const shown of [refresh(page, held), refresh(overlapping, [...toChatMessages(older), ...held])]) {
      expect(shown.filter(line => line === 'done.')).toHaveLength(2)
    }
  })

  it.each([
    ...['model_switch', 'personality_switch', 'plugin_card'].map((kind): [string, SessionMessage] => [
      `a ${kind} notice`,
      row(11, 'user', 'notice', { display_kind: kind })
    ]),
    ['a compaction summary', summary]
  ])('is replaced across %s in its turn', (_, between) => {
    const saved = [user(7, 'ask'), ...step(8, 'looking')]
    const page = toChatMessages([...saved, between, reply(20, 'done.')])
    const answer = live(1, 'done.', { final_assistant_row_id: 10, row_ids: [7, 8, 9, 10], user_row_id: 7 })

    expect(refresh(page, [...toChatMessages(saved), answer]).filter(line => line === 'done.')).toHaveLength(1)
  })

  it.each([
    ['no result', undefined, {}, 2],
    ['a shortened result', 'long', { resultTruncated: true }, 2],
    ['the whole result', 'long output', {}, 1]
  ])('with a tool result is replaced only by the whole of it: %s', (_, result, extra, copies) => {
    const saved = [user(7, 'ask'), ...step(8, 'looking')]

    const card = (value: unknown, more: object) => ({
      type: 'tool-call',
      toolCallId: 'call-looking',
      toolName: 'terminal',
      args: {},
      ...(value === undefined ? {} : { result: value }),
      ...more
    })

    const page = toChatMessages([...saved, reply(20, 'done.')]).map(message => ({
      ...message,
      parts: message.parts.map(part => (part.type === 'tool-call' ? card(result, extra) : part))
    })) as ChatMessage[]

    const answer = live(1, 'done.', { final_assistant_row_id: 10, row_ids: [7, 8, 9, 10], user_row_id: 7 })
    const whole = { ...answer, parts: [card('long output', {}), ...answer.parts] } as ChatMessage
    const shown = refresh(page, [...toChatMessages(saved.slice(0, 1)), whole])

    expect(shown.filter(line => line === 'done.')).toHaveLength(copies)
  })

  it('is replaced across its own steering message, not across one its receipt does not name', () => {
    const steered = [user(7, 'ask'), ...step(8, 'looking'), user(10, 'also this')]
    const page = toChatMessages([...steered, reply(20, 'done.')])

    const shown = (row_ids: number[]) =>
      refresh(page, [
        ...toChatMessages(steered),
        live(1, 'done.', { final_assistant_row_id: 11, row_ids, user_row_id: 7 })
      ]).filter(line => line === 'done.')

    expect(shown([7, 8, 9, 10, 11])).toHaveLength(1)
    expect(shown([7, 8, 9, 11])).toHaveLength(2)
  })

  it('stays beside a later hidden turn and a queued message this window drew itself', () => {
    const saved = [user(7, 'ask'), ...step(8, 'looking')]

    const held = [
      ...toChatMessages(saved),
      live(1, 'done.', { final_assistant_row_id: 10, row_ids: [7, 8, 9, 10], user_row_id: 7 }),
      {
        ...live(2, 'done.', { final_assistant_row_id: 12, row_ids: [11, 12], user_row_id: 11 }),
        afterHiddenPrompt: true
      },
      { id: 'user-queued-s', role: 'user', parts: [{ type: 'text', text: 'next' }] }
    ] as ChatMessage[]

    expect(refresh(toChatMessages([...saved, ...typed('hidden'), reply(12, 'done.')]), held)).toEqual([
      'ask',
      'looking',
      'done.',
      'done.',
      'next'
    ])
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
