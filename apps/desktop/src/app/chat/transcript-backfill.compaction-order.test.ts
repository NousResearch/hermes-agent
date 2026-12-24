import { expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { extendRefreshPageToOverlap } from '@/app/chat/transcript-backfill-overlap'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

const row = (id: number, role: SessionMessage['role'], content: string, extra: Partial<SessionMessage> = {}) =>
  ({ id, role, content, timestamp: 1_000 + id, ...extra }) as SessionMessage

const live = (id: string, role: ChatMessage['role'], text: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role,
  parts: [{ type: 'text', text }],
  ...extra
})

const history = [row(10, 'user', 'first'), row(11, 'assistant', 'first answer')]
const later = [row(40, 'user', 'later'), row(41, 'assistant', 'later answer')]

// The window lost its stream while `long` ran, so it never got the receipt that binds that prompt to a row.
const window = [
  ...toChatMessages(history),
  live('user-send-long', 'user', 'long'),
  live('assistant-stream-1', 'assistant', 'early step', { interim: true }),
  live('user-send-later', 'user', 'later', { rowId: 40 }),
  live('assistant-stream-2', 'assistant', 'later answer', {
    rowId: 41,
    durableComplete: true,
    persistedTurn: { complete: true, user_row_id: 40, final_assistant_row_id: 41, row_ids: [40, 41] }
  })
]

const texts = (messages: ChatMessage[]) => messages.map(message => chatMessageText(message).trim())

it.each([
  { carrier: 'names its send', metadata: '{"submission_id":"send-long"}', leftover: [] },
  { carrier: 'stored before carriers named sends', metadata: undefined, leftover: ['long', 'early step'] }
])('keeps a request a compaction re-saved above every later turn ($carrier)', async ({ metadata, leftover }) => {
  // Compaction folded `long` into its summary: a newer row id at the request's old place, a page back.
  const carrier = row(30, 'user', 'long', { display_metadata: metadata })
  const newest = toChatMessages([row(21, 'assistant', 'long answer'), ...later])
  const whole = [...toChatMessages([...history, carrier]), ...newest]

  const page = await extendRefreshPageToOverlap(newest, window, async () => whole.slice(0, 3))
  const request = metadata ? ['long'] : []
  const expected = ['first', 'first answer', ...request, 'long answer', ...leftover, 'later', 'later answer']

  expect(texts(graftRefreshedTailOntoBackfill(page, window))).toEqual(expected)

  // A page that holds the carrier places it, and a later page that no longer reaches it keeps it there.
  const settled = graftRefreshedTailOntoBackfill(whole.slice(2), window)
  const placed = ['first', 'first answer', 'long', 'long answer', ...leftover, 'later', 'later answer']

  expect(texts(settled)).toEqual(placed)
  expect(
    texts(graftRefreshedTailOntoBackfill([...newest, ...toChatMessages([row(50, 'user', 'next')])], settled))
  ).toEqual([...placed, 'next'])
})

it('reads back to an unsaved request when a new segment renumbered every row', async () => {
  const older = toChatMessages([
    row(15, 'user', 'first'),
    row(16, 'assistant', 'first answer'),
    row(30, 'user', 'long', { display_metadata: '{"submission_id":"send-long"}' })
  ])

  const newest = toChatMessages([row(21, 'assistant', 'long answer')])

  expect(texts(await extendRefreshPageToOverlap(newest, window.slice(0, 4), async () => older))).toEqual([
    'first',
    'first answer',
    'long',
    'long answer'
  ])
})

it('keeps reading past the page that starts at the request until it reaches the rows on screen', async () => {
  const older = [[row(30, 'user', 'long', { display_metadata: '{"submission_id":"send-long"}' })], history]
  const newest = toChatMessages([row(31, 'assistant', 'long answer')])
  const held = window.slice(0, 3)
  const page = await extendRefreshPageToOverlap(newest, held, async () => toChatMessages(older.shift() ?? []))

  expect(texts(graftRefreshedTailOntoBackfill(page, held))).toEqual(['first', 'first answer', 'long', 'long answer'])
})

it('keeps the page that places an unsaved request when older paging ends before reaching the screen', async () => {
  const carrier = toChatMessages([row(30, 'user', 'long', { display_metadata: '{"submission_id":"send-long"}' })])
  const newest = toChatMessages([row(31, 'assistant', 'long answer')])
  const pages: (ChatMessage[] | null)[] = [carrier, null]

  const page = await extendRefreshPageToOverlap(newest, window.slice(0, 4), async () => pages.shift() ?? null)

  // A null page ends the walk: keep the collected page that places `send-long`
  // instead of dropping it for the bare refreshed tail.
  expect(texts(page)).toEqual(['long', 'long answer'])
})

it('keeps a compaction re-saved prompt ahead of its answer when overlapping offset pages merge', async () => {
  const carrier = row(30, 'user', 'long', { display_metadata: '{"submission_id":"send-long"}' })
  const answer = row(21, 'assistant', 'long answer')
  const newest = toChatMessages([answer, ...later])
  const overlappingOlder = toChatMessages([...history, carrier, answer, later[0]])

  const page = await extendRefreshPageToOverlap(newest, window, async () => overlappingOlder)

  expect(page.map(message => message.rowId)).toEqual([10, 11, 30, 21, 40, 41])
  expect(texts(page)).toEqual(['first', 'first answer', 'long', 'long answer', 'later', 'later answer'])
})

it('draws an opening turn a compaction re-saved once when the page holds the whole chat', () => {
  const opened = [row(1, 'user', 'opening', { message_uid: 'u1' }), row(2, 'assistant', 'opening answer', { message_uid: 'a1' })]
  const kept = [row(3, 'user', 'second', { message_uid: 'u2' }), row(4, 'assistant', 'second answer', { message_uid: 'a2' })]
  const next = [row(7, 'user', 'third', { message_uid: 'u3' }), row(8, 'assistant', 'third answer', { message_uid: 'a3' })]
  // Same uids, newer ids: the compaction re-saved the opening turn at its old place.
  const resaved = [{ ...opened[0], id: 5 }, { ...opened[1], id: 6 }]
  const page = toChatMessages([...resaved, ...kept, ...next])

  expect(texts(graftRefreshedTailOntoBackfill(page, toChatMessages([...opened, ...kept])))).toEqual([
    'opening',
    'opening answer',
    'second',
    'second answer',
    'third',
    'third answer'
  ])
})
