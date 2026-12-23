import { expect, it } from 'vitest'

import { extendRefreshPageToOverlap, graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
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

it.each([
  { carrier: 'names its send', metadata: '{"submission_id":"send-long"}', leftover: [] },
  { carrier: 'stored before carriers named sends', metadata: undefined, leftover: ['long', 'early step'] }
])('keeps a request a compaction re-saved above every later turn ($carrier)', async ({ metadata, leftover }) => {
  // Compaction folded `long` into its summary: a newer row id at the request's old place, a page back.
  const older = toChatMessages([...history, row(30, 'user', 'long', { display_metadata: metadata })])
  const newest = toChatMessages([row(21, 'assistant', 'long answer'), ...later])
  const page = await extendRefreshPageToOverlap(newest, window, async () => older)

  for (const refreshed of [page, [...older.slice(2), ...newest]]) {
    const texts = graftRefreshedTailOntoBackfill(refreshed, window).map(message => chatMessageText(message).trim())
    const request = refreshed.some(message => message.rowId === 30) ? ['long'] : []

    expect(texts).toEqual(['first', 'first answer', ...request, 'long answer', ...leftover, 'later', 'later answer'])
  }
})
