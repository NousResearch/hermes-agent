import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

/**
 * In-place compaction archives the head of a transcript under its stored ids,
 * then re-inserts the carried tail as copies under fresh ids (same content and
 * timestamps) behind a hidden summary row. The next refresh page shares the
 * archived rows with the window; when it opens mid tool turn, its first row sits
 * inside an earlier window bubble, so the graft merges by stored id. That merge
 * kept the superseded originals and drew the copies after them: the carried
 * tail twice, and the newest prompt followed by older replies.
 */

const row = (id: number, role: SessionMessage['role'], content: string, extra: Partial<SessionMessage> = {}) =>
  ({ id, role, content, timestamp: 1_000 + id, ...extra }) as SessionMessage

const call = (id: number, callId: string) =>
  row(id, 'assistant', '', {
    reasoning: 'checking',
    tool_calls: [{ id: callId, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
  })

const result = (id: number, callId: string) => row(id, 'tool', 'ok', { tool_call_id: callId, tool_name: 'terminal' })

// Archived by the compaction: a tool turn the page boundary cuts, then a plain turn.
const head = [
  call(10, 'c1'),
  result(11, 'c1'),
  row(12, 'assistant', 'archived reply'),
  row(13, 'user', 'archived question'),
  row(14, 'assistant', 'archived answer')
]

// Carried: re-inserted under fresh ids, the originals leave the stored transcript.
const tail = [
  row(15, 'user', 'older question'),
  call(16, 'c2'),
  result(17, 'c2'),
  row(18, 'assistant', 'older reply'),
  row(19, 'user', 'newest question'),
  row(20, 'assistant', 'newest reply')
]

const summary = row(21, 'user', 'summary of earlier turns', { display_kind: 'hidden', timestamp: 1_014 })
const copies = tail.map((message, index) => ({ ...message, id: 22 + index }))

describe('refresh graft after an in-place compaction', () => {
  it('draws the carried tail once, as the page copies, not after the superseded originals', () => {
    const window = toChatMessages([...head, ...tail])
    // The newest page opens on the tool result: its call fell on the older page.
    const page = toChatMessages([...head.slice(1), summary, ...copies])

    const grafted = graftRefreshedTailOntoBackfill(page, window)
    const texts = grafted.filter(message => !message.hidden).map(message => chatMessageText(message).trim())

    for (const text of ['archived answer', 'older question', 'older reply', 'newest question', 'newest reply']) {
      expect(
        texts.filter(each => each === text),
        text
      ).toHaveLength(1)
    }

    expect(texts.slice(-4)).toEqual(['older question', 'older reply', 'newest question', 'newest reply'])
    expect(
      grafted.filter(message => message.rowId !== undefined && message.rowId >= 15 && message.rowId <= 20)
    ).toEqual([])
  })
})
