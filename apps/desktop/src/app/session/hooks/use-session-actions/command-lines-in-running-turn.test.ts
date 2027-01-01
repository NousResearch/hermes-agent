import { expect, it } from 'vitest'

import { type ChatMessage, chatMessageText, textPart, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage, SessionMessagesResponse, SessionResumeResult } from '@/types/hermes'

import { reconcileAuthoritativeChatMessages, selectResumeTranscript } from './resume-reconcile'
import { reconcileDurableHistory } from './utils'

const LINE = 'slash:/usage'
const row = (id: number, role: string, content: string) => ({ content, id, role, timestamp: id }) as SessionMessage

const bubble = (id: string, role: ChatMessage['role'], text: string, more: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  parts: [textPart(text)],
  role,
  ...more
})

const line = bubble('system-1', 'system', LINE)
const earlier = [row(1, 'user', 'before'), row(2, 'assistant', 'answer')]

/** A prompt whose reply is still running here, with a command line drawn after the words so far. */
const running = (reply: string, rowId?: number) => [
  ...toChatMessages(earlier),
  bubble('user-1', 'user', 'hello', { rowId }),
  bubble('assistant-stream-rt', 'assistant', reply, { pending: true }),
  line
]

const live = (assistant: string) => ({ inflight: { assistant, streaming: true, user: 'hello' }, session_id: 'rt' })
const texts = (messages: ChatMessage[]) => messages.map(message => chatMessageText(message))

it('keeps the line after a reply that finished while the window was elsewhere', () => {
  const page = toChatMessages([...earlier, row(3, 'user', 'hello'), row(4, 'assistant', 'partial done')])

  expect(texts(reconcileDurableHistory(page, running('par')))).toEqual([
    'before',
    'answer',
    'hello',
    'partial done',
    LINE
  ])
})

it('drops the line when the reply is another one', () => {
  const page = toChatMessages([...earlier, row(3, 'user', 'hello'), row(4, 'assistant', 'something else')])

  expect(texts(reconcileDurableHistory(page, running('par')))).not.toContain(LINE)
})

it.each(['partial done', 'par', 'pa'])('keeps one reply with the line after it while it runs on (%s)', snapshot => {
  const rows = [...earlier, row(3, 'user', 'hello')]
  const painted = reconcileAuthoritativeChatMessages(toChatMessages(rows), running('par', 3), live(snapshot), rows)

  expect(texts(painted)).toEqual(['before', 'answer', 'hello', snapshot === 'pa' ? 'par' : snapshot, LINE])
})

it('never draws the line above the running prompt when the stored page ends before it', () => {
  const current = running('par')

  const painted = selectResumeTranscript({
    currentMessages: current,
    localSnapshot: current,
    prefetchApplied: true,
    prefetchMatchesResumedSession: true,
    prefetchedResult: { messages: earlier, session_id: 'chat' } as SessionMessagesResponse,
    prefetchedTranscriptMessages: toChatMessages(earlier),
    resumed: {
      ...live('partial done'),
      info: {},
      message_count: 2,
      messages: [],
      resumed: 'chat'
    } as unknown as SessionResumeResult,
    resumedSameSelectedSession: false,
    resumeStartedAt: 0,
    resumeStartMessages: current,
    snapshotBaseline: current
  })

  expect(texts(painted)).toEqual(['before', 'answer', 'hello', 'partial done', LINE])
})

it.each([
  [
    'attachment markers',
    'look\n[Image attached at: /tmp/a.png]',
    bubble('user-1', 'user', 'look', { attachmentRefs: ['@image:/tmp/a.png'] }),
    true
  ],
  [
    'a leading file reference',
    '@file:notes.md\n\nsum it up',
    bubble('user-1', 'user', '@file:notes.md\n\nsum it up'),
    true
  ],
  [
    'another file under the same words',
    '@file:other.md\n\nsum it up',
    bubble('user-1', 'user', '@file:notes.md\n\nsum it up'),
    false
  ],
  ['an edited prompt', 'sum it up shortly', bubble('user-1', 'user', 'sum it up'), false],
  ['another row with the same prompt', 'sum it up', bubble('user-1', 'user', 'sum it up', { rowId: 30 }), false]
])('a prompt stored with %s', (_what, stored, prompt, stays) => {
  const page = toChatMessages([row(1, 'user', stored), row(2, 'assistant', 'fine')])
  const kept = reconcileDurableHistory(page, [prompt, bubble('assistant-1', 'assistant', 'fine'), line])

  expect(texts(kept).includes(LINE)).toBe(stays)
})
