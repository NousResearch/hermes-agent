import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { type ChatMessage, type ChatMessagePart, textPart, toChatMessages } from '@/lib/chat-messages'

import { overlayConcurrentMessageChanges, preserveLocalPendingTurnMessages, reconcileDurableHistory } from './utils'

const SUB = '11111111-2222-4333-8444-555555555555'
const REPEAT_SUB = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee'
const TEXT = 'run the release checks'

const stored = (...rows: object[]) => toChatMessages(rows as never)
const priorReply = { id: 100, role: 'assistant', content: 'prev', timestamp: 100 }

const prompt = (metadata: object = { submission_id: SUB }) => ({
  id: 101,
  role: 'user',
  content: TEXT,
  timestamp: 101,
  display_metadata: metadata
})

const round = (id: number, callId: string) => [
  {
    id,
    role: 'assistant',
    content: '',
    timestamp: id,
    tool_calls: [{ id: callId, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
  },
  { id: id + 1, role: 'tool', content: 'ok', tool_call_id: callId, tool_name: 'terminal', timestamp: id + 1 }
]

const optimistic = (submissionId = SUB, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id: `user-${submissionId}`,
  role: 'user',
  parts: [textPart(TEXT)],
  ...extra
})

const stream = (...parts: ChatMessagePart[]): ChatMessage => ({
  id: 'assistant-stream-sid',
  role: 'assistant',
  parts,
  pending: true
})

const userIds = (messages: ChatMessage[]) => messages.filter(message => message.role === 'user').map(({ id }) => id)

describe('an optimistic prompt and its stored row (HADESK-540)', () => {
  it('shows a prompt sent while a refresh was in flight once, and keeps a repeat of the same text', () => {
    const baseline = stored(priorReply)
    const page = stored(priorReply, prompt())
    const current = [...baseline, optimistic(), optimistic(REPEAT_SUB), stream()]
    const next = overlayConcurrentMessageChanges(reconcileDurableHistory(page, baseline), baseline, current)

    expect(next.map(message => message.id)).toEqual([
      page[0].id,
      page[1].id,
      `user-${REPEAT_SUB}`,
      'assistant-stream-sid'
    ])
  })

  it('finds the send inside a stored prompt that batches several', () => {
    const page = stored(priorReply, prompt({ submission_ids: [REPEAT_SUB, SUB] }))
    const baseline = stored(priorReply)

    expect(userIds(overlayConcurrentMessageChanges(page, baseline, [...baseline, optimistic()]))).toEqual([page[1].id])
  })

  it('finds the stored prompt above tool rows the client had already drawn', () => {
    const previous = [...stored(...round(200, 'c2')), optimistic(), stream(textPart('Now'))]
    const page = stored(priorReply, prompt(), ...round(200, 'c2'), ...round(300, 'c3'))
    const next = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, previous), previous)

    expect(userIds(next)).toEqual([page[1].id])
    expect(next.at(-1)).toBe(previous.at(-1))
  })

  it('keeps a prompt bound to another row, and one only a gateway projection repeats', () => {
    const bound = optimistic(SUB, { rowId: 9999 })
    const projection = { ...optimistic(), id: 'user-inflight-sid', submissionId: SUB }

    expect(userIds(overlayConcurrentMessageChanges(stored(prompt()), [], [bound]))).toContain(bound.id)
    expect(userIds(overlayConcurrentMessageChanges([projection], [], [optimistic()]))).toContain(`user-${SUB}`)
  })

  it('keeps an edited prompt, which carries its own submission id', () => {
    const edited = optimistic(SUB, { submissionId: SUB })

    expect(userIds(overlayConcurrentMessageChanges(stored(priorReply), [], [edited]))).toEqual([edited.id])
  })

  it('returns the page it was given when no prompt is repeated', () => {
    const page = stored(priorReply, prompt())

    expect(overlayConcurrentMessageChanges(page, page, page)).toBe(page)
  })
})
