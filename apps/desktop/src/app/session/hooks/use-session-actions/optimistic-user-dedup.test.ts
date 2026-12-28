import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill, mergeOlderTranscriptPage } from '@/app/chat/transcript-backfill'
import { type ChatMessage, type ChatMessagePart, textPart, toChatMessages } from '@/lib/chat-messages'

import { bindAcceptedCorrection } from './optimistic-user-dedup'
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

// `session.steer` / `session.redirect`: the bubble is painted under a screen id before the gateway names the send.
describe('a message sent mid-turn and its stored row', () => {
  const bubble = (id: string): ChatMessage => ({ id, role: 'user', parts: [textPart(TEXT)] })
  const accepted = (messages: ChatMessage[], id: string, send: string) =>
    bindAcceptedCorrection({ messages }, id, send).messages

  // The newest page of a long chat can start inside a reply the screen shows as one bubble. The graft then
  // keeps the screen's own rows, this bubble among them, beside the stored row.
  it('shows it once when the page starts inside a folded reply', () => {
    const older = { id: 90, role: 'user', content: 'earlier', timestamp: 90 }
    const reply = { id: 93, role: 'assistant', content: 'done', timestamp: 93 }
    const next = { id: 95, role: 'user', content: 'next', timestamp: 95 }
    const [call, result] = round(91, 'call-1')
    const drawn = stored(older, { ...call, content: 'checking' }, result, reply, next, priorReply)
    const answer = { id: 102, role: 'assistant', content: 'checked', timestamp: 102 }
    const page = stored(reply, next, priorReply, prompt(), answer)
    const finished: ChatMessage = { id: 'assistant-1', role: 'assistant', rowId: 102, parts: [textPart('checked')] }
    const screen = accepted([...drawn, bubble('user-1-a'), finished], 'user-1-a', SUB)
    const shown = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, screen), screen)

    expect(userIds(shown).filter(id => !userIds(drawn).includes(id))).toEqual([page.at(-2)?.id])
  })

  it('keeps the second of two equal messages until its own row is stored', () => {
    const baseline = stored(priorReply)
    const both = [...baseline, bubble('user-1-a'), bubble('user-2-b')]
    const current = accepted(accepted(both, 'user-1-a', SUB), 'user-2-b', REPEAT_SUB)
    const first = stored(priorReply, prompt())
    const second = stored(priorReply, prompt(), { ...prompt({ submission_id: REPEAT_SUB }), id: 102, timestamp: 102 })

    for (const start of [baseline, current]) {
      const merge = (page: ChatMessage[]) =>
        userIds(overlayConcurrentMessageChanges(preserveLocalPendingTurnMessages(page, start), start, current))

      expect(merge(first)).toEqual([first[1].id, 'user-2-b'])
      expect(merge(second)).toEqual([second[1].id, second[2].id])
    }
  })

  it('keeps the send id a bubble learns while a refresh is out', () => {
    const start = [...stored(priorReply), bubble('user-1-a')]
    const next = preserveLocalPendingTurnMessages(stored(priorReply), start)
    const shown = overlayConcurrentMessageChanges(next, start, accepted(start, 'user-1-a', SUB))

    expect(shown.at(-1)).toMatchObject({ id: 'user-1-a', submissionId: SUB })
  })

  it('is found by its send id when an older page loads and when a tail is grafted on', () => {
    const live = (send: string) => accepted([bubble('user-1-a'), stream(textPart('checked'))], 'user-1-a', send)
    const newer = stored({ id: 200, role: 'assistant', content: 'newer', timestamp: 200 })
    const paged = (send: string) =>
      userIds(mergeOlderTranscriptPage([...newer, ...live(send)], stored(priorReply, prompt())))

    expect(paged(SUB)).toHaveLength(1)
    expect(paged(REPEAT_SUB)).toContain('user-1-a')

    const [call, result] = round(91, 'call-1')
    const reply = { id: 93, role: 'assistant', content: 'done', timestamp: 93 }
    const answer = { id: 102, role: 'assistant', content: 'checked', timestamp: 102 }
    const screen = [...stored({ ...call, content: 'checking' }, result, reply, priorReply), ...live(SUB)]
    const grafted = graftRefreshedTailOntoBackfill(stored(reply, priorReply, prompt(), answer), screen)

    // Neither the bubble nor the streamed copy of the stored answer stays behind.
    expect(grafted.filter(message => message.rowId === undefined)).toEqual([])
  })
})
