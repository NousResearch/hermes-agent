import { describe, expect, it } from 'vitest'

import { type ChatMessage, chatMessageText, textPart, toChatMessages } from '@/lib/chat-messages'
import { mergeOlderTranscriptPage } from '@/app/chat/transcript-backfill'
import type { SessionMessage } from '@/types/hermes'

import { reconcileAuthoritativeChatMessages } from './resume-reconcile'

import { appendLiveSessionProjection, preserveLocalPendingTurnMessages } from './utils'

const user = (id: string, text: string, rowId?: number, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role: 'user',
  parts: [textPart(text)],
  ...(rowId !== undefined ? { rowId } : {}),
  ...extra
})

const assistant = (id: string, text: string, toolCallId: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role: 'assistant',
  parts: [{ type: 'tool-call', toolCallId, toolName: 'terminal', result: 'ok' }, ...(text ? [textPart(text)] : [])],
  ...extra
})

const ids = (messages: ChatMessage[]) => messages.map(message => message.id)

describe('page-omitted live-turn prefix restoration', () => {
  it('restores a rowId-bearing prompt before a page that starts inside its durable tool turn', () => {
    const prompt = user('user-paged', 'Inspect', 100)
    const live = assistant('assistant-stream-live', 'Done.', 'call-1', { pending: false })
    const page = [assistant('row-folded', 'Done.', 'call-1', { rowId: 120 })]

    const restored = preserveLocalPendingTurnMessages(page, [prompt, live])
    expect(ids(restored)).toEqual([prompt.id, page[0].id])
    expect(ids(preserveLocalPendingTurnMessages(page, restored))).toEqual(ids(restored))

    const backfilled = [user('row-user', 'Inspect', 100), ...page]
    expect(ids(preserveLocalPendingTurnMessages(backfilled, restored))).toEqual(ids(backfilled))
  })

  it('keeps the cached attachment prompt ahead of a running hydrated tool page without projecting a tail duplicate', () => {
    const prompt = user('user-paged', 'Inspect', 100, { attachmentRefs: ['@image:/fixture.png'] })
    const live = assistant('assistant-stream-live', 'Working.', 'call-1', { pending: true })
    const page = [assistant('row-tool', '', 'call-1', { rowId: 120 })]

    const restored = appendLiveSessionProjection(
      page,
      {
        session_id: 'session',
        inflight: { user: '@image:/fixture.png\nInspect', assistant: 'Working.', streaming: true }
      },
      [prompt, live]
    )

    expect(restored[0]).toBe(prompt)
    expect(restored.filter(message => message.role === 'user')).toHaveLength(1)
    expect(restored[0].attachmentRefs).toEqual(['@image:/fixture.png'])
  })

  it('restores a page-omitted mid-turn correction with its preceding sealed output in local order', () => {
    const prompt = user('user-1000', 'Original request', 100)
    const before = assistant('assistant-stream-before', 'Before correction.', 'call-before', { interim: true })
    const correction = user('user-2000', 'Change course', 150)
    const after = assistant('assistant-stream-after', 'After correction.', 'call-after', { pending: true })
    const page = [assistant('row-after', 'After correction.', 'call-after', { rowId: 160 })]

    const restored = preserveLocalPendingTurnMessages(page, [prompt, before, correction, after])

    expect(restored).toHaveLength(4)
    expect(ids(restored).slice(0, 3)).toEqual([prompt.id, before.id, correction.id])
    expect(restored[3]).toMatchObject({ role: 'assistant', rowId: 160, pending: false })
    expect(chatMessageText(restored[3])).toBe('After correction.')
    expect(chatMessageText(restored[2])).toBe('Change course')
    expect(
      preserveLocalPendingTurnMessages(page, restored).map(message => [
        message.role,
        message.rowId,
        chatMessageText(message)
      ])
    ).toEqual(restored.map(message => [message.role, message.rowId, chatMessageText(message)]))
  })

  it('does not resurrect an old acknowledged prompt when the page has no occurrence from its local turn', () => {
    const stale = user('user-stale', 'Old request', 100)
    const staleReply = assistant('assistant-stream-stale', 'Old answer', 'call-old', { pending: false })
    const page = [assistant('row-new', 'Different answer', 'call-new', { rowId: 200 })]

    expect(preserveLocalPendingTurnMessages(page, [stale, staleReply])).toEqual(page)
  })

  it('does not restore a stale prompt on equal prose alone', () => {
    const prompt = user('user-paged', 'Inspect', 100)
    const previous: ChatMessage[] = [
      prompt,
      {
        id: 'assistant-stream-old',
        role: 'assistant',
        parts: [textPart('Same answer.')],
        pending: false
      }
    ]
    const page: ChatMessage[] = [
      {
        id: 'row-new',
        role: 'assistant',
        rowId: 120,
        parts: [textPart('Same answer.')]
      }
    ]

    expect(ids(preserveLocalPendingTurnMessages(page, previous))).not.toContain(prompt.id)
  })

  it('does not cross a foreign persisted user occurrence to repair an older local prefix', () => {
    const prompt = user('user-paged', 'Inspect', 100)
    const live = assistant('assistant-stream-live', 'Done.', 'call-1', { pending: false })
    const page = [user('row-other-user', 'Other turn', 110), assistant('row-other', 'Done.', 'call-1', { rowId: 120 })]

    expect(preserveLocalPendingTurnMessages(page, [prompt, live])).toEqual(page)
  })
})

it.each([
  { reminder: false, steer: false },
  { reminder: true, steer: false },
  { reminder: true, steer: true }
])('restores a bound prompt through source-row reconciliation ($reminder, $steer)', ({ reminder, steer }) => {
  const prompt = user('user-paged', 'Inspect', 1, { timestamp: 1 })
  const call = (id: string, result?: string) => ({
    type: 'tool-call' as const,
    toolName: 'terminal',
    toolCallId: id,
    args: {},
    argsText: '{}',
    ...(result === undefined ? {} : { result })
  })
  const round = (id: number, callId: string, content: string): SessionMessage[] => [
    {
      id,
      role: 'assistant',
      content,
      timestamp: id,
      tool_calls: [{ id: callId, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { id: id + 1, role: 'tool', content: 'ok', tool_call_id: callId, timestamp: id + 1 }
  ]
  const correction = user('user-steer', 'Change course', 10, { timestamp: 10 })
  const older: SessionMessage[] = [
    { id: 1, role: 'user', content: 'Inspect', timestamp: 1 },
    ...round(2, 'old', 'First step.'),
    ...(steer
      ? [{ id: 10, role: 'user' as const, display_kind: 'steer' as const, content: 'Change course', timestamp: 10 }]
      : [])
  ]
  const rows: SessionMessage[] = [
    ...(reminder
      ? [
          {
            id: 39,
            role: 'user' as const,
            timestamp: 39,
            content: 'Task-list reminder',
            display_metadata: '{"model_only":true}'
          }
        ]
      : []),
    ...round(40, 'stored', 'Second step.')
  ]
  const cached: ChatMessage[] = [
    prompt,
    ...(steer ? [{ ...toChatMessages(round(2, 'old', 'First step.'))[0], interim: true }, correction] : []),
    {
      id: 'assistant-stream-s',
      role: 'assistant',
      pending: true,
      parts: [
        ...(steer ? [] : [textPart('First step.'), call('old', 'ok')]),
        textPart('Second step.'),
        call('stored', 'ok'),
        call('running')
      ]
    }
  ]
  const projection = {
    session_id: 's',
    turn_started_at: 1,
    inflight: {
      user: 'Inspect',
      assistant: 'First step.\n\nSecond step.',
      streaming: true,
      ...(steer ? { corrections: ['Change course'], correction_offsets: ['First step.'.length] } : {})
    }
  }
  const refresh = (previous: ChatMessage[]) =>
    reconcileAuthoritativeChatMessages(toChatMessages(rows), previous, projection, rows)
  const tools = (messages: ChatMessage[]) =>
    messages.flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))
  const check = (messages: ChatMessage[]) => {
    expect(messages[0]).toMatchObject({ role: 'user', rowId: 1 })
    expect(messages.filter(message => message.role === 'user').map(chatMessageText)).toEqual(
      steer ? ['Inspect', 'Change course'] : ['Inspect']
    )
    expect(tools(messages).filter(id => id === 'stored')).toHaveLength(1)
    expect(tools(messages).filter(id => id === 'running')).toHaveLength(1)
    expect(tools(messages).at(-1)).toBe('running')
  }
  const refreshed = refresh(cached)
  check(refreshed)
  check(refresh(refreshed))
  const backfilled = mergeOlderTranscriptPage(refreshed, toChatMessages(older))
  check(backfilled)
  expect(tools(backfilled).filter(id => id === 'old')).toHaveLength(1)
})
