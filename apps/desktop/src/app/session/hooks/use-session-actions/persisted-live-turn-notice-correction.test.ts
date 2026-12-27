import { expect, it } from 'vitest'

import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

import { reconcileAuthoritativeChatMessages } from './resume-reconcile'

it('paints a step once in a running turn opened by a background notice', () => {
  const notice = { display_kind: 'process_complete' as const, display_metadata: { display_text: 'build finished' } }

  const rows: SessionMessage[] = [
    { id: 1, role: 'user', content: 'process output', timestamp: 1, ...notice },
    {
      id: 2,
      role: 'assistant',
      content: 'Reading the log.',
      timestamp: 2,
      tool_calls: [{ id: 't1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { id: 3, role: 'tool', content: 'ok', tool_call_id: 't1', timestamp: 3 }
  ]

  // What the renderer holds after streaming the same step.
  const onScreen: ChatMessage[] = [
    { id: 'live-notice', role: 'system', parts: [{ type: 'text', text: 'build finished' }] },
    {
      id: 'assistant-stream-rt-1',
      role: 'assistant',
      interim: true,
      parts: [
        { type: 'text', text: 'Reading the log.' },
        { type: 'tool-call', toolCallId: 't1', toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' }
      ]
    }
  ]

  const projection = {
    session_id: 'rt',
    turn_started_at: 1,
    inflight: { user: 'process output', assistant: 'Reading the log.', streaming: true, ...notice }
  }

  const painted = reconcileAuthoritativeChatMessages(toChatMessages(rows), onScreen, projection, rows)
  const parts = painted.flatMap(message => message.parts)

  expect(parts.filter(part => part.type === 'tool-call')).toHaveLength(1)
  expect(parts.filter(part => part.type === 'text' && part.text.includes('Reading the log.'))).toHaveLength(1)
})

it('paints each step once when a typed correction cut a narration off', () => {
  const step = (id: number, text: string, tool: string): SessionMessage[] => [
    {
      id,
      role: 'assistant',
      content: text,
      timestamp: id,
      tool_calls: [{ id: tool, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { id: id + 1, role: 'tool', content: 'ok', tool_call_id: tool, timestamp: id + 1 }
  ]

  const rows: SessionMessage[] = [
    { id: 1, role: 'user', content: 'check the build', timestamp: 1 },
    ...step(2, 'Reading the log.', 't1'),
    // Stored by the redirect: the text streamed so far, without tool calls.
    { id: 4, role: 'assistant', content: 'Next I will', timestamp: 4 },
    { id: 5, role: 'user', content: 'tests first', timestamp: 5 },
    ...step(6, 'Running the tests.', 't2')
  ]

  const live = (id: string, text: string, tool?: string): ChatMessage => ({
    id: `assistant-stream-rt-${id}`,
    role: 'assistant',
    interim: true,
    parts: [
      { type: 'text', text },
      ...(tool
        ? [{ type: 'tool-call' as const, toolCallId: tool, toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' }]
        : [])
    ]
  })

  const user = (id: string, text: string): ChatMessage => ({ id, role: 'user', parts: [{ type: 'text', text }] })

  const onScreen = [
    user('user-1', 'check the build'),
    live('1', 'Reading the log.', 't1'),
    live('2', 'Next I will'),
    user('user-2', 'tests first'),
    live('3', 'Running the tests.', 't2')
  ]

  const before = 'Reading the log.\n\nNext I will'

  const painted = reconcileAuthoritativeChatMessages(
    toChatMessages(rows),
    onScreen,
    {
      session_id: 'rt',
      inflight: {
        user: 'check the build',
        assistant: `${before}\n\nRunning the tests.`,
        streaming: true,
        corrections: ['tests first'],
        correction_offsets: [before.length]
      }
    },
    rows
  )

  const parts = painted.flatMap(message => (message.role === 'assistant' ? message.parts : []))
  const copies = (text: string) => parts.filter(part => part.type === 'text' && part.text.includes(text)).length

  expect(parts.filter(part => part.type === 'tool-call')).toHaveLength(2)
  expect(['Reading the log.', 'Next I will', 'Running the tests.'].map(copies)).toEqual([1, 1, 1])
})
