import { expect, it } from 'vitest'

import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { reconcileAuthoritativeChatMessages, selectResumeTranscript } from './resume-reconcile'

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
        ? [
            {
              type: 'tool-call' as const,
              toolCallId: tool,
              toolName: 'terminal',
              args: {},
              argsText: '{}',
              result: 'ok'
            }
          ]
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

const stored = (id: number, text: string, tool: string): SessionMessage[] => [
  {
    id,
    role: 'assistant',
    content: text,
    timestamp: id,
    tool_calls: [{ id: tool, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
  },
  { id: id + 1, role: 'tool', content: 'ok', tool_call_id: tool, timestamp: id + 1 }
]

const drawn = (messages: ChatMessage[]) =>
  messages.flatMap(message =>
    message.parts.flatMap(part =>
      part.type === 'tool-call' ? [part.toolCallId] : part.type === 'text' && part.text.trim() ? [part.text.trim()] : []
    )
  )

const screenCall = (id: string) => ({
  type: 'tool-call' as const,
  toolCallId: id,
  toolName: 'terminal',
  args: {},
  argsText: '{}',
  result: 'ok'
})

it('opens a long running turn once when the newest page starts after its prompt', () => {
  const steps = Array.from({ length: 80 }, (_, index) => stored(2 + index * 2, `Step ${index + 1}`, `t${index + 1}`))
  const rows = steps.slice(20).flat()
  const page = toChatMessages(rows)

  // A window with no copy of the turn: the page is painted, then the resume answers without messages.
  const open = (screen: ChatMessage[], assistant: string) =>
    selectResumeTranscript({
      currentMessages: screen,
      localSnapshot: screen,
      prefetchApplied: true,
      prefetchMatchesResumedSession: true,
      prefetchedResult: { session_id: 'stored', messages: rows },
      prefetchedTranscriptMessages: page,
      resumeStartMessages: screen,
      resumeStartedAt: 200,
      resumed: {
        session_id: 'rt',
        message_count: 161,
        messages: [],
        resumed: 'stored',
        turn_started_at: 1,
        inflight: { user: 'check the build', assistant, streaming: true }
      } as unknown as SessionResumeResult,
      resumedSameSelectedSession: false,
      snapshotBaseline: screen
    })

  const said = steps.map((_, index) => `Step ${index + 1}`).join('\n\n')
  const saved = steps.slice(20).flatMap((_, index) => [`Step ${index + 21}`, `t${index + 21}`])
  const first = open(page, `${said}\n\nStep`)

  expect(drawn(first)).toEqual([...saved, 'Step'])
  expect(first.at(-1)).toMatchObject({ id: 'assistant-stream-rt', pending: true })
  expect(drawn(open(first, `${said}\n\nStep 81 of`))).toEqual([...saved, 'Step 81 of'])

  // Switching back again, with a step on screen that has no row yet.
  const grown: ChatMessage[] = [
    ...first.slice(0, -1),
    { ...first.at(-1)!, interim: true, pending: false, parts: [{ type: 'text', text: 'Step 81' }] },
    {
      id: 'assistant-stream-2',
      role: 'assistant',
      pending: true,
      parts: [screenCall('t81'), { type: 'text', text: 'Step' }]
    }
  ]

  expect(drawn(open(grown, `${said}\n\nStep 81\n\nStep`))).toEqual([...saved, 'Step 81', 't81', 'Step'])
})

it.each(['Step', 'Step 2'])('keeps an unsaved reply that repeats the line before it on a second switch: %s', reply => {
  const rows: SessionMessage[] = [
    { id: 1, role: 'user', content: 'check the build', timestamp: 1 },
    ...stored(2, 'Step 1', 't1'),
    ...stored(4, 'Step 2', 't2')
  ]

  const text = (value: string) => ({ type: 'text' as const, text: value })
  const tail = (parts: ChatMessage['parts']): ChatMessage => ({
    id: 'assistant-stream-rt',
    role: 'assistant',
    pending: true,
    parts
  })
  const earlier = toChatMessages(rows.slice(0, 3))

  const screens = [
    [
      ...earlier,
      { id: 'assistant-stream-1', role: 'assistant' as const, interim: true, parts: [text('Step 2')] },
      tail([screenCall('t2'), text(reply)])
    ],
    // The connection dropped before t2 and the reply reached this window.
    [...earlier, tail([text('Step 2')])]
  ]

  for (const screen of screens) {
    const painted = reconcileAuthoritativeChatMessages(
      toChatMessages(rows),
      screen,
      {
        session_id: 'rt',
        inflight: { user: 'check the build', assistant: `Step 1\n\nStep 2\n\n${reply}`, streaming: true }
      },
      rows
    )

    expect(drawn(painted).slice(1)).toEqual(['Step 1', 't1', 'Step 2', 't2', reply])
  }
})
