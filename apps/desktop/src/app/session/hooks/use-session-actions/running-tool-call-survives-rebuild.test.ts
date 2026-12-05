import { describe, expect, it } from 'vitest'

import {
  type ChatMessage,
  type ChatMessagePart,
  rearmRunningToolTail,
  textPart,
  toChatMessages
} from '@/lib/chat-messages'

import { reconcileAuthoritativeMessages } from './resume-reconcile'

const storedCall = (id: string) => ({ id, type: 'function', function: { name: 'terminal', arguments: '{}' } })

const liveCall = (id: string, result?: string): ChatMessagePart =>
  ({
    type: 'tool-call',
    toolCallId: id,
    toolName: 'terminal',
    ...(result === undefined ? {} : { result })
  }) as ChatMessagePart

// What the store holds while a turn's second command is still executing: its call, no result yet.
const midTurnRows = [
  { id: 1, role: 'user', content: 'run the job', timestamp: 1 },
  { id: 2, role: 'assistant', content: '', tool_calls: [storedCall('call-1')], timestamp: 2 },
  { id: 3, role: 'tool', content: 'done', tool_call_id: 'call-1', timestamp: 3 },
  { id: 4, role: 'assistant', content: '', tool_calls: [storedCall('call-2')], timestamp: 4 }
]

const runningCalls = (messages: ChatMessage[]) =>
  messages
    .filter(message => message.pending)
    .flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))

describe('a running tool call survives a transcript rebuilt from stored rows', () => {
  it('stays running in a chat reopened mid-turn, under a message typed while it ran, until the store has its result', () => {
    // A steer sealed the live bubble (`interim`) and left it pending for the command it waits on.
    const live: ChatMessage[] = [
      { id: 'user-live', role: 'user', parts: [textPart('run the job')] },
      {
        id: 'assistant-stream-1',
        role: 'assistant',
        pending: true,
        interim: true,
        parts: [liveCall('call-1', 'done'), liveCall('call-2')]
      },
      { id: 'user-steer', role: 'user', parts: [textPart('still working?')] }
    ]

    const reopened = reconcileAuthoritativeMessages(midTurnRows as never, live)

    expect(reopened.map(message => message.role)).toEqual(['user', 'assistant', 'user'])
    expect(reopened[1]).toMatchObject({ interim: true, pending: true })
    expect(runningCalls(reopened)).toContain('call-2')

    const answered = [...midTurnRows, { id: 5, role: 'tool', content: 'done', tool_call_id: 'call-2', timestamp: 5 }]

    expect(runningCalls(reconcileAuthoritativeMessages(answered as never, reopened))).toEqual([])
  })

  it('re-arms the call a running session ends on, never a dangling call an earlier turn left behind', () => {
    expect(runningCalls(rearmRunningToolTail(toChatMessages(midTurnRows as never)))).toContain('call-2')

    const movedOn = toChatMessages([...midTurnRows, { id: 5, role: 'user', content: 'next', timestamp: 5 }] as never)

    expect(rearmRunningToolTail(movedOn)).toBe(movedOn)
  })
})
