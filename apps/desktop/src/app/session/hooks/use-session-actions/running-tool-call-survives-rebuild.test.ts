// @vitest-environment jsdom
import { act, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  type ChatMessage,
  type ChatMessagePart,
  keepWaitingToolCallsRunning,
  rearmRunningToolTail,
  textPart,
  toChatMessages
} from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'

import { renderMessageStream } from '../use-message-stream/test-harness'
import { STREAM_DELTA_FLUSH_MS } from '../use-message-stream/utils'

import { reconcileAuthoritativeMessages, resumedViewMessages } from './resume-reconcile'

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
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })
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

  it('guards sealed, settled, duplicate-id, hidden-tail, and idle-resume boundaries', () => {
    const stored = toChatMessages(midTurnRows as never)

    // Sealed unanswered part (completedAt set) and settled previous row stay settled.
    const sealedPrev: ChatMessage[] = [
      {
        id: 'assistant-sealed',
        role: 'assistant',
        pending: true,
        parts: [{ ...liveCall('call-2'), completedAt: 4 } as ChatMessagePart]
      }
    ]

    expect(keepWaitingToolCallsRunning(stored, sealedPrev)).toBe(stored)
    expect(keepWaitingToolCallsRunning(stored, stored)).toBe(stored)

    // Duplicate unanswered call id across turns: only the newest occurrence gets re-armed.
    const dupRows = toChatMessages([
      { id: 1, role: 'user', content: 'first', timestamp: 1 },
      { id: 2, role: 'assistant', content: '', tool_calls: [storedCall('call-dup')], timestamp: 2 },
      { id: 3, role: 'user', content: 'second', timestamp: 3 },
      { id: 4, role: 'assistant', content: '', tool_calls: [storedCall('call-dup')], timestamp: 4 }
    ] as never)

    const dupPrevious: ChatMessage[] = [
      ...dupRows.slice(0, 3),
      { id: 'assistant-live', role: 'assistant', pending: true, parts: [liveCall('call-dup')] }
    ]

    const dupOut = keepWaitingToolCallsRunning(dupRows, dupPrevious)

    expect(dupOut[1].pending).toBeFalsy()
    expect(dupOut[3].pending).toBe(true)

    // Hidden trailing row does not block re-arming; settled answered tail stays unchanged.
    const hiddenTail: ChatMessage[] = [...stored, { id: 'hidden-1', role: 'system', hidden: true, parts: [] }]

    expect(runningCalls(rearmRunningToolTail(hiddenTail))).toContain('call-2')

    const answered = toChatMessages([
      ...midTurnRows,
      { id: 5, role: 'tool', content: 'done', tool_call_id: 'call-2', timestamp: 5 }
    ] as never)

    expect(rearmRunningToolTail(answered)).toBe(answered)

    // resumedViewMessages re-arms only when running is true.
    expect(runningCalls(resumedViewMessages(stored, true, [null]))).toContain('call-2')
    expect(resumedViewMessages(stored, false, [null])).toBe(stored)
  })

  it('leaves an older unanswered call settled when the newer call reusing its id already has its result', () => {
    // An earlier turn crashed before its call was answered; the turn running now reused the id, and
    // the store holds that call's result by the time the transcript is rebuilt.
    const rows = toChatMessages([
      { id: 1, role: 'user', content: 'first', timestamp: 1 },
      { id: 2, role: 'assistant', content: '', tool_calls: [storedCall('call-dup')], timestamp: 2 },
      { id: 3, role: 'user', content: 'second', timestamp: 3 },
      { id: 4, role: 'assistant', content: '', tool_calls: [storedCall('call-dup')], timestamp: 4 },
      { id: 5, role: 'tool', content: 'done', tool_call_id: 'call-dup', timestamp: 5 }
    ] as never)

    const previous: ChatMessage[] = [
      ...rows.slice(0, 3),
      { id: 'assistant-live', role: 'assistant', pending: true, parts: [liveCall('call-dup')] }
    ]

    expect(keepWaitingToolCallsRunning(rows, previous)).toBe(rows)
  })

  it('keeps the running command live when a resume snapshot carries an inflight projection', () => {
    const liveProjection = {
      session_id: 'rt-1',
      inflight: { user: 'run the job', assistant: '', streaming: true }
    }

    const live: ChatMessage[] = [
      { id: 'user-live', role: 'user', rowId: 1, parts: [textPart('run the job')] },
      {
        id: 'assistant-stream-1',
        role: 'assistant',
        pending: true,
        parts: [liveCall('call-1', 'done'), liveCall('call-2')]
      }
    ]

    // Warm reopen through reconcilePersistedLiveTurn (string-content stored rows + inflight).
    const warm = reconcileAuthoritativeMessages(midTurnRows as never, live, liveProjection)
    expect(runningCalls(warm)).toContain('call-2')

    // Cold reload / second window: no local turn, trailing empty assistant-stream shell.
    const cold = resumedViewMessages(reconcileAuthoritativeMessages(midTurnRows as never, [], liveProjection), true, [])
    expect(runningCalls(cold)).toContain('call-2')
    // The durable row regained liveness, so the empty projection shell must not
    // survive beside it as a second pending bubble.
    expect(cold.filter(message => message.role === 'assistant' && message.pending)).toHaveLength(1)

    // Commentary-bearing tool call row with matching inflight text.
    const commentaryRows = [
      { id: 1, role: 'user', content: 'run the job', timestamp: 1 },
      { id: 2, role: 'assistant', content: 'Checking now.', tool_calls: [storedCall('call-2')], timestamp: 2 }
    ]

    const coldCommentary = resumedViewMessages(
      reconcileAuthoritativeMessages(commentaryRows as never, [], {
        session_id: 'rt-1',
        inflight: { user: 'run the job', assistant: 'Checking now.', streaming: true }
      }),
      true,
      []
    )

    expect(runningCalls(coldCommentary)).toContain('call-2')
    expect(coldCommentary.filter(message => message.role === 'assistant' && message.pending)).toHaveLength(1)

    // Negative control: earlier crashed call followed by a new user turn + empty streaming shell stays history.
    const nextTurnWithShell: ChatMessage[] = [
      ...toChatMessages([...midTurnRows, { id: 5, role: 'user', content: 'next', timestamp: 5 }] as never),
      { id: 'assistant-stream-rt-1', role: 'assistant', pending: true, parts: [] }
    ]

    expect(rearmRunningToolTail(nextTurnWithShell)).toBe(nextTurnWithShell)
  })

  it('un-pends and seals a re-armed tail when the turn finishes after a lost tool.complete or a bare error', async () => {
    const mountRearmed = async (sid: string) => {
      vi.useFakeTimers()

      const states = new Map([
        [
          sid,
          {
            ...createClientSessionState(),
            awaitingResponse: true,
            busy: true,
            messages: rearmRunningToolTail(toChatMessages(midTurnRows as never)),
            streamId: null,
            turnLive: true
          }
        ]
      ])

      const stream = renderMessageStream(sid, { states })

      await act(async () => {
        await Promise.resolve()
      })

      return stream
    }

    // Lost tool.complete followed by final delta + message.complete on a fresh stream bubble.
    const completed = await mountRearmed('rearm-complete')

    act(() => completed.handleEvent({ payload: { text: 'All done.' }, session_id: 'rearm-complete', type: 'message.delta' }))

    await act(async () => {
      await vi.advanceTimersByTimeAsync(STREAM_DELTA_FLUSH_MS)
    })

    act(() =>
      completed.handleEvent({ payload: { text: 'All done.' }, session_id: 'rearm-complete', type: 'message.complete' })
    )

    expect(runningCalls(completed.state().messages)).toEqual([])
    expect(completed.state().messages[1].parts.find(part => part.type === 'tool-call' && part.toolCallId === 'call-2')).toMatchObject({
      completedAt: expect.any(Number)
    })

    cleanup()
    vi.useRealTimers()

    // Bare error event while a re-armed tool call is still executing.
    const failed = await mountRearmed('rearm-error')

    act(() => failed.handleEvent({ payload: { message: 'tool crashed' }, session_id: 'rearm-error', type: 'error' }))

    expect(runningCalls(failed.state().messages)).toEqual([])
    expect(failed.state().messages[1].parts.find(part => part.type === 'tool-call' && part.toolCallId === 'call-2')).toMatchObject({
      completedAt: expect.any(Number)
    })
  })
})
