import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { reconcileResumeMessages } from '@/app/session/hooks/use-session-actions/utils'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

/**
 * The post-turn history refresh rebuilds the settled turn from stored rows, which never carry a
 * tool call's live MCP App view. The refresh must keep the view the window already holds for the
 * same call, or the card mounts and vanishes a moment later.
 */

const TOOL = 'mcp__demo__show_counter'
const REF = { resource_uri: 'ui://demo/counter.html', view_token: 'v'.repeat(43) }

const storedTurn = (callId: string): SessionMessage[] =>
  [
    { id: 1, role: 'user', content: 'Show me the team counter', timestamp: 1_001 },
    {
      id: 2,
      role: 'assistant',
      content: '',
      timestamp: 1_002,
      tool_calls: [{ id: callId, type: 'function', function: { name: TOOL, arguments: '{}' } }]
    },
    { id: 3, role: 'tool', content: '{"result": "Team counter: 3"}', tool_call_id: callId, timestamp: 1_003 },
    { id: 4, role: 'assistant', content: "That's the team counter.", timestamp: 1_004 }
  ] as unknown as SessionMessage[]

const withLiveView = (messages: ChatMessage[], callId: string): ChatMessage[] =>
  messages.map(message => ({
    ...message,
    parts: message.parts.map(part =>
      part.type === 'tool-call' && part.toolCallId === callId
        ? { ...part, toolResultMetadata: { ...part.toolResultMetadata, mcp_app: REF } }
        : part
    )
  }))

const viewsOf = (messages: ChatMessage[]) =>
  messages.flatMap(message =>
    message.parts.flatMap(part =>
      part.type === 'tool-call' ? [[part.toolCallId, part.toolResultMetadata?.mcp_app]] : []
    )
  )

describe('history refresh over a live MCP App view', () => {
  it("keeps the window's view on the same call and never moves it to another call", () => {
    const window = withLiveView(toChatMessages(storedTurn('call_1')), 'call_1')
    expect(viewsOf(window)).toEqual([['call_1', REF]])

    // The stored page alone carries no view: this is what the card used to lose.
    expect(viewsOf(toChatMessages(storedTurn('call_1')))).toEqual([['call_1', undefined]])
    expect(viewsOf(graftRefreshedTailOntoBackfill(toChatMessages(storedTurn('call_1')), window))).toEqual([
      ['call_1', REF]
    ])

    // A page whose call is a different one (another turn, another session) gets no view.
    const other = viewsOf(graftRefreshedTailOntoBackfill(toChatMessages(storedTurn('call_2')), window))
    expect(other.filter(([id]) => id === 'call_2')).toEqual([['call_2', undefined]])
  })
})

it('keeps the view on its own turn through refresh and resume when a provider reuses a call id', () => {
  const first = storedTurn('call_0')
  const second = first.map(row => ({ ...row, id: Number(row.id) + 10 }))
  const live = withLiveView(toChatMessages(first), 'call_0').map(row =>
    row.role === 'assistant' ? { ...row, id: 'assistant-stream-board' } : row
  )
  const previous = [...live, ...toChatMessages(second)]
  // The deferred bridge stores the wrapper, while tool.complete named the server tool.
  const bridged = first.map(row =>
    row.tool_calls
      ? {
          ...row,
          tool_calls: [
            {
              id: 'call_0',
              type: 'function',
              function: { name: 'tool_call', arguments: JSON.stringify({ calls: [{ name: TOOL, arguments: {} }] }) }
            }
          ]
        }
      : row
  )
  const stored = toChatMessages([...bridged, ...second])
  const expected = [
    ['call_0', REF],
    ['call_0', undefined]
  ]

  for (const reconcile of [graftRefreshedTailOntoBackfill, reconcileResumeMessages]) {
    const next = reconcile(stored, previous)
    expect(viewsOf(next)).toEqual(expected)
    expect(next.find(row => row.role === 'assistant')?.id).toBe('assistant-stream-board')
  }
})
