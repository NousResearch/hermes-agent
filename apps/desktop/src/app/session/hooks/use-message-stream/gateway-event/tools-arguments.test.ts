// @vitest-environment jsdom
import type { GatewayEvent } from '@hermes/shared'
import { afterEach, expect, it, vi } from 'vitest'

import { clearToolArgumentsForSession, toolArgumentsForSession } from '@/store/tool-arguments'

import { handleToolArgumentsDeltaEvent } from './tools'
import type { GatewayEventContext } from './types'

function deliver(event: GatewayEvent, sessionId = 's1', upsertToolCall = vi.fn()) {
  return handleToolArgumentsDeltaEvent({
    event,
    payload: event.payload,
    sessionId,
    occurredAt: 1,
    isActiveEvent: true,
    deps: {
      flushQueuedDeltas: vi.fn(),
      updateSessionState: vi.fn(),
      sessionInterrupted: () => false,
      upsertToolCall,
      nativeSubagentSessionsRef: { current: new Set() }
    }
  } as unknown as GatewayEventContext)
}

const argumentFrame = (fragment: string, offset: number, final = false) => ({
  type: 'tool.arguments.delta' as const,
  seq: offset + 1,
  session_id: 's1',
  payload: {
    session_id: 's1',
    plugin_id: 'genui-reader',
    turn_id: 'turn-1',
    call_key: 'index:0',
    call_index: 0,
    call_id: 'call-1',
    tool_name: 'genui_build',
    fragment,
    offset,
    final,
    aborted: false
  }
}) satisfies GatewayEvent

afterEach(() => clearToolArgumentsForSession('s1'))

it('routes the dedicated fragment event into the session-local preview state', () => {
  const upsertToolCall = vi.fn()
  const first = argumentFrame('{"title":', 0)
  const second = argumentFrame('"Live"}', first.payload.fragment.length, true)

  expect(deliver(first, 's1', upsertToolCall)).toBe(true)
  expect(deliver(second, 's1', upsertToolCall)).toBe(true)
  expect(toolArgumentsForSession('s1').get()['index:0']).toMatchObject({
    argumentsText: '{"title":"Live"}',
    final: true,
    running: false,
    toolName: 'genui_build'
  })
  expect(upsertToolCall).toHaveBeenLastCalledWith(
    's1',
    { tool_id: 'call-1', name: 'genui_build', args_text: '{"title":"Live"}' },
    'running',
    'tool.arguments.delta',
    1
  )
})

it('consumes only tool.arguments.delta and never falls through for it', () => {
  expect(deliver({ type: 'message.delta', payload: {} } as GatewayEvent)).toBe(false)
})
