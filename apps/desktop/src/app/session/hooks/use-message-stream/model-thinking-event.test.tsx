import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $thinkingSessions } from '@/store/provider-wait'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'
const sessionStates = new Map<string, ClientSessionState>()
let stream: MessageStreamHarness

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}) {
  act(() => stream.handleEvent({ payload, session_id: SID, type }))
}

const thinking = () => SID in $thinkingSessions.get()

describe('model-thinking mark', () => {
  beforeEach(() => {
    sessionStates.clear()
    $thinkingSessions.set({})
    stream = renderMessageStream(SID, { states: sessionStates })
  })

  afterEach(() => {
    cleanup()
    $thinkingSessions.set({})
  })

  it.each([
    ['message.delta', { text: 'hi' }],
    ['tool.start', { name: 'terminal', tool_id: 'tool-1' }],
    ['error', { message: 'boom' }]
  ] as const)('holds through spinner frames and ends on %s', (type, payload) => {
    emit('reasoning.started')
    emit('thinking.delta', { text: 'pondering...' })
    expect(thinking()).toBe(true)

    emit(type, payload)
    expect(thinking()).toBe(false)
  })

  it('ignores a late frame after the user hit stop', () => {
    sessionStates.set(SID, { ...createClientSessionState(), interrupted: true })
    emit('reasoning.started')
    expect(thinking()).toBe(false)
  })
})
