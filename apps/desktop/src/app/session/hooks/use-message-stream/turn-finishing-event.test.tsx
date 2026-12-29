import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $finishingSessions } from '@/store/provider-wait'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'
const sessionStates = new Map<string, ClientSessionState>()
let stream: MessageStreamHarness

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}) {
  act(() => stream.handleEvent({ payload, session_id: SID, type }))
}

const finishing = () => SID in $finishingSessions.get()

describe('turn-finishing mark', () => {
  beforeEach(() => {
    sessionStates.clear()
    $finishingSessions.set({})
    stream = renderMessageStream(SID, { states: sessionStates })
  })

  afterEach(() => {
    cleanup()
    $finishingSessions.set({})
  })

  it('leaves the turn running until message.complete', () => {
    emit('message.start')
    emit('message.delta', { text: 'All done.' })
    const before = sessionStates.get(SID)

    emit('turn.finishing')
    expect(finishing()).toBe(true)
    expect(sessionStates.get(SID)).toMatchObject({ busy: true, turnLive: true, turnStartedAt: before?.turnStartedAt })

    emit('message.complete', { text: 'All done.' })
    expect(finishing()).toBe(false)
    expect(sessionStates.get(SID)?.busy).toBe(false)
  })

  it.each([
    ['message.start', {}],
    ['message.delta', { text: 'more' }],
    ['thinking.delta', { text: 'pondering...' }],
    ['error', { message: 'boom' }]
  ] as const)('ends when %s shows the session moved on', (type, payload) => {
    emit('turn.finishing')
    expect(finishing()).toBe(true)

    emit(type, payload)
    expect(finishing()).toBe(false)
  })

  it('ignores a late frame after the user hit stop', () => {
    sessionStates.set(SID, { ...createClientSessionState(), interrupted: true })
    emit('turn.finishing')
    expect(finishing()).toBe(false)
  })
})
