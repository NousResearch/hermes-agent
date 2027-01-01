import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $providerWaitSessions } from '@/store/provider-wait'
import { clearAllSessionStates, dropSessionState } from '@/store/session-states'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'
let stream: MessageStreamHarness

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}) {
  act(() => stream.handleEvent({ payload, session_id: SID, type }))
}

describe('provider wait visibility', () => {
  beforeEach(async () => {
    $providerWaitSessions.set({})
    stream = renderMessageStream(SID)
  })

  afterEach(() => {
    cleanup()
    $providerWaitSessions.set({})
    vi.restoreAllMocks()
  })

  it('surfaces explained waits but ignores generic spinner rewrites', () => {
    emit('thinking.delta', { text: '⏳ waiting on local-model — 30s with no output yet' })
    expect($providerWaitSessions.get()).toEqual({
      [SID]: '⏳ waiting on local-model — 30s with no output yet'
    })

    emit('thinking.delta', { text: '◉_◉ cogitating...' })
    expect($providerWaitSessions.get()).toEqual({})
  })

  it.each(['message.delta', 'reasoning.delta', 'tool.start', 'message.complete', 'error'] as const)(
    'clears the wait when %s proves the turn progressed or ended',
    type => {
      emit('thinking.delta', { text: '⚠ no output from provider for 900s — reconnecting...' })
      emit(type, type === 'tool.start' ? { name: 'terminal', tool_id: 'tool-1' } : { text: 'progress' })

      expect($providerWaitSessions.get()).toEqual({})
    }
  )

  it('ends a network wait when the network is back, before the model says anything', () => {
    const line = "🌐 Waiting for network — can't reach localhost:11434. The turn continues by itself when it's back"
    emit('status.update', { kind: 'lifecycle', text: line })
    emit('thinking.delta', { text: line })
    emit('status.update', { kind: 'process', text: 'a background command ended' })
    expect($providerWaitSessions.get()).toEqual({ [SID]: line })

    emit('status.update', { kind: 'lifecycle', text: '🌐 Network back after 9s — continuing.' })
    expect($providerWaitSessions.get()).toEqual({})
  })

  it('clears the wait when its runtime session is dropped', () => {
    emit('thinking.delta', { text: '⏳ waiting on local-model — 30s with no output yet' })

    dropSessionState(SID)

    expect($providerWaitSessions.get()).toEqual({})
  })

  it('clears every wait when gateway session state is reset', () => {
    emit('thinking.delta', { text: '⏳ waiting on local-model — 30s with no output yet' })

    clearAllSessionStates()

    expect($providerWaitSessions.get()).toEqual({})
  })
})
