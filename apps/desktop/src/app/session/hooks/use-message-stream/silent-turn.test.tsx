import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { stoppedTurnState } from '@/app/session/hooks/use-prompt-actions/stop-turn'
import { textPart } from '@/lib/chat-messages'

import { renderMessageStream } from './test-harness'

const SID = 'session-1'

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

/** What each assistant message shows after one spoken turn and one background wake. */
function shownAfterWake(wake: [GatewayEvent['type'], GatewayEvent['payload']][]) {
  const stream = renderMessageStream(SID)

  const emit = (type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}) =>
    act(() => stream.handleEvent({ payload, session_id: SID, type }))

  emit('message.start')
  emit('reasoning.delta', { text: 'First thought.' })
  emit('message.delta', { text: 'First answer.' })
  emit('message.complete', { status: 'complete', text: 'First answer.' })
  emit('message.start', { display_kind: 'process_complete', text: 'Background job done', turn_id: 't2' })
  wake.forEach(([type, payload]) => emit(type, payload))

  return stream
    .state(SID)
    .messages.filter(message => message.role === 'assistant')
    .map(message => message.parts.map(part => part.type).join('+'))
}

it('a wake that ends silent leaves no thought, and earlier replies keep theirs', () => {
  expect(
    shownAfterWake([
      ['reasoning.delta', { text: 'Nothing new.' }],
      ['message.complete', { silent: true, status: 'complete', text: '' }]
    ])
  ).toEqual(['reasoning+text'])
})

it('a progress note or an early idle report does not save the thought of a silent wake', () => {
  expect(
    shownAfterWake([
      ['reasoning.delta', { text: 'Let me check.' }],
      ['message.delta', { text: 'Checking the log.' }],
      ['message.interim', { text: 'Checking the log.' }],
      ['reasoning.delta', { text: 'Nothing new.' }],
      ['message.complete', { silent: true, status: 'complete', text: '' }]
    ])
  ).toEqual(['reasoning+text', 'text'])
  cleanup()
  expect(
    shownAfterWake([
      ['reasoning.delta', { text: 'Nothing new.' }],
      ['session.info', { running: false }],
      ['message.complete', { silent: true, status: 'complete', text: '' }]
    ])
  ).toEqual(['reasoning+text'])
})

it('a silent wake that ran a tool keeps the tool row, and a wake that answers keeps its thought', () => {
  expect(
    shownAfterWake([
      ['reasoning.delta', { text: 'Let me check.' }],
      ['tool.start', { name: 'terminal', tool_id: 'c1' }],
      ['tool.complete', { name: 'terminal', result: '{}', tool_id: 'c1' }],
      ['message.complete', { silent: true, status: 'complete', text: '' }]
    ])
  ).toEqual(['reasoning+text', 'tool-call'])
  cleanup()
  expect(
    shownAfterWake([
      ['reasoning.delta', { text: 'It failed.' }],
      ['message.complete', { status: 'complete', text: 'The job failed.' }]
    ])
  ).toEqual(['reasoning+text', 'reasoning+text'])
})

it.each(['no row', 'a system notice'])('Stop times only the turn it stopped, when that turn opens with %s', opening => {
  vi.useFakeTimers()
  const stream = renderMessageStream(SID)

  const after = (seconds: number, type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}) => {
    vi.advanceTimersByTime(seconds * 1000)
    act(() => stream.handleEvent({ payload, session_id: SID, type }))
  }

  const lengthsAfterStop = () => {
    vi.advanceTimersByTime(7_000)

    return stoppedTurnState(stream.state(SID))
      .messages.filter(message => message.role === 'assistant')
      .map(message => message.durationS)
  }

  after(0, 'message.start', { turn_id: 't1' })
  after(60, 'message.complete', { status: 'complete', text: 'First answer.' })

  if (opening === 'a system notice') {
    const state = stream.state(SID)
    stream.states.set(SID, {
      ...state,
      messages: [...state.messages, { id: 'notice', parts: [textPart('Model changed')], role: 'system' }]
    })
  }

  after(600, 'message.start', { turn_id: 't2' })
  expect(lengthsAfterStop()).toEqual([60])

  // Its reply so far is already sealed, not pending: it still gets the turn's length.
  after(1, 'message.delta', { text: 'Checking the log.' })
  after(0, 'message.interim', { text: 'Checking the log.' })
  expect(stream.state(SID).messages.at(-1)?.pending).toBe(false)
  expect(lengthsAfterStop()).toEqual([60, 15])
})
