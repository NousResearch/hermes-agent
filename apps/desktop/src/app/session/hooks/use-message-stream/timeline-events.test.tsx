import type { GatewayEventName } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { preserveLocalSystemNotices } from '@/lib/chat-messages'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'timeline-session'

let stream: MessageStreamHarness

const event = (type: GatewayEventName, timestamp: number, payload: Record<string, unknown> = {}) =>
  act(() => stream.handleEvent({ payload: { ...payload, timestamp }, session_id: SID, type }))

describe('live transcript timeline events', () => {
  beforeEach(async () => {
    stream = renderMessageStream(SID)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('records commentary, tool, resumed text, and turn-stop boundaries', () => {
    event('message.start', 100)
    event('message.delta', 101.125, { text: 'Let me inspect it.' })
    event('message.interim', 101.75, { already_streamed: true, text: 'Let me inspect it.' })
    event('tool.start', 102.25, { args: { path: 'README.md' }, name: 'read_file', tool_id: 'call-1' })
    event('tool.complete', 104.5, { name: 'read_file', result: { content: 'ok' }, tool_id: 'call-1' })
    event('message.delta', 105.625, { text: 'The file looks good.' })
    event('message.complete', 106.875, { text: 'The file looks good.' })

    const assistants = stream.state(SID).messages.filter(message => message.role === 'assistant') ?? []

    expect(assistants).toHaveLength(2)
    expect([assistants[0].timestamp, assistants[0].completedAt]).toEqual([101.125, 101.75])
    expect(assistants[0].parts.map(part => [part.timestamp, part.completedAt])).toEqual([[101.125, 101.75]])

    expect([assistants[1].timestamp, assistants[1].completedAt]).toEqual([102.25, 106.875])
    expect(assistants[1].parts.map(part => part.type)).toEqual(['tool-call', 'text'])
    expect(assistants[1].parts.map(part => [part.timestamp, part.completedAt])).toEqual([
      [102.25, 104.5],
      [105.625, 106.875]
    ])
  })

  it('preserves cross-channel delta order inside one flush window', () => {
    event('message.start', 200)
    event('reasoning.delta', 201.125, { text: 'Thinking first.' })
    event('message.delta', 202.25, { text: 'Then speaking.' })
    event('tool.start', 203.5, { args: {}, name: 'terminal', tool_id: 'call-2' })

    const assistant = stream.state(SID).messages.find(message => message.role === 'assistant')

    expect(assistant?.parts.map(part => part.type)).toEqual(['reasoning', 'text', 'tool-call'])
    expect(assistant?.parts.map(part => part.timestamp)).toEqual([201.125, 202.25, 203.5])
  })

  it('uses the gateway event time for an error boundary', () => {
    event('message.start', 300)
    event('error', 301.875, { error: 'provider failed' })

    const assistant = stream.state(SID).messages.find(message => message.role === 'assistant')

    expect(assistant?.error).toBeTruthy()
    expect([assistant?.timestamp, assistant?.completedAt]).toEqual([301.875, 301.875])
  })

  it.each([SID, 'background-session'])('appends the full model-switch warning to its owning session %s', sessionId => {
    // An unmounted session gets a new clock-stamped default on every state() read.
    stream.states.set(SID, stream.state(SID))
    act(() => stream.handleEvent({ payload: { timestamp: 450 }, session_id: sessionId, type: 'message.start' }))
    const focusedBefore = stream.state(SID)
    const before = stream.state(sessionId)

    const text =
      '  PROVIDER AUTOMATICALLY CHANGED: openai-codex -> openrouter. Additional costs may apply.\n\n' +
      'Catalog validation notice. Keep <b>literal markup</b> and \u001b[31mcontrol text\u001b[0m.\n'

    expect(before.busy).toBe(true)
    act(() =>
      stream.handleEvent({
        payload: { kind: 'model-switch-warning', text, timestamp: 451.625 },
        session_id: sessionId,
        type: 'status.update'
      })
    )

    const after = stream.state(sessionId)
    expect(after.messages.at(-1)).toMatchObject({
      parts: [{ text: `warning: ${text}`, timestamp: 451.625, type: 'text' }],
      role: 'system',
      timestamp: 451.625
    })
    expect(after.messages.slice(0, -1)).toEqual(before.messages)
    expect({ ...after, messages: before.messages }).toEqual(before)

    if (sessionId !== SID) {
      expect(stream.state(SID)).toEqual(focusedBefore)
    }

    // A renderer-made notice: the post-turn durable refresh re-grafts it instead of dropping it.
    expect(preserveLocalSystemNotices(before.messages, after.messages)).toEqual(after.messages)
  })

  it('does not assign an unscoped model-switch warning to a busy focused session', () => {
    event('message.start', 450)
    const before = stream.state(SID).messages

    act(() =>
      stream.handleEvent({
        payload: { kind: 'model-switch-warning', text: 'Late warning.', timestamp: 451 },
        session_id: '',
        type: 'status.update'
      })
    )

    expect(stream.state(SID).messages).toEqual(before)
  })

  it('appends one model-switch warning per replay occurrence', () => {
    // A validation message mentioning a fallback must not also render as a fallback switch.
    const warning = { kind: 'model-switch-warning', text: 'Model fallback is unavailable.', timestamp: 900 }
    const send = (seq: number) =>
      act(() =>
        stream.handleEvent({ payload: warning, replay_epoch: 'epoch-1', seq, session_id: SID, type: 'status.update' })
      )

    send(42)
    send(42)
    expect(stream.state(SID).messages.filter(row => row.role === 'system')).toHaveLength(1)

    send(43)
    expect(stream.state(SID).messages.filter(row => row.role === 'system')).toHaveLength(2)
  })

  it('uses session.info time when it is the only stop boundary', () => {
    event('message.start', 500)
    event('tool.start', 501, { args: {}, name: 'terminal', tool_id: 'call-3' })
    event('session.info', 502.75, { running: false })

    const assistant = stream.state(SID).messages.find(message => message.role === 'assistant')

    expect(assistant?.completedAt).toBe(502.75)
    expect(assistant?.parts[0].completedAt).toBe(502.75)
  })
})
