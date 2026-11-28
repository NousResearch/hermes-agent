// A delayed tool.complete copy must not complete a newer occurrence reusing its tool ID.
import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { createGatewayEventDedupe } from '@/app/gateway/gateway-event-dedupe'
import { appendMidTurnUserMessage } from '@/app/session/hooks/use-prompt-actions/rewind'
import { textPart, toChatMessages } from '@/lib/chat-messages'
import { toolCallOwnerMessageId } from '@/lib/chat-messages/tool-parts'
import { $sessionStates } from '@/store/session-states'

import recorded from './reused-tool-id-events.json'
import { renderMessageStream } from './test-harness'

const SID = 'fixture-session-0001'
const beta = recorded[10].event as GatewayEvent<'tool.complete'>
const started = recorded[8].event as GatewayEvent<'tool.start'>
let clock: ReturnType<typeof vi.spyOn>

const parts = (h: ReturnType<typeof renderMessageStream>) =>
  h
    .state()
    .messages.flatMap(message => message.parts)
    .filter(part => part.type === 'tool-call')

beforeEach(() => {
  clock = vi.spyOn(Date, 'now').mockReturnValue(Date.parse(recorded[0].observedAt))
  $sessionStates.set({})
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $sessionStates.set({})
})

function mount() {
  const h = renderMessageStream(SID)
  const dedupe = createGatewayEventDedupe()

  const send = (event: GatewayEvent) => {
    const admitted = dedupe.admit(event)

    if (admitted) {
      act(() => h.handleEvent(event))
    }

    return admitted
  }

  const finish = () => {
    for (const row of recorded) {
      clock.mockReturnValue(Date.parse(row.observedAt))
      expect(send(row.event as GatewayEvent)).toBe(true)
    }
  }

  return { h, send, finish }
}

it('does not let the old completion resolve a pending later reuse of the same id', () => {
  const { h, send, finish } = mount()
  finish()
  const originalMessages = structuredClone(h.state().messages)
  const originalParts = structuredClone(parts(h))
  clock.mockReturnValue(Date.parse('2026-11-03T19:38:00Z'))
  // A genuine later user turn, not a repeated start in the original turn.
  h.states.set(
    SID,
    appendMidTurnUserMessage(h.state(), {
      id: 'newer-user-turn',
      role: 'user',
      parts: [textPart('Repeat the beta read in a new turn.')]
    })
  )
  expect(send({ type: 'message.start', session_id: SID, seq: 20, payload: {} })).toBe(true)
  expect(send({ ...started, seq: 21 })).toBe(true)
  expect(parts(h)).toHaveLength(4)
  const pendingBefore = structuredClone(parts(h)[3])
  expect(pendingBefore.result).toBeUndefined()
  expect(pendingBefore.completedAt).toBeUndefined()
  const ownerBefore = toolCallOwnerMessageId(h.state().messages, recorded[10].event.payload, 'complete')
  expect(ownerBefore).toBeTruthy()
  const stateBefore = structuredClone(h.state())

  expect(send(structuredClone(beta))).toBe(true)
  expect(parts(h)).toHaveLength(4)
  expect(parts(h)[3]).toEqual(pendingBefore)
  expect(toolCallOwnerMessageId(h.state().messages, recorded[10].event.payload, 'complete')).toBe(ownerBefore)
  expect(h.state()).toEqual(stateBefore)

  expect(send({ ...beta, seq: 22, payload: { ...beta.payload, result: { content: 'later occurrence' } } })).toBe(true)
  expect(parts(h)).toHaveLength(4) // the genuine completion must not create a fifth occurrence
  expect(parts(h)[3].result).toEqual({ content: 'later occurrence' })
  expect(parts(h)[3].timestamp).toBe(pendingBefore.timestamp)
  expect(parts(h)[3].completedAt).toBe(Date.now() / 1000)
  const ownerMessage = h.state().messages.find(message => message.parts.includes(parts(h)[3]))
  expect(ownerMessage?.id).toBe(ownerBefore)
  expect(parts(h).slice(0, 3)).toEqual(originalParts)
  expect(h.state().messages.slice(0, originalMessages.length)).toEqual(originalMessages)
})

it('keeps ownership after the finished turn is rebuilt from history', () => {
  const { h, send, finish } = mount()
  finish()

  const toolRows = recorded.flatMap(({ event }) =>
    event.type === 'tool.complete' && event.payload && 'tool_id' in event.payload ? [event.payload] : []
  )

  // The settled turn as durable history hydrates it: no live-only part metadata.
  const history = toChatMessages([
    {
      role: 'assistant',
      content: 'Synthetic qualification data only. No tools are executed.',
      tool_calls: toolRows.map(row => ({
        id: row.tool_id,
        type: 'function',
        function: { name: row.name, arguments: JSON.stringify(row.args) }
      }))
    },
    ...toolRows.map(row => ({
      role: 'tool' as const,
      tool_call_id: row.tool_id,
      tool_name: row.name,
      content: JSON.stringify(row.result)
    })),
    { role: 'assistant', content: 'Fixture completed.' }
  ])

  expect(history.flatMap(message => message.parts).filter(part => part.type === 'tool-call')).toHaveLength(3)
  h.states.set(SID, { ...h.state(), messages: history })
  clock.mockReturnValue(Date.parse('2026-11-03T19:38:00Z'))
  h.states.set(
    SID,
    appendMidTurnUserMessage(h.state(), {
      id: 'reloaded-newer-user-turn',
      role: 'user',
      parts: [textPart('Repeat the beta read after the reload.')]
    })
  )
  expect(send({ type: 'message.start', session_id: SID, seq: 20, payload: {} })).toBe(true)
  expect(send({ ...started, seq: 21 })).toBe(true)
  const pendingBefore = structuredClone(parts(h)[3])
  expect(pendingBefore.result).toBeUndefined()

  expect(send(structuredClone(beta))).toBe(true)
  expect(parts(h)).toHaveLength(4)
  expect(parts(h)[3]).toEqual(pendingBefore)
})

it('still completes a reused id when the backend restarted the session counter', () => {
  const { h, send, finish } = mount()
  finish()
  // Past the transport window: the backend re-numbered this session from 1.
  clock.mockReturnValue(Date.parse('2026-11-03T19:40:00Z'))
  h.states.set(
    SID,
    appendMidTurnUserMessage(h.state(), {
      id: 'counter-reset-user-turn',
      role: 'user',
      parts: [textPart('Repeat the beta read after a counter reset.')]
    })
  )
  expect(send({ type: 'message.start', session_id: SID, seq: 1, payload: {} })).toBe(true)
  expect(send({ ...started, seq: started.seq })).toBe(true)
  expect(parts(h)).toHaveLength(4)

  // Same seq and tool ID as the earlier completion, but a genuinely new run.
  expect(send({ ...beta, payload: { ...beta.payload, result: { content: 'after reset' } } })).toBe(true)
  expect(parts(h)).toHaveLength(4)
  expect(parts(h)[3].result).toEqual({ content: 'after reset' })
})
