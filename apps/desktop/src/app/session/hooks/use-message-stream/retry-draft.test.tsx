import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, waitFor } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { chatMessageText } from '@/lib/chat-messages'

import { renderMessageStream } from './test-harness'

const sessionId = 'retry-chat'
const turnId = 'turn-with-retry'

afterEach(cleanup)

function mountTurn() {
  const stream = renderMessageStream(sessionId)
  const send = async (...events: Omit<GatewayEvent, 'session_id'>[]) => {
    await act(() => {
      for (const event of events) {
        stream.handleEvent({ ...event, session_id: sessionId } as GatewayEvent)
      }
    })
  }
  const texts = () =>
    stream
      .state()
      .messages.filter(message => message.role === 'assistant')
      .map(chatMessageText)
      .filter(Boolean)

  return { send, stream, texts }
}

const begin = { type: 'message.start', payload: { turn_id: turnId } } as const
const delta = (segment: number, offset: number, text: string) =>
  ({ type: 'message.delta', payload: { turn_id: turnId, segment, offset, text } }) as const
const reset = (segment: number) => ({ type: 'message.draft_reset', payload: { turn_id: turnId, segment } }) as const

it('replaces a visible abandoned draft and rejects replays of its tokens and reset', async () => {
  const { send, texts } = mountTurn()
  const original = delta(0, 0, 'Shared opening. Abandoned.')
  await send(begin, original)
  await waitFor(() => expect(texts()).toEqual(['Shared opening. Abandoned.']))

  await send(reset(1))
  expect(texts()).toEqual([])
  await send(delta(1, 0, 'Shared opening.'), original, reset(1), delta(1, 15, ' Fresh ending.'))
  await waitFor(() => expect(texts()).toEqual(['Shared opening. Fresh ending.']))

  await send({ type: 'message.complete', payload: { text: 'Shared opening. Fresh ending.' } }, reset(1))
  expect(texts()).toEqual(['Shared opening. Fresh ending.'])
})

it('keeps a sealed reply and a completed tool when clearing a draft within the same turn', async () => {
  const { send, stream, texts } = mountTurn()
  await send(begin, delta(0, 0, 'Completed update.'))
  await send({ type: 'message.interim', payload: { turn_id: turnId, segment: 0, text: 'Completed update.' } })
  await send(
    { type: 'tool.start', payload: { name: 'read_file', tool_id: 'read-1' } },
    { type: 'tool.complete', payload: { name: 'read_file', tool_id: 'read-1' } },
    delta(1, 0, 'Old answer.'),
    reset(2),
    delta(2, 0, 'New answer.')
  )

  await waitFor(() => expect(texts()).toEqual(['Completed update.', 'New answer.']))
  expect(
    stream
      .state()
      .messages.flatMap(message => message.parts)
      .filter(part => part.type === 'tool-call')
  ).toHaveLength(1)
})
