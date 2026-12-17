import type { GatewayEvent } from '@hermes/shared'
// A turn a messaging platform admitted (#167712): the open chat streams the reply live, but its prompt
// was only drawn by the stored read after the turn, so the reply ran under the previous turn's.
import { act, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'
import { STREAM_DELTA_FLUSH_MS } from './utils'

const SID = 'foreign-prompt-session'

const earlierTurn: SessionMessage[] = [
  { id: 1, role: 'user', content: 'first telegram message', timestamp: 1 },
  { id: 2, role: 'assistant', content: 'first reply', timestamp: 2 }
]

let stream: MessageStreamHarness

const emit = (event: Omit<GatewayEvent, 'session_id'>) => act(() => stream.handleEvent({ ...event, session_id: SID }))

const readStored = (rows: SessionMessage[]) =>
  act(() => {
    stream.states.set(SID, { ...stream.state(), messages: toChatMessages(rows) })
  })

const text = (message: ChatMessage) => message.parts.map(part => ('text' in part ? part.text : '')).join('')

const drawn = () =>
  stream
    .state()
    .messages.filter(message => !message.hidden)
    .map(message => [message.role, text(message)])

describe('a messaging turn draws its prompt when it starts', () => {
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  it('draws the prompt above the streamed reply', async () => {
    vi.useFakeTimers()
    stream = renderMessageStream(SID)
    readStored(earlierTurn)

    emit({ payload: { prompt: 'second telegram message', turn_id: 'turn-2' }, type: 'message.start' })
    emit({ payload: { text: 'second reply' }, type: 'message.delta' })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(STREAM_DELTA_FLUSH_MS)
    })

    expect(drawn()).toEqual([
      ['user', 'first telegram message'],
      ['assistant', 'first reply'],
      ['user', 'second telegram message'],
      ['assistant', 'second reply']
    ])
  })

  it('keeps one prompt when the turn already has its row', () => {
    stream = renderMessageStream(SID)
    readStored([...earlierTurn, { id: 3, role: 'user', content: 'typed here', timestamp: 3 }])

    emit({ payload: { prompt: 'typed here', turn_id: 'turn-3' }, type: 'message.start' })

    expect(drawn().filter(([role]) => role === 'user')).toEqual([
      ['user', 'first telegram message'],
      ['user', 'typed here']
    ])
  })

  it('draws nothing for a turn without a prompt', () => {
    stream = renderMessageStream(SID)
    readStored(earlierTurn)

    emit({ payload: {}, type: 'message.start' })

    expect(drawn()).toEqual([
      ['user', 'first telegram message'],
      ['assistant', 'first reply']
    ])
  })
})
