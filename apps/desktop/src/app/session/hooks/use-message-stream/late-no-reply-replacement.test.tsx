// #161907 C2: the watchdog settles a silent turn and stamps the no-reply
// notice. When the terminal frame was merely late, its reply must replace the
// notice — a reply on screen with a "never answered" card is a lie.
import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { chatMessageText, textPart } from '@/lib/chat-messages'
import { withNoReplyNotice } from '@/store/session-no-reply'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'late-no-reply-session'
let stream: MessageStreamHarness

const emit = (event: GatewayEvent) => act(() => stream.handleEvent(event))

const advance = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

const assistantRows = () =>
  stream.state().messages.filter(message => message.role === 'assistant' && !message.hidden)

const noReplyCards = () => assistantRows().filter(message => message.errorSurface?.code === 'no_reply')

/** The watchdog's stamp: `markTurnWithoutReply` keeps the settled tail and
 *  puts the retry notice on it (`withNoReplyNotice`). */
const stampWatchdogNotice = () => {
  stream.states.set(SID, { ...stream.state(), messages: withNoReplyNotice(stream.state().messages) })
}

async function settledTurnWithNotice() {
  vi.useFakeTimers()
  stream = renderMessageStream(SID)
  emit({ payload: {}, session_id: SID, type: 'message.start' })
  emit({ payload: { text: 'streamed preamble' }, session_id: SID, type: 'message.delta' })
  await advance(60)
  // The 45 s silence watchdog found the turn over before its completion.
  emit({ payload: { running: false }, session_id: SID, type: 'session.info' })
  stampWatchdogNotice()
  expect(noReplyCards()).toHaveLength(1)
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

it('replaces the settled turn no-reply notice when its completion arrives late', async () => {
  await settledTurnWithNotice()

  emit({ payload: { text: 'The log is clean.' }, session_id: SID, type: 'message.complete' })

  expect(noReplyCards()).toHaveLength(0)
  expect(assistantRows().some(message => chatMessageText(message).includes('The log is clean.'))).toBe(true)
  expect(stream.state().heartbeatSettledStreamId).toBeNull()
})

it('drops an appended no-reply notice row when the late reply lands', () => {
  vi.useFakeTimers()
  stream = renderMessageStream(SID)

  // The watchdog settled a turn that had no streamed bubble at all: the notice
  // is a row of its own below the prompt.
  stream.states.set(SID, {
    ...stream.state(),
    awaitingResponse: false,
    busy: false,
    heartbeatSettledStreamId: null,
    messages: withNoReplyNotice([
      { id: 'user-q', parts: [textPart('summarize the log')], role: 'user', timestamp: 1 }
    ]),
    streamId: null,
    turnLive: false
  })

  emit({ payload: { text: 'The log is clean.' }, session_id: SID, type: 'message.complete' })

  expect(noReplyCards()).toHaveLength(0)
  expect(assistantRows().map(message => chatMessageText(message))).toEqual(['The log is clean.'])
})

it('keeps the no-reply notice when a late completion carries no reply at all', () => {
  vi.useFakeTimers()
  stream = renderMessageStream(SID)

  // A turn that really had no reply: the notice is a row of its own below the
  // prompt, and the terminal frame that follows carries no text and no error.
  // That frame is not the reply the notice denied.
  stream.states.set(SID, {
    ...stream.state(),
    awaitingResponse: false,
    busy: false,
    heartbeatSettledStreamId: null,
    messages: withNoReplyNotice([
      { id: 'user-q', parts: [textPart('summarize the log')], role: 'user', timestamp: 1 }
    ]),
    streamId: null,
    turnLive: false
  })

  emit({ payload: { text: '' }, session_id: SID, type: 'message.complete' })

  expect(noReplyCards()).toHaveLength(1)
})

it('still shows a real completion error on a settled turn that carried the notice', async () => {
  await settledTurnWithNotice()

  emit({
    payload: {
      error: 'provider exploded',
      error_surface: { code: 'provider', layer: 'provider', retryable: true },
      status: 'error',
      text: ''
    },
    session_id: SID,
    type: 'message.complete'
  })

  const failed = assistantRows().at(-1)
  expect(failed?.error).toBe('provider exploded')
  expect(failed?.errorSurface?.code).toBe('provider')
})
