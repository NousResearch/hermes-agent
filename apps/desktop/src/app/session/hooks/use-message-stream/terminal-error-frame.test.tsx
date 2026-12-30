import { act, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { TRANSLATIONS } from '@/i18n'
import { chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { errorCardText } from '@/lib/error-surface-copy'

import { seedSubmitTurn } from '../use-prompt-actions/submit'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'

let stream: MessageStreamHarness

function mountStream() {
  stream = renderMessageStream(SID)
}

const start = () => act(() => stream.handleEvent({ payload: {}, session_id: SID, type: 'message.start' }))

const delta = (text: string) =>
  act(() => stream.handleEvent({ payload: { text }, session_id: SID, type: 'message.delta' }))

const completeWithError = (payload: Record<string, unknown>) =>
  act(() => stream.handleEvent({ payload: { status: 'error', ...payload }, session_id: SID, type: 'message.complete' }))

const complete = (payload: Record<string, unknown>) =>
  act(() => stream.handleEvent({ payload, session_id: SID, type: 'message.complete' }))

function getState(): ClientSessionState {
  return stream.state()
}

function lastAssistant() {
  return [...getState().messages].reverse().find(m => m.role === 'assistant' && !m.hidden)
}

describe('terminal error message.complete frames', () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('marks the bubble failed from the structured error field, not the text heuristic', async () => {
    mountStream()
    await start()
    await delta('…')

    // "Error: <detail>" does not match the legacy completionErrorText regexes.
    await completeWithError({ text: 'Error: invalid model slug', error: 'invalid model slug', recoverable: true })

    const bubble = lastAssistant()
    expect(bubble?.error).toBe('invalid model slug')
    expect(getState().busy).toBe(false)
    expect(getState().awaitingResponse).toBe(false)
  })

  it.each([
    { resets_at: 4_000_000_000, retryable: true },
    { retryable: false, tools_may_have_run: true }
  ])('draws the same rate-limit guidance live and after a reload (%o)', async fields => {
    const message = 'Available now with /model: a/one:free.\n\nFor a higher limit: https://portal.example/upgrade'
    const error = 'HTTP 429: This model is at its fair-share limit.'
    const error_surface = { code: 'rate_limit', layer: 'provider', message, provider: 'nous', ...fields }

    mountStream()
    await start()
    await completeWithError({ error, error_surface, text: `Rate limited.\n\n${message}` })

    const reloaded = toChatMessages([
      { content: 'hi', role: 'user', timestamp: 1 },
      {
        content: 'Your request was not processed.',
        display_kind: 'failed_turn',
        display_metadata: { error, error_surface },
        role: 'assistant',
        timestamp: 2
      }
    ]).find(row => row.error)

    for (const card of [lastAssistant(), reloaded]) {
      expect(card?.error).toBe(error)
      expect(errorCardText(TRANSLATIONS.en.assistant.thread, card?.errorSurface).body).toContain(message)
    }
  })

  it('keeps the visible reply when an aborted stream ends with an empty error frame', async () => {
    mountStream()
    await start()
    await delta('Already visible')
    await completeWithError({ text: '', error: 'Stream closed before completion' })

    const bubble = lastAssistant()
    expect(chatMessageText(bubble!)).toBe('Already visible')
    expect(bubble?.error).toBe('Stream closed before completion')
    expect(bubble?.pending).toBe(false)
  })

  it('settles each turn once across failure, seal and prompt reservation interleavings', async () => {
    for (const shape of ['empty', 'delta', 'sealed']) {
      for (const prompt of ['redirect', `user-queued-${SID}`]) {
        for (const position of [0, 1, 2]) {
          for (const reverse of [true, false]) {
            mountStream()
            await start()
            const text = shape === 'empty' ? '' : 'Visible'
            if (text) {
              await delta(text)
            }
            if (shape === 'sealed') {
              await act(() => stream.handleEvent({ payload: { text, already_streamed: true }, session_id: SID, type: 'message.interim' }))
            }
            const events = [
              () => act(() => stream.handleEvent({ payload: { message: 'Disconnected' }, session_id: SID, type: 'error' })),
              () => completeWithError({ text: position === 2 ? 'Vis' : '', partial: position === 2 && !!text, error: 'Disconnected unexpectedly' })
            ]
            if (reverse) {
              events.reverse()
            }
            events.splice(position, 0, () => act(() => {
              const state = getState()
              stream.states.set(SID, { ...state, messages: [...state.messages,
                { role: 'user', id: prompt, parts: [{ type: 'text', text: 'Next' }] }
              ] })
            }))
            for (const event of events) {
              await event()
            }
            const replies = getState().messages.filter(m => m.role === 'assistant' && !m.hidden)
            expect(replies.map(m => [chatMessageText(m), m.error, Boolean(m.interim)])).toEqual([
              [text, 'Disconnected unexpectedly', false]
            ])
            for (const [id, started] of [['first', false], ['second', false], ['third', true]] as const) {
              stream.states.set(SID, seedSubmitTurn(getState(), Date.now(), id, () => ({
                id, role: 'user', parts: [{ type: 'text', text: 'Retry' }]
              })))
              if (started) {
                await start()
              }
              const pair = [
                () => act(() => stream.handleEvent({ payload: { message: id }, session_id: SID, type: 'error' })),
                () => completeWithError({ text: '', error: id })
              ]
              for (const event of reverse ? pair.reverse() : pair) {
                await event()
              }
            }
            expect(getState().messages.filter(m => m.error).map(m => m.error)).toEqual([
              'Disconnected unexpectedly', 'first', 'second', 'third'
            ])
            cleanup()
          }
        }
      }
    }
  })

  it('does not adopt the previous reply when the next turn fails before its first delta', async () => {
    mountStream()
    await start()
    await delta('Earlier')
    await complete({ text: 'Earlier', status: 'complete' })
    await start()
    await completeWithError({ text: '', error: 'Disconnected' })
    expect(getState().messages.map(m => [chatMessageText(m), m.error])).toEqual([
      ['Earlier', undefined], ['', 'Disconnected']
    ])
  })

  it.each(['heartbeat', 'queued', 'bare first', 'complete first'])('retains the detailed failure across %s', async shape => {
    mountStream()
    await start()
    await delta('Visible')
    const detail = 'Stream closed before completion'
    const bareFirst = shape === 'heartbeat' || shape === 'bare first'
    if (shape === 'heartbeat') {
      await act(() => stream.handleEvent({ payload: { running: false }, session_id: SID, type: 'session.info' }))
    }
    const bare = () => act(() => stream.handleEvent({
      payload: { message: bareFirst ? detail : 'Stream closed' }, session_id: SID, type: 'error'
    }))
    if (bareFirst) {
      await bare()
    }
    await completeWithError({ text: '', error: bareFirst ? 'Stream closed' : detail })
    if (shape === 'queued') {
      const state = getState()
      stream.states.set(SID, { ...state, messages: [...state.messages,
        { role: 'user', id: `user-queued-${SID}`, parts: [{ type: 'text', text: 'Next' }] }
      ] })
    }
    if (!bareFirst) {
      await bare()
    }
    const expected = [['Visible', detail]]
    expect(getState().messages.filter(m => m.role === 'assistant').map(m => [chatMessageText(m), m.error])).toEqual(expected)
  })

  it('keeps the heartbeat reply available for its own completion after a separate compression error', async () => {
    mountStream()
    await start()
    await delta('Answer')
    await act(() => stream.handleEvent({ payload: { running: false }, session_id: SID, type: 'session.info' }))
    await act(() => stream.handleEvent({ payload: { message: 'compression failed: busy' }, session_id: SID, type: 'error' }))
    await complete({ text: 'Answer', status: 'complete' })
    expect(getState().messages.map(m => [chatMessageText(m), m.error])).toEqual([
      ['Answer', undefined], ['', 'compression failed: busy']
    ])
  })

  it('keeps an unrelated later compression error separate from the failed reply', async () => {
    mountStream()
    await start()
    await delta('Already visible')
    await completeWithError({ text: '', error: 'Stream closed' })
    await act(() => stream.handleEvent({ payload: { message: 'compression failed: busy' }, session_id: SID, type: 'error' }))
    expect(getState().messages.map(m => [chatMessageText(m), m.error])).toEqual([
      ['Already visible', 'Stream closed'], ['', 'compression failed: busy']
    ])
  })

  it('keeps streamed partial text visible on a partial failure', async () => {
    mountStream()
    await start()
    await delta('half an ans')

    await completeWithError({
      text: 'half an ans',
      error: 'connection reset mid-stream',
      partial: true,
      recoverable: true
    })

    const bubble = lastAssistant()
    expect(bubble?.error).toBe('connection reset mid-stream')
    expect(chatMessageText(bubble!)).toBe('half an ans')
    expect(bubble?.pending).toBe(false)
  })

  it('falls back to the frame text when no error field is present', async () => {
    mountStream()
    await start()
    await delta('…')

    await completeWithError({ text: 'Error: something broke' })

    const bubble = lastAssistant()
    expect(bubble?.error).toBe('Error: something broke')
  })

  it('attaches the structured error_surface descriptor to the failed bubble', async () => {
    mountStream()
    await start()
    await delta('…')

    await completeWithError({
      text: 'Error: rate limited',
      error: 'rate limited',
      error_surface: { layer: 'provider', code: 'rate_limit', retryable: true },
      recoverable: true
    })

    const bubble = lastAssistant()
    expect(bubble?.error).toBe('rate limited')
    expect(bubble?.errorSurface).toEqual({ layer: 'provider', code: 'rate_limit', retryable: true })
  })

  it('ignores a garbled error_surface payload (older/foreign backends)', async () => {
    mountStream()
    await start()
    await delta('…')

    await completeWithError({
      text: 'Error: kaput',
      error: 'kaput',
      error_surface: { layer: 'not-a-layer', code: 42 },
      recoverable: true
    })

    const bubble = lastAssistant()
    expect(bubble?.error).toBe('kaput')
    expect(bubble?.errorSurface).toBeUndefined()
  })

  it('settles a reply the gateway reports complete as an answer, even when it reads like an HTTP error', async () => {
    mountStream()
    await start()
    await delta('HTTP 200 OK')

    await complete({ status: 'complete', text: 'HTTP 200 OK' })

    const bubble = lastAssistant()
    expect(bubble?.error).toBeUndefined()
    expect(chatMessageText(bubble!)).toBe('HTTP 200 OK')
    expect(bubble?.pending).toBe(false)
  })

  it('still reads a provider failure from the text when the frame carries no status', async () => {
    mountStream()
    await start()
    await delta('…')

    await complete({ text: 'HTTP 500 upstream' })

    expect(lastAssistant()?.error).toBe('HTTP 500 upstream')
  })
})
