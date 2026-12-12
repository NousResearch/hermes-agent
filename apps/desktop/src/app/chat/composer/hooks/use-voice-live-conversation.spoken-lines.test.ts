// @vitest-environment jsdom
// A live engine's own spoken words (its "On it" around a task, small talk it answers itself) go to
// the chat's captions only; Hermes' answer it reads out is already in the chat and is not repeated,
// and none of it is ever submitted, steered or given to a model.
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveTranscriptFragment, VoiceLiveHandlers } from '@/lib/voice-live'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

const transport = vi.hoisted(() => ({
  handlers: [] as VoiceLiveHandlers[],
  sessions: [] as { speak: ReturnType<typeof vi.fn> }[]
}))

vi.mock('@/lib/voice-live', async importOriginal => {
  const actual = (await importOriginal()) as Record<string, unknown>

  return {
    ...actual,
    VoiceLiveSession: class {
      activeDelegationId: null | string = null
      close = vi.fn()
      connected = true
      instruct = vi.fn()
      progress = vi.fn()
      sessionId: null | string = null
      setMuted = vi.fn()
      speak = vi.fn()
      think = vi.fn()
      wrapUp = vi.fn()
      contextWindow = () => []

      constructor(handlers: VoiceLiveHandlers) {
        transport.handlers.push(handlers)
        transport.sessions.push(this)
      }

      async start(): Promise<void> {}
    }
  }
})

const said = (text: string): LiveTranscriptFragment => ({ endMs: 0, speaker: 'assistant', startMs: 0, text })

beforeEach(() => {
  transport.handlers.length = 0
  transport.sessions.length = 0
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('live voice spoken lines', () => {
  it("captions the voice's own words, never the answer it reads out, and submits only the request", async () => {
    const turn = { reply: null as null | { id: string; pending: boolean; text: string } }
    const onSpokenLine = vi.fn()
    const onSubmit = vi.fn()
    const onSteer = vi.fn(async () => true)

    const hook = renderHook(
      ({ busy }) =>
        useVoiceLiveConversation({
          busy,
          consumePendingResponse: () => {
            turn.reply = null
          },
          enabled: true,
          onSpokenLine,
          onSteer,
          onSubmit,
          pendingResponse: () => turn.reply,
          seedHistory: () => []
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) =>
      act(async () => {
        await vi.advanceTimersByTimeAsync(ms)
      })

    // "Which is warmer today, Rome or Lisbon?" → the voice says it is on it while it hands off.
    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said('On it, '))
      handlers.onTranscript?.(said("I'll compare the forecasts."))
      handlers.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'Which is warmer today, Rome or Lisbon?' }])
    })
    hook.rerender({ busy: true })
    await wait(500)
    act(() => handlers.onSpeakingChange?.(false))
    await wait(1_500)
    expect(onSpokenLine.mock.calls).toEqual([["On it, I'll compare the forecasts."]])

    // Hermes answers; the voice reads that answer out.
    const answer = 'Rome is warmer today at 24 degrees. Lisbon is at 22.'
    turn.reply = { id: 'a1', pending: false, text: answer }
    hook.rerender({ busy: false })
    await wait(2_500)
    expect(session.speak).toHaveBeenCalledWith('d1', answer)

    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said('Rome is warmer today at 24 degrees. '))
      handlers.onTranscript?.(said('Lisbon is at 22.'))
      handlers.onSpeakingChange?.(false)
    })
    await wait(2_000)
    expect(onSpokenLine).toHaveBeenCalledTimes(1)

    // Small talk it answers itself after the task is a caption too.
    act(() => {
      handlers.onTranscript?.(said("You're welcome, enjoy the sun!"))
    })
    await wait(2_000)
    expect(onSpokenLine).toHaveBeenLastCalledWith("You're welcome, enjoy the sun!")

    // Only the user's request ever became a turn.
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]?.[0]).toBe('Which is warmer today, Rome or Lisbon?')
    expect(onSteer).not.toHaveBeenCalled()
  })
})
