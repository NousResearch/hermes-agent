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

type Reply = null | {
  bubbles: { correction: number; id: string; text: string }[]
  corrections: number
  id: string
  pending: boolean
  text: string
}

/** A GPT-Live call driven through its handlers; `beginSpokenLine` is the composer's binding. */
async function liveCall(beginSpokenLine: () => null | ((text: string) => void)) {
  const turn = { reply: null as Reply }
  const onSubmit = vi.fn()
  const onSteer = vi.fn(async () => true)

  const hook = renderHook(
    ({ busy }) =>
      useVoiceLiveConversation({
        beginSpokenLine,
        busy,
        consumePendingResponse: () => {
          turn.reply = null
        },
        enabled: true,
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

  const wait = (ms: number) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

  return {
    handlers: transport.handlers.at(-1)!,
    hook,
    onSteer,
    onSubmit,
    session: transport.sessions.at(-1)!,
    turn,
    wait
  }
}

const REQUEST = [{ endMs: 1, speaker: 'user' as const, startMs: 0, text: 'Which is warmer today, Rome or Lisbon?' }]
const ANSWER = 'Rome is warmer today at 24 degrees. Lisbon is at 22.'

describe('live voice spoken lines', () => {
  it("captions the voice's own words, never the answer it reads out, and submits only the request", async () => {
    const show = vi.fn()
    const { handlers, hook, onSteer, onSubmit, session, turn, wait } = await liveCall(() => show)

    // "Which is warmer today, Rome or Lisbon?" → the voice says it is on it while it hands off.
    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said('On it, '))
      handlers.onTranscript?.(said("I'll compare the forecasts."))
      handlers.onDelegation('d1', REQUEST)
    })
    hook.rerender({ busy: true })
    await wait(500)
    act(() => handlers.onSpeakingChange?.(false))
    await wait(1_500)
    expect(show.mock.calls).toEqual([["On it, I'll compare the forecasts."]])

    // Hermes answers; the voice reads that answer out.
    turn.reply = {
      bubbles: [{ correction: 0, id: 'a1', text: ANSWER }],
      corrections: 0,
      id: 'a1',
      pending: false,
      text: ANSWER
    }
    hook.rerender({ busy: false })
    await wait(2_500)
    expect(session.speak).toHaveBeenCalledWith('d1', ANSWER)

    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said('Rome is warmer today at 24 degrees. '))
      handlers.onTranscript?.(said('Lisbon is at 22.'))
      handlers.onSpeakingChange?.(false)
    })
    await wait(2_000)
    expect(show).toHaveBeenCalledTimes(1)

    // Small talk it answers itself after the task is a caption too.
    act(() => {
      handlers.onTranscript?.(said("You're welcome, enjoy the sun!"))
    })
    await wait(2_000)
    expect(show).toHaveBeenLastCalledWith("You're welcome, enjoy the sun!")

    // Only the user's request ever became a turn.
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]?.[0]).toBe('Which is warmer today, Rome or Lisbon?')
    expect(onSteer).not.toHaveBeenCalled()
  })

  it('a line stays in the chat it began in when the user switches chats before it is over', async () => {
    const inFirstChat = vi.fn()
    const inOtherChat = vi.fn()
    let onScreen = inFirstChat
    const { handlers, hook } = await liveCall(() => onScreen)

    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said('Sure, one second, '))
    })
    // The user opens another chat, then hangs up while the line is still being said.
    onScreen = inOtherChat
    act(() => handlers.onTranscript?.(said('let me look.')))
    await act(async () => {
      await hook.result.current.end()
    })

    expect(inFirstChat.mock.calls).toEqual([['Sure, one second, let me look.']])
    expect(inOtherChat).not.toHaveBeenCalled()
  })

  it('an acknowledgement right before a fast answer is still its own caption', async () => {
    const show = vi.fn()
    const { handlers, hook, session, turn, wait } = await liveCall(() => show)

    // "On it, I'll check." while it hands off; Hermes answers before that audio has finished.
    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said("On it, I'll check."))
      handlers.onDelegation('d1', REQUEST)
    })
    hook.rerender({ busy: true })
    await wait(1_000)
    turn.reply = {
      bubbles: [{ correction: 0, id: 'a1', text: ANSWER }],
      corrections: 0,
      id: 'a1',
      pending: false,
      text: ANSWER
    }
    hook.rerender({ busy: false })
    await wait(250)
    act(() => handlers.onSpeakingChange?.(false))

    // The voice is handed the answer 600 ms later and reads it straight away, before the line's
    // settle timer would have closed "On it" on its own.
    for (let tick = 0; tick < 20 && !session.speak.mock.calls.length; tick += 1) {
      await wait(50)
    }

    expect(session.speak).toHaveBeenCalledWith('d1', ANSWER)
    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said('Rome is warmer today at 24 degrees. Lisbon is at 22.'))
      handlers.onSpeakingChange?.(false)
    })
    await wait(3_000)

    expect(show.mock.calls).toEqual([["On it, I'll check."]])
  })

  it("a follow-up the voice answers itself shows the user's words and that answer, restated result included", async () => {
    const show = vi.fn()
    const { handlers, hook, session, turn, wait } = await liveCall(() => show)

    act(() => {
      void handlers.onDelegation('d1', REQUEST)
    })
    hook.rerender({ busy: true })
    await wait(2_000)
    turn.reply = {
      bubbles: [{ correction: 0, id: 'a1', text: ANSWER }],
      corrections: 0,
      id: 'a1',
      pending: false,
      text: ANSWER
    }
    hook.rerender({ busy: false })
    await wait(4_000)
    expect(session.speak).toHaveBeenCalledWith('d1', ANSWER)

    // It reads the answer (already in the chat), then the user asks how far along it is.
    act(() => handlers.onTranscript?.(said(ANSWER)))
    await wait(2_000)
    act(() => {
      handlers.onTranscript?.({ endMs: 0, speaker: 'user', startMs: 0, text: 'What have you found so far?' })
    })
    await wait(1_500)
    act(() => handlers.onTranscript?.(said("That's done: Rome is warmer today at 24 degrees.")))
    // Held until the user has been quiet a moment: no Hermes turn took the question.
    await wait(5_000)

    expect(show.mock.calls).toEqual([
      ['What have you found so far?', 'user'],
      ["That's done: Rome is warmer today at 24 degrees."]
    ])
  })

  it('empty user transcript deltas never cut what the voice is saying into separate lines', async () => {
    const show = vi.fn()
    const { handlers, wait } = await liveCall(() => show)

    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(said('Still on it, '))
      handlers.onTranscript?.({ endMs: 0, speaker: 'user', startMs: 0, text: '' })
      handlers.onTranscript?.(said('looking through the project now.'))
      handlers.onSpeakingChange?.(false)
    })
    await wait(2_000)

    expect(show.mock.calls).toEqual([['Still on it, looking through the project now.']])
  })
})
