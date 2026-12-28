// @vitest-environment jsdom
// A live engine's own spoken words (its "On it" around a task, small talk it answers itself) go to
// the chat's captions only; Hermes' answer it reads out (the transport marks that speech `relayed`)
// is already in the chat and is not repeated, and none of it is ever submitted, steered or given
// to a model.
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveTranscriptFragment, VoiceLiveHandlers } from '@/lib/voice-live'
import type { VoicePrompts } from '@/store/voice-prompts'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

const transport = vi.hoisted(() => ({
  /** The transport's window: every fragment as it arrives (empty unless a test fills it). */
  context: [] as LiveTranscriptFragment[],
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
      contextWindow = () => transport.context

      constructor(handlers: VoiceLiveHandlers) {
        transport.handlers.push(handlers)
        transport.sessions.push(this)
      }

      async start(): Promise<void> {}
    }
  }
})

const said = (text: string, extra: Partial<LiveTranscriptFragment> = {}): LiveTranscriptFragment => ({
  endMs: 0,
  speaker: 'assistant',
  startMs: 0,
  text,
  ...extra
})

/** What the voice says reading out text it was handed (Hermes' answer). */
const relayed = (text: string) => said(text, { relayed: true })

const heard = (text: string, utterance: number, startMs: number): LiveTranscriptFragment => ({
  endMs: startMs + 400,
  speaker: 'user',
  startMs,
  text,
  utterance
})

beforeEach(() => {
  transport.context = []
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
async function liveCall(beginSpokenLine: () => null | ((text: string) => void), voicePrompts?: VoicePrompts) {
  const turn = { reply: null as Reply }
  const onSubmit = vi.fn()
  const onSteer = vi.fn(async () => true)
  const onInterrupt = vi.fn()

  const hook = renderHook(
    ({ busy }) =>
      useVoiceLiveConversation({
        beginSpokenLine,
        busy,
        consumePendingResponse: () => {
          turn.reply = null
        },
        enabled: true,
        onInterrupt,
        onSteer,
        onSubmit,
        pendingResponse: () => turn.reply,
        seedHistory: () => [],
        voicePrompts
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

  return { handlers: transport.handlers.at(-1)!, hook, onInterrupt, onSteer, onSubmit, session: transport.sessions.at(-1)!, turn, wait }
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
    turn.reply = { bubbles: [{ correction: 0, id: 'a1', text: ANSWER }], corrections: 0, id: 'a1', pending: false, text: ANSWER }
    hook.rerender({ busy: false })
    await wait(2_500)
    expect(session.speak).toHaveBeenCalledWith('d1', ANSWER)

    act(() => {
      handlers.onSpeakingChange?.(true)
      handlers.onTranscript?.(relayed('Rome is warmer today at 24 degrees. '))
      handlers.onTranscript?.(relayed('Lisbon is at 22.'))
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
    turn.reply = { bubbles: [{ correction: 0, id: 'a1', text: ANSWER }], corrections: 0, id: 'a1', pending: false, text: ANSWER }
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
      handlers.onTranscript?.(relayed('Rome is warmer today at 24 degrees. Lisbon is at 22.'))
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
    turn.reply = { bubbles: [{ correction: 0, id: 'a1', text: ANSWER }], corrections: 0, id: 'a1', pending: false, text: ANSWER }
    hook.rerender({ busy: false })
    await wait(4_000)
    expect(session.speak).toHaveBeenCalledWith('d1', ANSWER)

    // It reads the answer (already in the chat), then the user asks how far along it is.
    act(() => handlers.onTranscript?.(relayed(ANSWER)))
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

  it("the voice's reworded reading of Hermes' answer is never a caption next to that answer", async () => {
    const show = vi.fn()
    const { handlers, hook, session, turn, wait } = await liveCall(() => show)
    const answer = 'It is done. Sunday looks better: sunny and about 55 degrees.'

    act(() => {
      handlers.onTranscript?.(said("Sure, I'll check the weather and the trails."))
      handlers.onDelegation('d1', REQUEST)
    })
    hook.rerender({ busy: true })
    await wait(2_000)
    turn.reply = { bubbles: [{ correction: 0, id: 'a1', text: answer }], corrections: 0, id: 'a1', pending: false, text: answer }
    hook.rerender({ busy: false })
    await wait(4_000)
    expect(session.speak).toHaveBeenCalledWith('d1', answer)

    // GPT-Live paraphrases what it was handed: few of its word pairs are the answer's.
    act(() => {
      handlers.onTranscript?.(relayed("That's done. Sunday looks a little better, "))
      handlers.onTranscript?.(relayed('sunny and around 55.'))
    })
    await wait(3_000)

    expect(show.mock.calls).toEqual([["Sure, I'll check the weather and the trails."]])
  })

  it('one caption per thing said: the other speaker overlapping never splits a line, a stray mark is none', async () => {
    const show = vi.fn()
    const { handlers, wait } = await liveCall(() => show)

    // The user's last word arrives after the voice began answering: both lines stay whole.
    act(() => {
      handlers.onTranscript?.(heard('How far along ', 1, 0))
      handlers.onTranscript?.(heard('are', 1, 500))
      handlers.onTranscript?.(said("I'm still ", { startMs: 1_600 }))
      handlers.onTranscript?.(heard(' you?', 1, 900))
      handlers.onTranscript?.(said('on it.', { startMs: 1_900 }))
    })
    await wait(2_000)
    act(() => handlers.onTranscript?.(heard('.', 1, 1_000)))
    await wait(20_000)

    expect(show.mock.calls).toEqual([
      ['How far along are you?', 'user'],
      ["I'm still on it."]
    ])
  })

  it("a backchannel while the user is still talking is no caption, and their words stay one row", async () => {
    const show = vi.fn()
    const { handlers, wait } = await liveCall(() => show)

    act(() => {
      handlers.onTranscript?.(heard('Perfect, ', 2, 10_000))
      handlers.onTranscript?.(said('Mm-hmm.', { startMs: 10_700 }))
      handlers.onTranscript?.(heard('Sunday it is. ', 2, 11_000))
    })
    await wait(1_000)
    act(() => {
      handlers.onTranscript?.(said('Sounds great!', { startMs: 12_000 }))
      handlers.onTranscript?.(heard('Thanks!', 2, 12_300))
    })
    await wait(1_500)
    act(() => handlers.onTranscript?.(said("You're welcome, enjoy the hike!", { startMs: 14_500 })))
    await wait(20_000)

    expect(show.mock.calls).toEqual([
      ['Perfect, Sunday it is. Thanks!', 'user'],
      ["You're welcome, enjoy the hike!"]
    ])
  })
})

describe('Words filed as "You said" are the voice\'s', () => {
  it('live repro: an exchange the captions filed never opens the next request', async () => {
    const lines: string[] = []
    const { handlers, onSubmit, wait } = await liveCall(() => text => lines.push(text))
    // GPT-Live's transcript: no question mark, and an answer too short to read as a full sentence.
    const asked = heard("What's the tallest mountain in Japan", 1, 0)
    const answer = said('Mount Fuji.', { endMs: 2_000, startMs: 1_500 })
    const weather = heard('Nice. Can you look up the weather at Mount Fuji right now', 2, 7_000)

    transport.context = [asked, answer]
    act(() => handlers.onTranscript?.(asked))
    act(() => handlers.onTranscript?.(answer))
    await wait(5_000)

    expect(lines).toEqual(["What's the tallest mountain in Japan", 'Mount Fuji.'])

    transport.context = [asked, answer, weather]
    act(() => handlers.onTranscript?.(weather))
    act(() => {
      handlers.onDelegation('d1', [asked, answer, weather])
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual([
      'Nice. Can you look up the weather at Mount Fuji right now'
    ])
  })
  it('Greptile: words the voice asked back about stay in the request they open, however long the pause', async () => {
    const { handlers, onSubmit, wait } = await liveCall(() => () => {})
    const asked = heard('Book a table', 1, 0)
    const back = said('Which day?', { endMs: 2_000, startMs: 1_500 })
    const day = heard('Tomorrow', 2, 8_000)

    transport.context = [asked, back]
    act(() => handlers.onTranscript?.(asked))
    act(() => handlers.onTranscript?.(back))
    await wait(5_000)
    transport.context = [asked, back, day]
    act(() => handlers.onTranscript?.(day))
    act(() => {
      handlers.onDelegation('d1', [asked, back, day])
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual(['Book a table Tomorrow'])
  })
  it.each([
    ['Hi', 'Hello!', "Check tomorrow's weather"],
    ['Ciao', 'Ciao!', 'Prenota per due'],
    ['Grazie', 'Figurati!', 'Prenota per due'],
    ['Grazie mille', 'Prego!', 'Prenota per due']
  ])('a voice reply to "%s" keeps it out of the next request', async (greeting, reply, request) => {
    const { handlers, onSubmit, wait } = await liveCall(() => () => {})
    const hi = heard(greeting, 1, 0)
    const hello = said(reply, { endMs: 1_200, startMs: 800 })
    const ask = heard(request, 2, 7_000)

    transport.context = [hi, hello]
    act(() => handlers.onTranscript?.(hi))
    act(() => handlers.onTranscript?.(hello))
    await wait(5_000)
    transport.context = [hi, hello, ask]
    act(() => handlers.onTranscript?.(ask))
    act(() => {
      handlers.onDelegation('d1', [hi, hello, ask])
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual([request])
  })

  it('a request the user goes on with right after a "Go on." is never filed, so it stays whole', async () => {
    const { handlers, onSubmit, wait } = await liveCall(() => () => {})
    const first = heard("Check tomorrow's forecast", 1, 0)
    const goOn = said('Go on.', { endMs: 1_000, startMs: 600 })
    const rest = heard('and find three trails', 2, 1_800)

    transport.context = [first, goOn]
    act(() => handlers.onTranscript?.(first))
    act(() => handlers.onTranscript?.(goOn))
    await wait(1_000)
    transport.context = [first, goOn, rest]
    act(() => handlers.onTranscript?.(rest))
    act(() => {
      handlers.onDelegation('d1', [first, goOn, rest])
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual(["Check tomorrow's forecast and find three trails"])
  })
})

// Independent review of #168989 (d0ff3f7c5f4): a filed exchange is the voice's only when it asked
// nothing but questions or greetings, and a hand-off that still comes for it gets its words back.
describe('Review: a filed exchange never drops request words', () => {
  it('R1: a restating ack whose hand-off lands after the caption grace keeps the user words', async () => {
    const { handlers, onSubmit, session, wait } = await liveCall(() => () => {})
    ;(session as unknown as { userWordsSettled: () => boolean }).userWordsSettled = () => true
    const asked = heard("What's the weather in Tokyo", 1, 0)
    const ack = said('The weather in Tokyo, coming right up.', { endMs: 2_500, startMs: 1_000 })

    transport.context = [asked, ack]
    act(() => handlers.onTranscript?.(asked))
    act(() => handlers.onTranscript?.(ack))
    // The captions file the exchange (the voice went quiet) before the hand-off lands.
    await wait(5_000)
    act(() => {
      handlers.onDelegation('d1', [asked, ack], { request: 'Get the current weather in Tokyo.' })
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual(["What's the weather in Tokyo"])
  })

  it('R2: two asks in one breath, the voice answers one: the work is not dropped', async () => {
    const { handlers, onSubmit, wait } = await liveCall(() => () => {})
    const asked = heard("What's two plus two, and book a table at Nopa for Friday", 1, 0)
    const answer = said('Four.', { endMs: 1_800, startMs: 1_200 })
    const more = heard('And the table', 2, 8_000)

    transport.context = [asked, answer]
    act(() => handlers.onTranscript?.(asked))
    act(() => handlers.onTranscript?.(answer))
    await wait(5_000)
    transport.context = [asked, answer, more]
    act(() => handlers.onTranscript?.(more))
    act(() => {
      handlers.onDelegation('d1', [asked, answer, more])
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual([
      "What's two plus two, and book a table at Nopa for Friday And the table"
    ])
  })

  it('R3: a Spanish request the voice acknowledged keeps its words when the hand-off comes late', async () => {
    const { handlers, onSubmit, wait } = await liveCall(() => () => {})
    const asked = heard('Busca vuelos a Madrid para el viernes', 1, 0)
    const ack = said('Claro, vuelos a Madrid el viernes.', { endMs: 2_500, startMs: 1_000 })

    transport.context = [asked, ack]
    act(() => handlers.onTranscript?.(asked))
    act(() => handlers.onTranscript?.(ack))
    // The captions file the exchange (the voice went quiet) before the hand-off lands.
    await wait(5_000)
    act(() => {
      handlers.onDelegation('d1', [asked, ack])
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual(['Busca vuelos a Madrid para el viernes'])
  })
  it('Greptile: a question that joins two things ("TCP and UDP?") is still one the voice answered', async () => {
    const { handlers, onSubmit, wait } = await liveCall(() => () => {})
    const asked = heard("What's the difference between TCP and UDP?", 1, 0)
    const answer = said('TCP is reliable and ordered; UDP is not.', { endMs: 2_000, startMs: 1_200 })
    const ask = heard('Look up the weather in Tokyo right now', 2, 8_000)

    transport.context = [asked, answer]
    act(() => handlers.onTranscript?.(asked))
    act(() => handlers.onTranscript?.(answer))
    await wait(5_000)
    transport.context = [asked, answer, ask]
    act(() => handlers.onTranscript?.(ask))
    act(() => {
      handlers.onDelegation('d1', [asked, answer, ask])
    })
    await wait(3_000)

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual(['Look up the weather in Tokyo right now'])
  })
})

describe('"Abbrechen!" that GPT-Live kept to itself', () => {
  const approval: VoicePrompts = {
    answer: vi.fn(async () => false),
    pending: () => ({ choices: [], key: 'approval:a1', kind: 'approval', question: 'Run it?', sessionId: 's1' }),
    speech: prompt => prompt.question
  }

  it.each([
    ['stops the running task', 'Abbrechen!', undefined, 1],
    ['does not when only asked about', 'Abbrechen?', undefined, 0],
    ['does not while a card waits for an answer', 'Abbrechen!', approval, 0]
  ])('%s', async (_outcome, words, prompts, stops) => {
    const { handlers, hook, onInterrupt, onSubmit, wait } = await liveCall(() => () => {}, prompts)
    const ask = heard('Reservier einen Tisch für zwei', 1, 0)

    act(() => {
      void handlers.onDelegation('d1', [ask])
    })
    hook.rerender({ busy: true })
    await wait(3_000)
    act(() => {
      void handlers.onDelegation('d1', [ask, heard(words, 2, 7_000)], { action: 'aside', request: words, utterance: 2 })
    })
    await wait(6_000)

    expect(onInterrupt).toHaveBeenCalledTimes(stops)
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })
})
