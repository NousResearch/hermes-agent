// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

// GPT-Live's transport gives up on a reading the voice never started (voice-live-commentary.ts) and
// says so (`onSpeechUnheard`): Hermes' finished answer must not be lost with it, nor said twice over.

const transport = vi.hoisted(() => ({
  handOffs: 0,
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
      // Like the GPT-Live transport, each hand-off gets an id its reading is reported by.
      speak = vi.fn(() => ++transport.handOffs)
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

interface VoiceReply {
  bubbles: { correction: number; id: string; text: string }[]
  corrections: number
  id: string
  pending: boolean
  stopped?: boolean
  text: string
}

const voiceReply = (pending: boolean, [id, text]: [string, string]): VoiceReply => ({
  bubbles: [{ correction: 0, id, text }],
  corrections: 0,
  id,
  pending,
  text
})

/** The id the transport gave the latest hand-off of `content`. */
const idOf = (speak: ReturnType<typeof vi.fn>, content: string): number[] => {
  const index = speak.mock.calls.findLastIndex(([, text]) => text === content)

  return [speak.mock.results[index].value as number]
}

beforeEach(() => {
  transport.handlers.length = 0
  transport.sessions.length = 0
  vi.useFakeTimers()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

it('a finished answer the voice never started reading is offered once more, and never a third time', async () => {
  let reply: null | VoiceReply = null
  const hook = renderHook(
    ({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        onSubmit: vi.fn(),
        pendingResponse: () => reply,
        seedHistory: () => []
      }),
    { initialProps: { busy: false } }
  )
  const wait = (ms: number) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

  await act(async () => {
    await hook.result.current.start()
  })
  const handlers = transport.handlers.at(-1)!
  const session = transport.sessions.at(-1)!
  act(() => {
    void handlers.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'weather in Lisbon' }])
  })
  hook.rerender({ busy: true })
  await wait(3_000)
  reply = voiceReply(false, ['a1', 'Lisbon is 14 degrees and clear.'])
  hook.rerender({ busy: false })
  await wait(2_000)
  expect(session.speak.mock.calls.filter(([id]) => id === 'd1')).toHaveLength(1)

  // The transport gave up on that reading: the voice produced nothing for it.
  act(() =>
    handlers.onSpeechUnheard?.(
      idOf(session.speak, 'Lisbon is 14 degrees and clear.'),
      'd1',
      'Lisbon is 14 degrees and clear.'
    )
  )
  await wait(400)
  act(() =>
    handlers.onSpeechUnheard?.(
      idOf(session.speak, 'Lisbon is 14 degrees and clear.'),
      'd1',
      'Lisbon is 14 degrees and clear.'
    )
  )
  await wait(2_000)

  expect(session.speak.mock.calls.filter(([id]) => id === 'd1')).toEqual([
    ['d1', 'Lisbon is 14 degrees and clear.'],
    ['d1', 'Lisbon is 14 degrees and clear.']
  ])

  // A newer request whose reply is still streaming: the voice read its first hand-off, the next one
  // went unheard. Only that one is offered again, though it repeats a sentence the voice already said.
  act(() => {
    void handlers.onDelegation('d2', [{ endMs: 3, speaker: 'user', startMs: 2, text: 'is the museum open?' }])
  })
  hook.rerender({ busy: true })
  await wait(3_000)
  reply = voiceReply(true, ['a2', 'Yes. It is'])
  await wait(400)
  // The transport reports which reading the voice started (voice-live-commentary.ts).
  act(() => handlers.onSpeechHeard?.(idOf(session.speak, 'Yes.')))
  act(() => handlers.onSpeakingChange?.(true))
  await wait(400)
  act(() => handlers.onSpeakingChange?.(false))
  reply = voiceReply(true, ['a2', 'Yes. It is open. Yes. Doors at nine. More'])
  await wait(400)
  act(() =>
    handlers.onSpeechUnheard?.(
      idOf(session.speak, 'It is open. Yes. Doors at nine.'),
      'd2',
      'It is open. Yes. Doors at nine.'
    )
  )
  await wait(2_000)

  expect(session.speak.mock.calls.filter(([id]) => id === 'd2')).toEqual([
    ['d2', 'Yes.'],
    ['d2', 'It is open. Yes. Doors at nine.'],
    ['d2', 'It is open. Yes. Doors at nine.']
  ])

  // A hand-off queued behind the reading being voiced: the voice's words for that reading do not
  // count as hearing it, so when its own reading never starts it is still offered again.
  act(() => {
    void handlers.onDelegation('d3', [{ endMs: 5, speaker: 'user', startMs: 4, text: 'and the cafe?' }])
  })
  hook.rerender({ busy: true })
  await wait(3_000)
  reply = voiceReply(true, ['a3', 'First sentence. Second'])
  await wait(400)
  act(() => handlers.onSpeechHeard?.(idOf(session.speak, 'First sentence.')))
  act(() => handlers.onTranscript?.({ endMs: 7, speaker: 'assistant', startMs: 6, text: 'First' }))
  reply = voiceReply(true, ['a3', 'First sentence. Second sentence. Third'])
  await wait(400)
  act(() => handlers.onTranscript?.({ endMs: 8, speaker: 'assistant', startMs: 7, text: ' sentence.' }))
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, 'Second sentence.'), 'd3', 'Second sentence.'))
  await wait(2_000)

  expect(session.speak.mock.calls.filter(([id]) => id === 'd3')).toEqual([
    ['d3', 'First sentence.'],
    ['d3', 'Second sentence.'],
    ['d3', 'Second sentence.']
  ])
})

async function mountCall() {
  const state = { reply: null as null | VoiceReply }
  // What the runtime's Stop bookkeeping reported (a pending interrupt). The hook no longer reads
  // it: a stopped reply only pauses. The race cases set it as the runtime did, so a hook that took
  // it as confirmation would be caught discarding a reply that a refused Stop restores.
  const stop = { pending: false }
  const onSubmit = vi.fn()
  const hook = renderHook(
    ({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          state.reply = null
        },
        enabled: true,
        onSubmit,
        pendingResponse: () => state.reply,
        ...({ stopPending: () => stop.pending } as object),
        seedHistory: () => []
      }),
    { initialProps: { busy: false } }
  )
  const wait = (ms: number) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

  await act(async () => {
    await hook.result.current.start()
  })
  const handlers = transport.handlers.at(-1)!
  const session = transport.sessions.at(-1)!
  const said = (id: string) => session.speak.mock.calls.filter(([callId]) => callId === id)

  /** A request whose finished answer `text` arrives after a moment of work. */
  const answer = async (id: string, words: string, text: string, startMs: number) => {
    act(() => {
      void handlers.onDelegation(id, [{ endMs: startMs + 1, speaker: 'user', startMs, text: words }])
    })
    hook.rerender({ busy: true })
    await wait(3_000)
    state.reply = voiceReply(false, [`a-${startMs}`, text])
    hook.rerender({ busy: false })
    await wait(2_000)
  }

  return { answer, handlers, hook, onSubmit, said, session, state, stop, wait }
}

it('a retry waiting for quiet is dropped once the original reading starts late, by audio or by transcript alone', async () => {
  const { answer, handlers, hook, said, session, state, wait } = await mountCall()
  const lisbon = 'Lisbon is 14 degrees and clear.'

  await answer('d1', 'weather in Lisbon', lisbon, 0)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, lisbon), 'd1', lisbon))
  // The original reading starts after all: its audio plays, then ends.
  act(() => handlers.onSpeakingChange?.(true))
  await wait(1_000)
  act(() => handlers.onSpeakingChange?.(false))
  await wait(2_000)
  expect(said('d1')).toEqual([['d1', lisbon]])

  const rome = 'Rome is 20 degrees.'
  await answer('d2', 'and Rome?', rome, 10)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, rome), 'd2', rome))
  // Only its transcript shows it (the audio probe missed it).
  act(() => handlers.onTranscript?.({ endMs: 21, speaker: 'assistant', startMs: 20, text: 'Rome is 20 degrees.' }))
  await wait(2_000)
  expect(said('d2')).toEqual([['d2', rome]])

  // The voice answering the user in between is not that reading: the retry still comes, in quiet.
  const oslo = 'Oslo is 3 degrees.'
  await answer('d3', 'and Oslo?', oslo, 30)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, oslo), 'd3', oslo))
  act(() => handlers.onTranscript?.({ endMs: 41, speaker: 'user', startMs: 40, text: 'how is it going?' }))
  act(() => handlers.onSpeakingChange?.(true))
  act(() => handlers.onTranscript?.({ endMs: 43, speaker: 'assistant', startMs: 42, text: 'Almost there.' }))
  await wait(1_000)
  act(() => handlers.onSpeakingChange?.(false))
  await wait(4_000)
  expect(said('d3')).toEqual([
    ['d3', oslo],
    ['d3', oslo]
  ])

  // Still streaming: the reading timed out, then starts late before the retry goes out (nothing
  // else of the reply was queued behind it), so its sentence is not handed over a second time.
  act(() => {
    void handlers.onDelegation('d4', [{ endMs: 51, speaker: 'user', startMs: 50, text: 'and Bern?' }])
  })
  hook.rerender({ busy: true })
  await wait(3_000)
  state.reply = voiceReply(true, ['a-50', 'Bern is 9 degrees. It'])
  await wait(400)
  act(() => {
    handlers.onSpeechUnheard?.(idOf(session.speak, 'Bern is 9 degrees.'), 'd4', 'Bern is 9 degrees.')
    handlers.onTranscript?.({ endMs: 53, speaker: 'assistant', startMs: 52, text: 'Bern is' })
  })
  await wait(2_000)
  expect(said('d4')).toEqual([['d4', 'Bern is 9 degrees.']])

  // A whitespace-only transcript fragment is no reading (the transport drops it too): settled or
  // still streaming, the timed-out hand-off still gets its retry.
  const kyiv = 'Kyiv is 5 degrees.'
  await answer('d5', 'and Kyiv?', kyiv, 60)
  act(() => {
    handlers.onSpeechUnheard?.(idOf(session.speak, kyiv), 'd5', kyiv)
    handlers.onTranscript?.({ endMs: 63, speaker: 'assistant', startMs: 62, text: ' ' })
  })
  await wait(2_000)
  expect(said('d5')).toEqual([
    ['d5', kyiv],
    ['d5', kyiv]
  ])

  act(() => {
    void handlers.onDelegation('d6', [{ endMs: 71, speaker: 'user', startMs: 70, text: 'and Riga?' }])
  })
  hook.rerender({ busy: true })
  await wait(3_000)
  state.reply = voiceReply(true, ['a-70', 'Riga is 4 degrees. It'])
  await wait(400)
  act(() => {
    handlers.onSpeechUnheard?.(idOf(session.speak, 'Riga is 4 degrees.'), 'd6', 'Riga is 4 degrees.')
    handlers.onTranscript?.({ endMs: 73, speaker: 'assistant', startMs: 72, text: ' ' })
  })
  await wait(2_000)
  expect(said('d6')).toEqual([
    ['d6', 'Riga is 4 degrees.'],
    ['d6', 'Riga is 4 degrees.']
  ])
})

it('every hand-off gets its own retry, and the next request hears of every sentence not heard', async () => {
  const { answer, handlers, hook, onSubmit, said, session, state, stop, wait } = await mountCall()
  const lisbon = 'Lisbon is 14 degrees and clear.'
  const rome = 'Rome is 20 degrees.'

  await answer('d1', 'weather in Lisbon', lisbon, 0)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, lisbon), 'd1', lisbon))
  await wait(1_000)
  // GPT-Live's aside fallback hands a new request over under the same id.
  await answer('d1', 'and Rome?', rome, 10)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, rome), 'd1', rome))
  await wait(1_000)

  expect(said('d1')).toEqual([
    ['d1', lisbon],
    ['d1', lisbon],
    ['d1', rome],
    ['d1', rome]
  ])

  // Two readings of one streaming reply time out, one after the other: each gets its retry.
  act(() => {
    void handlers.onDelegation('d2', [{ endMs: 21, speaker: 'user', startMs: 20, text: 'and the tasks?' }])
  })
  hook.rerender({ busy: true })
  await wait(3_000)
  state.reply = voiceReply(true, ['a-20', 'First sentence. Second'])
  await wait(400)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, 'First sentence.'), 'd2', 'First sentence.'))
  await wait(400)
  act(() => handlers.onSpeechHeard?.(idOf(session.speak, 'First sentence.')))
  state.reply = voiceReply(true, ['a-20', 'First sentence. Second sentence. Third'])
  await wait(400)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, 'Second sentence.'), 'd2', 'Second sentence.'))
  await wait(400)
  expect(said('d2')).toEqual([
    ['d2', 'First sentence.'],
    ['d2', 'First sentence.'],
    ['d2', 'Second sentence.'],
    ['d2', 'Second sentence.']
  ])

  // The user asks something new before the rest was heard: the new request is told every sentence
  // not heard yet, the one still waiting for its reading included, and the old reading is not replayed.
  state.reply = voiceReply(true, ['a-20', 'First sentence. Second sentence. Third sentence. Fourth'])
  await wait(400)
  state.reply = voiceReply(false, ['a-20', 'First sentence. Second sentence. Third sentence. Fourth sentence. Last'])
  hook.rerender({ busy: false })
  act(() => {
    void handlers.onDelegation('d3', [
      { endMs: 31, speaker: 'user', startMs: 30, text: 'Also tell me if any are urgent.' }
    ])
  })
  await wait(400)

  const context = String(onSubmit.mock.calls.at(-1)?.[1])
  expect(context).toContain('Not heard yet')
  expect(context).toContain('"Second sentence. Third sentence. Fourth sentence. Last"')
  expect(said('d2')).toHaveLength(5)

  // The user presses Stop mid-answer: nothing more of it is said, and its unheard reading is not
  // retried (the chat's stopped bubble is not a finished answer).
  await wait(5_000)
  act(() => {
    void handlers.onDelegation('d4', [{ endMs: 41, speaker: 'user', startMs: 40, text: 'list my tasks' }])
  })
  hook.rerender({ busy: true })
  await wait(3_000)
  state.reply = voiceReply(true, ['a-40', 'Task one is open. Task two'])
  await wait(400)
  expect(said('d4')).toEqual([['d4', 'Task one is open.']])
  state.reply = { ...voiceReply(false, ['a-40', 'Task one is open. Task two is done. Task']), stopped: true }
  hook.rerender({ busy: false })
  await wait(400)
  act(() => handlers.onSpeechUnheard?.(idOf(session.speak, 'Task one is open.'), 'd4', 'Task one is open.'))
  await wait(4_000)
  expect(said('d4')).toEqual([['d4', 'Task one is open.']])
})

it('a finished answer of several paragraphs ending without punctuation is handed over once, whole', async () => {
  const { answer, said } = await mountCall()

  await answer('d1', 'plan my day', 'First, the gym at seven.\n\nThen lunch with Sam\n\nFinally the dentist at four', 0)

  expect(said('d1')).toEqual([['d1', 'First, the gym at seven. Then lunch with Sam Finally the dentist at four']])
})
