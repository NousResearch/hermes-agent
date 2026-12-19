// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { chunkForCommentary, toLiveHistory, type VoiceLiveHandlers } from '@/lib/voice-live'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $voiceIdleTimeoutMs } from '@/store/voice-prefs'

import { delegationPrompt } from './live-voice-prompt'
import { useVoiceLiveConversation } from './use-voice-live-conversation'

/** A reply as the chat hands it to the voice: its bubbles in order, joined on a blank line. */
interface VoiceReply {
  bubbles: { correction: number; id: string; text: string }[]
  corrections: number
  id: string
  pending: boolean
  text: string
}

/** The unspoken reply as the composer's selector reads it. A bubble's third field counts the spoken
 *  correction rows above it (a steer's row enters the chat as the steer is sent). */
function voiceReply(pending: boolean, ...bubbles: [id: string, text: string, correction?: number][]): VoiceReply {
  return {
    bubbles: bubbles.map(([id, text, correction = 0]) => ({ correction, id, text })),
    corrections: Math.max(0, ...bubbles.map(([, , correction = 0]) => correction)),
    id: bubbles[0][0],
    pending,
    text: bubbles.map(([, text]) => text).join('\n\n')
  }
}

/** The same reply with a spoken correction row below everything in it (nothing answers it yet). */
const belowCorrection = (reply: VoiceReply): VoiceReply => ({ ...reply, corrections: reply.corrections + 1 })

// The live-voice toasts must not show machine strings — neither the wire close
// reasons (`connection_lost`, `closed`) nor the raw `DOMException` text a denied
// `getUserMedia` throws (#111987).
//
// The transport is the only seam in the live hook, so the fake session records
// the handlers it registers (tests drive the close/error paths directly) and
// lets `start` reject with exactly what the real `getUserMedia` would throw.
const transport = vi.hoisted(() => ({
  context: [] as { endMs: number; speaker: 'assistant' | 'user'; startMs: number; text: string }[],
  failure: null as unknown,
  geminiHandlers: [] as VoiceLiveHandlers[],
  handlers: [] as VoiceLiveHandlers[],
  socketHandlers: [] as VoiceLiveHandlers[],
  /** The Realtime socket transport has every word the user said (`userWordsSettled`). */
  socketWordsSettled: true,
  sessions: [] as {
    instruct: ReturnType<typeof vi.fn>
    progress: ReturnType<typeof vi.fn>
    speak: ReturnType<typeof vi.fn>
    think: ReturnType<typeof vi.fn>
    wrapUp: ReturnType<typeof vi.fn>
  }[]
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

      async start(): Promise<void> {
        if (transport.failure) {
          throw transport.failure
        }
      }
    }
  }
})

vi.mock('@/lib/gemini-live', () => ({
  GeminiLiveSession: class {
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
      transport.geminiHandlers.push(handlers)
      transport.sessions.push(this)
    }

    async start(): Promise<void> {
      if (transport.failure) {
        throw transport.failure
      }
    }
  }
}))

vi.mock('@/lib/realtime-socket-live', () => ({
  RealtimeSocketLiveSession: class {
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
    userWordsSettled = () => transport.socketWordsSettled

    constructor(_engine: string, handlers: VoiceLiveHandlers) {
      transport.socketHandlers.push(handlers)
      transport.sessions.push(this)
    }

    async start(): Promise<void> {}
  }
}))

const voice = en.notifications.voice

function mountLive(extra: { onReconnect?: () => void } = {}) {
  return renderHook(() =>
    useVoiceLiveConversation({
      busy: false,
      consumePendingResponse: vi.fn(),
      enabled: true,
      onSubmit: vi.fn(),
      pendingResponse: () => null,
      seedHistory: () => [],
      ...extra
    })
  )
}

/** Mount, start, and hand back the handlers the started session registered. */
async function openSession(extra: { onReconnect?: () => void } = {}): Promise<VoiceLiveHandlers> {
  const hook = mountLive(extra)

  await act(async () => {
    await hook.result.current.start()
  })

  return transport.handlers.at(-1) as VoiceLiveHandlers
}

/** Start a session whose transport fails the way the real one can. */
async function failedStart(failure: unknown): Promise<void> {
  transport.failure = failure
  const hook = mountLive()

  await act(async () => {
    await hook.result.current.start()
  })
}

function resetToasts() {
  clearNotifications()
  transport.failure = null
  transport.handlers.length = 0
  transport.geminiHandlers.length = 0
  transport.socketHandlers.length = 0
  transport.context = []
}

describe('Voice-live toast copy', () => {
  beforeEach(resetToasts)
  afterEach(cleanup)

  it('names our own close reasons in copy and passes server-sent reasons through verbatim', async () => {
    let handlers = await openSession()

    act(() => {
      handlers.onClosed('connection_lost', 127)
    })

    expect($notifications.get()[0].title).toBe(voice.liveEnded)
    expect($notifications.get()[0].message).toBe(`${voice.liveEndedConnectionLost} (127s)`)

    cleanup()
    resetToasts()
    handlers = await openSession()

    act(() => {
      handlers.onClosed('quota_exhausted', 12)
    })

    // Server strings are unbounded: no mapping, no redaction claim.
    expect($notifications.get()[0].message).toBe('quota_exhausted (12s)')
  })

  it('names the service session limit and offers to call again after an end the service caused', async () => {
    const onReconnect = vi.fn()
    let handlers = await openSession({ onReconnect })

    act(() => {
      handlers.onClosed('session_limit', 600)
    })

    const [ended] = $notifications.get()
    expect(ended.message).toBe(`${voice.liveEndedSessionLimit} (600s)`)
    expect(ended.action?.label).toBe(voice.liveCallAgain)
    ended.action?.onClick()
    expect(onReconnect).toHaveBeenCalledTimes(1)

    cleanup()
    resetToasts()
    handlers = await openSession({ onReconnect })

    act(() => {
      handlers.onClosed('quota_exhausted', 12)
    })

    // A vendor refusal is not ours to retry.
    expect($notifications.get()[0].action).toBeUndefined()
  })

  it('maps a getUserMedia DOMException to the recorder mic copy and leaves non-mic failures alone', async () => {
    await failedStart(new DOMException('The request is not allowed by the user agent.', 'NotAllowedError'))

    expect($notifications.get()[0].title).toBe(voice.couldNotStartSession)
    expect($notifications.get()[0].message).toBe(voice.microphonePermissionDenied)

    cleanup()
    resetToasts()
    await failedStart(new Error('Missing local SDP offer'))

    expect($notifications.get()[0].message).toBe('Missing local SDP offer')
  })
})

describe('GPT-Live delegation → Hermes turn', () => {
  it('sends the latest user words as the turn and the exchange as model-only context', () => {
    // The delegation event carries no text: both are reconstructed from
    // transcript deltas, fragments of one speaker concatenated as received.
    const { context, prompt } = delegationPrompt([
      { endMs: 1000, speaker: 'assistant', startMs: 0, text: 'Hi, how ' },
      { endMs: 1500, speaker: 'assistant', startMs: 1000, text: 'can I help?' },
      { endMs: 2500, speaker: 'user', startMs: 1500, text: 'What is ' },
      { endMs: 3200, speaker: 'user', startMs: 2500, text: 'the weather in Paris?' }
    ])

    expect(prompt).toBe('What is the weather in Paris?')
    expect(context).toContain('Voice assistant: Hi, how can I help?')
    expect(context).toContain('User: What is the weather in Paris?')
  })

  it('keeps a long request whole across backchannels, stopping at the last real reply', () => {
    const { prompt } = delegationPrompt([
      { endMs: 1000, speaker: 'assistant', startMs: 0, text: 'Anything else to add?' },
      { endMs: 2000, speaker: 'user', startMs: 1000, text: 'Yes, first prep the A2P call' },
      { endMs: 2200, speaker: 'assistant', startMs: 2000, text: 'Mm-hmm.' },
      { endMs: 3000, speaker: 'user', startMs: 2200, text: 'then build the dashboard' },
      { endMs: 3200, speaker: 'assistant', startMs: 3000, text: 'Okay.' },
      { endMs: 4000, speaker: 'user', startMs: 3200, text: 'and refresh UAT.' }
    ])

    expect(prompt).toBe('Yes, first prep the A2P call then build the dashboard and refresh UAT.')
  })

  it("a voice reply never cuts the user's words: only an earlier delegation bounds a request", () => {
    const asked = { endMs: 1000, speaker: 'user' as const, startMs: 0, text: 'What time is it?' }
    const context = [
      asked,
      { endMs: 1500, speaker: 'assistant' as const, startMs: 1000, text: 'Nine PM.' },
      { endMs: 2500, speaker: 'user' as const, startMs: 1500, text: 'Find dinner nearby' }
    ]

    expect(delegationPrompt(context).prompt).toBe('What time is it? Find dinner nearby')
    expect(delegationPrompt(context, asked).prompt).toBe('Find dinner nearby')
  })

  it('splits a long reply into vendor-sized commentary appends on sentence boundaries', () => {
    const sentence = 'This is a sentence about the result. '
    const chunks = chunkForCommentary(sentence.repeat(80), 400)

    expect(chunks.length).toBeGreaterThan(1)
    expect(chunks.every(chunk => chunk.length <= 400)).toBe(true)
    expect(chunks.every(chunk => chunk.endsWith('.'))).toBe(true)
    expect(chunks.join(' ')).toBe(sentence.repeat(80).trim())
  })

  it('seeds the live session with the most recent text turns within budget', () => {
    const turns = Array.from({ length: 40 }, (_, index) => ({
      role: (index % 2 === 0 ? 'user' : 'assistant') as 'assistant' | 'user',
      text: `turn ${index}`
    }))

    const history = toLiveHistory(turns, 6)

    expect(history).toHaveLength(6)
    expect(history.at(-1)?.content[0]?.text).toBe('turn 39')
    expect(history[0]?.role).toBe('user')
    expect(history.find(m => m.role === 'assistant')?.content[0]?.type).toBe('output_text')
  })
})

describe.each([
  ['gpt-live', () => transport.handlers],
  ['gemini-live', () => transport.geminiHandlers]
] as const)('%s spoken stop phrase', (mode, registered) => {
  beforeEach(resetToasts)
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  async function openWithStopWord() {
    const onStopWord = vi.fn()
    const onSubmit = vi.fn()
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode,
        onStopWord,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )

    await act(async () => {
      await hook.result.current.start()
    })

    const handlers = registered().at(-1) as VoiceLiveHandlers
    const say = (text: string) => act(() => handlers.onTranscript?.({ endMs: 0, speaker: 'user', startMs: 0, text }))

    return { handlers, onStopWord, onSubmit, say }
  }

  it('"Stop." followed by a request after a pause interrupts instead of ending the chat', async () => {
    vi.useFakeTimers()
    const { onStopWord, say } = await openWithStopWord()

    say('Stop.')
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_800)
    })
    say(' Actually, just tell me what time it is in Tokyo.')
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(onStopWord).not.toHaveBeenCalled()
  })

  it('a bare "Stop." with nothing after it still ends the chat', async () => {
    vi.useFakeTimers()
    const { onStopWord, say } = await openWithStopWord()

    say('Stop.')
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(onStopWord).toHaveBeenCalledOnce()
  })

  it('a stop-only delegation whose request transcribes late becomes the request, not a hang-up', async () => {
    vi.useFakeTimers()
    const { handlers, onStopWord, onSubmit } = await openWithStopWord()
    const stop = [{ endMs: 1, speaker: 'user' as const, startMs: 0, text: 'Stop.' }]

    act(() => {
      handlers.onDelegation('d1', stop, mode === 'gpt-live' ? undefined : { action: 'ask', request: 'Stop.' })
    })
    transport.context = [...stop, { endMs: 2, speaker: 'user', startMs: 1, text: ' Actually, what time is it in Tokyo?' }]
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_000)
    })

    expect(onStopWord).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledWith('Stop. Actually, what time is it in Tokyo?', expect.any(String))
  })

  it('a stop-only delegation that stays bare ends the chat', async () => {
    vi.useFakeTimers()
    const { handlers, onStopWord, onSubmit } = await openWithStopWord()
    const stop = [{ endMs: 1, speaker: 'user' as const, startMs: 0, text: 'Stop.' }]

    transport.context = stop
    act(() => {
      handlers.onDelegation('d1', stop, mode === 'gpt-live' ? undefined : { action: 'ask', request: 'Stop.' })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_000)
    })

    expect(onStopWord).toHaveBeenCalledOnce()
    expect(onSubmit).not.toHaveBeenCalled()
  })
})

describe('Gemini Live mode in useVoiceLiveConversation', () => {
  beforeEach(resetToasts)
  afterEach(cleanup)

  it('instantiates GeminiLiveSession, submits explicit request with voiceContext, and handles cancel', async () => {
    const onSubmit = vi.fn()
    const onInterrupt = vi.fn()
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: 'gemini-live',
        onInterrupt,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )

    await act(async () => {
      await hook.result.current.start()
    })

    expect(transport.geminiHandlers).toHaveLength(1)
    expect(transport.handlers).toHaveLength(0)

    const handlers = transport.geminiHandlers[0]
    const context = [{ endMs: 1_000, speaker: 'user' as const, startMs: 0, text: 'Run the test suite' }]

    act(() => {
      handlers.onDelegation('del-1', context, { action: 'ask', request: 'Run pytest on speech/voice' })
    })

    expect(onSubmit).toHaveBeenCalledWith('Run pytest on speech/voice', 'User: Run the test suite')
    expect(hook.result.current.status).toBe('thinking')

    act(() => {
      handlers.onDelegation('del-1', context, { action: 'cancel' })
    })

    expect(onInterrupt).toHaveBeenCalledTimes(1)
    expect(hook.result.current.status).toBe('listening')
  })

  // Recorded live (lvf-s2-04): Gemini called ask_hermes, then the same request again 0.92 s later
  // while the turn ran. The second one interrupted the first ("Your request was not processed")
  // and the chat showed the request twice.
  it('the same request handed off twice while its turn runs is that turn, not a newer one', async () => {
    vi.useFakeTimers()
    const onSubmit = vi.fn()
    const onInterrupt = vi.fn()
    const hook = renderHook(
      ({ busy }: { busy: boolean }) =>
        useVoiceLiveConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          mode: 'gemini-live',
          onInterrupt,
          onSubmit,
          pendingResponse: () => null,
          seedHistory: () => []
        }),
      { initialProps: { busy: false } }
    )

    try {
      await act(async () => {
        await hook.result.current.start()
      })
      const handlers = transport.geminiHandlers[0]
      const heard = [
        { endMs: 1_000, speaker: 'user' as const, startMs: 0, text: "What's the weather like in Tokyo right now?" }
      ]
      transport.context = heard

      act(() => {
        handlers.onDelegation('gemini_del_1', heard, {
          action: 'ask',
          request: 'What is the current weather in Tokyo?'
        })
      })
      hook.rerender({ busy: true })
      act(() => {
        vi.advanceTimersByTime(920)
      })
      act(() => {
        handlers.onDelegation('gemini_del_2', heard, {
          action: 'ask',
          request: 'What is the current weather in Tokyo? '
        })
      })

      expect(onSubmit).toHaveBeenCalledTimes(1)
      expect(onInterrupt).not.toHaveBeenCalled()

      // A different request still supersedes the running one.
      act(() => {
        handlers.onDelegation('gemini_del_3', heard, { action: 'ask', request: 'What about Osaka?' })
      })

      expect(onInterrupt).toHaveBeenCalledTimes(1)
      expect(onSubmit).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('Grok Voice delegation → Hermes turn', () => {
  beforeEach(resetToasts)
  afterEach(() => {
    cleanup()
    transport.socketWordsSettled = true
  })

  async function openGrok() {
    const onSubmit = vi.fn()
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: 'grok-live',
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )

    await act(async () => {
      await hook.result.current.start()
    })

    return { handlers: transport.socketHandlers.at(-1) as VoiceLiveHandlers, onSubmit }
  }

  it("the chat shows the user's words, not the voice's rewrite; the rewrite reaches the model only", async () => {
    const { handlers, onSubmit } = await openGrok()
    const said = "Hey, can you check this weekend's forecast for San Francisco and find me three trails"
    const rewrite = "Check this weekend's weather forecast for San Francisco, identify which day is better"
    const context = [{ endMs: 1_000, speaker: 'user' as const, startMs: 0, text: said }]

    act(() => {
      handlers.onDelegation('call_1', context, { action: 'ask', request: rewrite })
    })

    expect(onSubmit).toHaveBeenCalledWith(said, expect.stringContaining(`User: ${said}`))
    expect(onSubmit.mock.calls[0][1]).toContain(rewrite)

    // Words still transcribing are not in the window yet: the voice's request stands in for them,
    // never an older utterance.
    transport.socketWordsSettled = false
    const next = await openGrok()

    act(() => {
      next.handlers.onDelegation('call_2', context, { action: 'ask', request: 'What time is it in Tokyo?' })
    })

    expect(next.onSubmit).toHaveBeenCalledWith('What time is it in Tokyo?', `User: ${said}`)
  })

  it('a new request never repeats the words an earlier delegation already took', async () => {
    const { handlers, onSubmit } = await openGrok()
    const first = { endMs: 1_000, speaker: 'user' as const, startMs: 0, text: 'Book a table for two at eight ' }
    const ack = { endMs: 1_200, speaker: 'assistant' as const, startMs: 1_000, text: 'Got it.' }
    const second = { endMs: 2_000, speaker: 'user' as const, startMs: 1_200, text: 'Also find parking near it ' }

    act(() => {
      handlers.onDelegation('call_1', [first], { action: 'ask', request: 'Book a table for two at 8 PM' })
    })
    act(() => {
      handlers.onDelegation('call_2', [first, ack, second], {
        action: 'ask',
        request: 'Find parking near the restaurant'
      })
    })

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual([
      'Book a table for two at eight',
      'Also find parking near it'
    ])
  })

  it('words that cancelled a task never open the next request', async () => {
    const { handlers, onSubmit } = await openGrok()
    const cancel = { endMs: 1_000, speaker: 'user' as const, startMs: 0, text: 'Never mind, cancel that ' }
    const ack = { endMs: 1_200, speaker: 'assistant' as const, startMs: 1_000, text: 'Okay, stopped.' }
    const next = { endMs: 2_000, speaker: 'user' as const, startMs: 1_200, text: 'Find parking downtown ' }

    act(() => {
      handlers.onDelegation('call_1', [cancel], { action: 'cancel' })
    })
    act(() => {
      handlers.onDelegation('call_2', [cancel, ack, next], { action: 'ask', request: 'Find parking downtown' })
    })

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual(['Find parking downtown'])
  })
})

describe('Live engine work outlives the call', () => {
  beforeEach(resetToasts)
  afterEach(cleanup)

  it('hanging up closes the voice only: a delegated Hermes turn still running is not interrupted', async () => {
    const onInterrupt = vi.fn()
    const onSubmit = vi.fn()
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onInterrupt,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    act(() => {
      transport.handlers[0].onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'refactor the repo' }])
    })
    hook.rerender({ busy: true })

    await act(async () => {
      await hook.result.current.end()
    })

    expect(onSubmit).toHaveBeenCalledWith('refactor the repo', 'User: refactor the repo')
    expect(onInterrupt).not.toHaveBeenCalled()
  })

  it('a steer redirects the running turn instead of interrupting it and starting over', async () => {
    const onInterrupt = vi.fn()
    const onSteer = vi.fn(async () => true)
    const onSubmit = vi.fn()
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: true,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: 'gemini-live',
        onInterrupt,
        onSteer,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )

    await act(async () => {
      await hook.result.current.start()
    })
    await act(async () => {
      transport.geminiHandlers[0].onDelegation('d1', [], { action: 'steer', request: 'make it Thursday' })
    })

    expect(onSteer).toHaveBeenCalledWith('make it Thursday')
    expect(onSubmit).not.toHaveBeenCalled()
    expect(onInterrupt).not.toHaveBeenCalled()
  })

  it('a busy flicker while a new chat re-homes its first turn does not drop the spoken answer', async () => {
    vi.useFakeTimers()
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onSubmit: vi.fn(),
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    const session = transport.sessions.at(-1)!
    act(() => {
      transport.handlers.at(-1)!.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'weather in Lisbon' }])
    })
    hook.rerender({ busy: true })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    // The draft hands over to its real session: busy reads false for one beat.
    hook.rerender({ busy: false })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(250)
    })
    hook.rerender({ busy: true })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })
    reply = voiceReply(false, ['a1', 'Lisbon is 14 degrees and clear.'])
    hook.rerender({ busy: false })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400)
    })

    expect(session.speak).toHaveBeenCalledWith('d1', 'Lisbon is 14 degrees and clear.')
    expect(session.think).not.toHaveBeenCalledWith('d1', expect.stringContaining('no result to say'))
    vi.useRealTimers()
  })
})

describe('Each live call starts clean', () => {
  beforeEach(() => {
    resetToasts()
    transport.sessions.length = 0
    vi.useFakeTimers()
  })
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  it('a call that ended while the user was talking does not keep the next call from speaking results', async () => {
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        onSubmit: vi.fn(),
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    // Hung up mid-sentence: the engine's VAD said "speaking" and never got to say "stopped".
    act(() => transport.handlers.at(-1)!.onUserSpeaking?.(true))
    await act(async () => {
      await hook.result.current.end()
    })

    await act(async () => {
      await hook.result.current.start()
    })
    const session = transport.sessions.at(-1)!
    act(() => {
      transport.handlers.at(-1)!.onDelegation('d2', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'weather in Lisbon' }])
    })
    hook.rerender({ busy: true })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(500)
    })
    reply = voiceReply(false, ['a1', 'Lisbon is 14 degrees and clear.'])
    hook.rerender({ busy: false })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000)
    })

    expect(session.speak).toHaveBeenCalledWith('d2', 'Lisbon is 14 degrees and clear.')
  })

  it('a steer refused after the user cancelled does not restart the cancelled task', async () => {
    let refuse: (accepted: boolean) => void = () => undefined
    const onSubmit = vi.fn()
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: true,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: 'gemini-live',
        onInterrupt: vi.fn(),
        onSteer: () => new Promise<boolean>(resolve => (refuse = resolve)),
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )

    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.geminiHandlers.at(-1)!
    await act(async () => {
      handlers.onDelegation('d1', [], { action: 'steer', request: 'make it Thursday' })
    })
    await act(async () => {
      handlers.onDelegation('d1', [], { action: 'cancel' })
    })
    await act(async () => {
      refuse(false)
    })

    expect(onSubmit).not.toHaveBeenCalled()
  })
})

describe('Live voice while Hermes works', () => {
  beforeEach(() => {
    resetToasts()
    transport.sessions.length = 0
    vi.useFakeTimers()
  })
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  interface Turn {
    reply: null | VoiceReply
    steps?: number
    todo?: { current?: string; done: number; total: number }
    tool: null | { args?: Record<string, unknown>; name: string }
  }

  /** A GPT-Live call with one delegation running ("busy"), driven through its handlers. */
  async function delegating(turn: Turn) {
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        turnProgress: () => ({ stepsDone: turn.steps ?? 0, todo: turn.todo, tool: turn.tool }),
        busy,
        // As in the app: a consumed reply is marked spoken and no longer pending.
        consumePendingResponse: () => {
          turn.reply = null
        },
        enabled: true,
        onSubmit: vi.fn(),
        pendingResponse: () => turn.reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const session = transport.sessions.at(-1)!
    act(() => {
      handlers.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'top Hacker News stories' }])
    })
    hook.rerender({ busy: true })
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

    return { handlers, hook, session, wait }
  }

  it('gives the voice a human status note per tool step, after its own acknowledgement window', async () => {
    const turn: Turn = { reply: null, tool: { args: { query: 'Hacker News top stories' }, name: 'web_search' } }
    const { session, wait } = await delegating(turn)

    await wait(1_000)
    // GPT-Live drops its automatic spoken acknowledgement on any thinking append.
    expect(session.think).not.toHaveBeenCalled()

    await wait(2_000)
    await wait(2_000)
    expect(session.think).toHaveBeenCalledOnce()
    expect(session.think).toHaveBeenCalledWith('d1', 'Status (do not read out): the task is still running, nothing is finished; latest: searching the web for "Hacker News top stories".')

    turn.tool = { args: { url: 'https://news.ycombinator.com/' }, name: 'web_extract' }
    await wait(400)
    expect(session.think).toHaveBeenLastCalledWith('d1', 'Status (do not read out): the task is still running, nothing is finished; latest: reading a web page on news.ycombinator.com.')
    expect(session.think).toHaveBeenCalledTimes(2)
    expect(session.speak).not.toHaveBeenCalled()
  })

  it('status notes carry the milestones: planned steps, the current step, what Hermes is doing', async () => {
    const turn: Turn = {
      reply: null,
      steps: 7,
      todo: { current: 'Compare tent prices', done: 3, total: 5 },
      tool: { args: { url: 'https://www.rei.com/c/tents' }, name: 'web_extract' }
    }
    const { session, wait } = await delegating(turn)

    await wait(3_000)
    expect(session.think).toHaveBeenLastCalledWith(
      'd1',
      'Status (do not read out): the task is still running, nothing is finished; latest: reading a web page on rei.com; planned steps: 3 of 5 through (current step: "Compare tent prices").'
    )
  })

  it('a long silent task gets one spoken progress line at 12 s, then none before 32 s, never over the user', async () => {
    const turn: Turn = { reply: null, tool: { args: { query: 'Hacker News top stories' }, name: 'web_search' } }
    const { handlers, session, wait } = await delegating(turn)

    await wait(11_800)
    expect(session.progress).not.toHaveBeenCalled()
    await wait(400)
    expect(session.progress).toHaveBeenCalledOnce()
    expect(session.progress).toHaveBeenCalledWith('d1', 'Status (do not read out): the task is still running, nothing is finished; latest: searching the web for "Hacker News top stories".')

    await wait(19_600)
    expect(session.progress).toHaveBeenCalledOnce()

    // The user is talking when the next one would be due: wait for them.
    act(() => handlers.onUserSpeaking?.(true))
    await wait(1_000)
    expect(session.progress).toHaveBeenCalledOnce()
    act(() => handlers.onUserSpeaking?.(false))
    await wait(11_000)
    expect(session.progress).toHaveBeenCalledOnce()
    await wait(1_400)
    expect(session.progress).toHaveBeenCalledTimes(2)
  })

  it("holds Hermes' reply while the user talks and while the voice answers them, then speaks it in a quiet moment", async () => {
    const turn: Turn = { reply: null, tool: null }
    const { handlers, hook, session, wait } = await delegating(turn)

    await wait(8_000)
    // "While you're on that, what's twelve squared?"
    act(() => handlers.onUserSpeaking?.(true))
    turn.reply = voiceReply(false, ['a1', 'The top story is about Rust. The second is about SQLite.'])
    hook.rerender({ busy: false })
    await wait(2_000)
    expect(session.speak).not.toHaveBeenCalled()

    act(() => handlers.onUserSpeaking?.(false))
    await wait(1_000)
    // The voice answers "144" itself.
    act(() => handlers.onSpeakingChange?.(true))
    await wait(3_000)
    expect(session.speak).not.toHaveBeenCalled()
    act(() => handlers.onSpeakingChange?.(false))
    await wait(400)
    expect(session.speak).not.toHaveBeenCalled()

    await wait(400)
    expect(session.speak).toHaveBeenCalledWith('d1', 'The top story is about Rust. The second is about SQLite.')
  })

  it('a reply still waiting for quiet is dropped when the user starts a new request', async () => {
    const turn: Turn = { reply: null, tool: null }
    const { handlers, hook, session, wait } = await delegating(turn)

    await wait(5_000)
    act(() => handlers.onUserSpeaking?.(true))
    turn.reply = voiceReply(false, ['a1', 'Lisbon is 21 degrees.'])
    hook.rerender({ busy: false })
    await wait(1_000)
    act(() => handlers.onUserSpeaking?.(false))
    act(() => {
      handlers.onDelegation('d2', [{ endMs: 2, speaker: 'user', startMs: 1, text: 'actually check Rome instead' }])
    })
    hook.rerender({ busy: true })
    await wait(5_000)
    turn.reply = voiceReply(false, ['a2', 'Rome is 24 degrees.'])
    hook.rerender({ busy: false })
    await wait(400)

    expect(session.speak.mock.calls).toEqual([['d2', 'Rome is 24 degrees.']])
  })

  it('once the result is spoken, the voice is told the task is finished, not left with the last progress note', async () => {
    const turn: Turn = { reply: null, steps: 9, tool: { args: { query: 'e-bike throttle specs' }, name: 'web_search' } }
    const { hook, session, wait } = await delegating(turn)

    await wait(4_000)
    turn.tool = null
    turn.reply = voiceReply(false, ['a1', "I'd pick the Aventon Level 3. It balances range and price."])
    hook.rerender({ busy: false })
    await wait(2_000)
    expect(session.speak).toHaveBeenCalledWith('d1', "I'd pick the Aventon Level 3. It balances range and price.")

    // The voice says the result; once it is quiet again, it learns the task is over.
    act(() => transport.handlers.at(-1)!.onSpeakingChange?.(true))
    await wait(5_000)
    act(() => transport.handlers.at(-1)!.onSpeakingChange?.(false))
    await wait(1_500)

    const notes = session.think.mock.calls.map(([, text]) => String(text))
    expect(notes.at(-1)).toContain('the task is finished')
    expect(notes.at(-1)).toContain("I'd pick the Aventon Level 3.")
    expect(notes.at(-1)).not.toContain('It balances range')
  })

  it('a status question asked as the long result ends is answered from the finished note, not the last progress note', async () => {
    // Grok e-bike run: the 35 s result ended just as the user asked "How far along are you?"; the
    // note still waited for a quiet floor, so the voice answered "still on it, reading the last source".
    const turn: Turn = { reply: null, steps: 9, tool: { args: { url: 'https://www.bicycling.com/' }, name: 'web_extract' } }
    const { handlers, hook, session, wait } = await delegating(turn)

    await wait(4_000)
    turn.tool = null
    turn.reply = voiceReply(false, ['a1', 'My pick is the Lectric XPress 750. It balances price and range.'])
    hook.rerender({ busy: false })
    await wait(2_000)
    act(() => handlers.onSpeakingChange?.(true))
    await wait(30_000)
    act(() => handlers.onSpeakingChange?.(false))
    act(() => handlers.onUserSpeaking?.(true))

    const notes = session.think.mock.calls.map(([, text]) => String(text))
    expect(notes.at(-1)).toContain('the task is finished')
    expect(notes.at(-1)).toContain('My pick is the Lectric XPress 750.')

    // Delivered once: the quiet moment after the question does not send it again.
    act(() => handlers.onUserSpeaking?.(false))
    await wait(5_000)
    expect(session.think.mock.calls.filter(([, text]) => String(text).includes('the task is finished'))).toHaveLength(1)
  })

  it('a quick answer held behind the user still talking is not overwritten by a running note (review repro)', async () => {
    const turn: Turn = { reply: null, steps: 2, tool: { args: { query: 'weekend weather Austin' }, name: 'web_search' } }
    const { handlers, hook, session, wait } = await delegating(turn)

    // The answer is complete inside the note hold, while the user keeps talking.
    act(() => handlers.onUserSpeaking?.(true))
    turn.reply = voiceReply(false, ['a1', 'Saturday is the better hiking day.'])
    hook.rerender({ busy: false })
    await wait(400)
    await wait(4_000)

    const notes = session.think.mock.calls.map(([, text]) => String(text))
    expect(notes.at(-1)).toContain('the task is done')
    expect(notes.some(note => note.includes('still running'))).toBe(false)
  })

  it('a status note never words the steps taken as finished work', async () => {
    const turn: Turn = { reply: null, steps: 9, tool: { args: { query: 'Lectric XP4 throttle' }, name: 'web_search' } }
    const { session, wait } = await delegating(turn)

    await wait(3_000)
    const note = String(session.think.mock.calls.at(-1)?.[1])
    expect(note).toContain('9 steps taken so far')
    expect(note).not.toMatch(/(finished|done|completed) \d+ step/i)
  })

  it('nothing the voice is told while it works names Hermes or a helper as a separate worker', async () => {
    const turn: Turn = {
      reply: null,
      steps: 4,
      todo: { current: 'Draft the invite', done: 1, total: 3 },
      tool: { args: { goal: 'draft' }, name: 'delegate_task' }
    }
    const { hook, session, wait } = await delegating(turn)

    await wait(13_000)
    turn.reply = voiceReply(false, ['a1', 'Here is the invite for Emmer and Rye.'])
    hook.rerender({ busy: false })
    await wait(5_000)

    const told = [...session.think.mock.calls, ...session.progress.mock.calls].map(([, text]) => String(text))
    expect(told.length).toBeGreaterThan(2)
    expect(told.filter(text => /\bHermes\b|\bagent\b|\bhelper\b/i.test(text))).toEqual([])
  })

  it('a finished answer the voice never got to say rides the next request, so Hermes can include it', async () => {
    // GPT-Live e-bike run: the comparison and pick finished while the voice was still talking, the
    // user's add-on ("make sure it says whether each one has a throttle") came as a new delegation,
    // and the pick was never heard.
    const onSubmit = vi.fn()
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        onSubmit,
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

    act(() => {
      handlers.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'compare five commuter e-bikes' }])
    })
    hook.rerender({ busy: true })
    await wait(20_000)
    act(() => handlers.onSpeakingChange?.(true))
    reply = voiceReply(false, ['a1', "I'd pick the Tenways CGO600 Pro. It is the lightest at 37 pounds."])
    hook.rerender({ busy: false })
    await wait(3_000)
    act(() => handlers.onSpeakingChange?.(false))
    act(() => {
      handlers.onDelegation('d2', [{ endMs: 2, speaker: 'user', startMs: 1, text: 'make sure it says whether each one has a throttle' }])
    })

    const [prompt, context] = onSubmit.mock.calls.at(-1) as [string, string]
    expect(prompt).toBe('make sure it says whether each one has a throttle')
    expect(context).toContain("I'd pick the Tenways CGO600 Pro. It is the lightest at 37 pounds.")
    expect(context).toContain('never spoken')
  })

  /** A GPT-Live call that handed Hermes the hike plan, with the submit and interrupt seams recorded. */
  async function hikePlan() {
    const onSubmit = vi.fn()
    const onInterrupt = vi.fn()
    const turn: { reply: null | VoiceReply } = { reply: null }

    const hook = renderHook(({ busy }: { busy: boolean }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          turn.reply = null
        },
        enabled: true,
        onInterrupt,
        onSubmit,
        pendingResponse: () => turn.reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
    const userSays = (text: string) => act(() => handlers.onTranscript?.({ endMs: 1, speaker: 'user', startMs: 0, text }))

    // The transport keeps one fragment per thing said: every delegation's window holds the same ones.
    const request = { endMs: 1, speaker: 'user' as const, startMs: 0, text: 'plan a hike for the better weekend day' }

    act(() => {
      handlers.onDelegation('d1', [request])
    })
    hook.rerender({ busy: true })

    // GPT-Live opens a delegation for the status question too (hl3, hl7).
    const asksStatus = () =>
      act(() => {
        handlers.onDelegation('d2', [
          request,
          { endMs: 2, speaker: 'assistant', startMs: 1, text: "Sure, I'll check the forecast and the trails." },
          { endMs: 3, speaker: 'user', startMs: 2, text: 'How far along are you?' }
        ])
      })

    return { asksStatus, hook, onInterrupt, onSubmit, session, turn, userSays, wait }
  }

  it('a status question asked as the answer lands starts no second Hermes turn: the answer is said once', async () => {
    // hl3/hl7: the answer finished while the user asked "How far along are you?"; the question went to
    // Hermes with the unheard answer attached, and the chat ended with the same answer twice.
    const { asksStatus, hook, onInterrupt, onSubmit, session, turn, userSays, wait } = await hikePlan()
    const answer = 'Saturday is the better day. I saved three trails to your hike plan.'

    await wait(5_000)
    userSays('How far along')
    turn.reply = voiceReply(false, ['a1', answer])
    hook.rerender({ busy: false })
    await wait(300)
    userSays(' are you?')
    asksStatus()
    await wait(4_000)

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onInterrupt).not.toHaveBeenCalled()
    expect(session.speak.mock.calls).toEqual([['d1', answer]])
  })

  it('the voice knows the task is done as soon as the answer is complete, before it says it', async () => {
    // fix3 take: asked as the answer started, the voice said "Still on it ... it's not finished yet".
    const { hook, session, turn, userSays, wait } = await hikePlan()

    await wait(5_000)
    userSays('How far along')
    turn.reply = voiceReply(false, ['a1', 'Saturday is the better day. I saved three trails to your hike plan.'])
    hook.rerender({ busy: false })
    await wait(300)

    expect(session.speak).not.toHaveBeenCalled()
    expect(session.think.mock.calls.at(-1)).toEqual([
      'd1',
      'Status (do not read out): the task is done and its result is about to be said to the user: "Saturday is the better ' +
        'day." If asked how it is going, say it is done and repeat that briefly; it is not still in progress.'
    ])
  })

  it('a status question while Hermes works neither interrupts the task nor starts another', async () => {
    const { asksStatus, hook, onInterrupt, onSubmit, session, turn, wait } = await hikePlan()

    await wait(5_000)
    asksStatus()
    await wait(1_000)
    expect(onInterrupt).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledTimes(1)

    turn.reply = voiceReply(false, ['a1', 'Saturday is the better day.'])
    hook.rerender({ busy: false })
    await wait(3_000)
    expect(session.speak.mock.calls).toEqual([['d1', 'Saturday is the better day.']])
  })

  it.each([
    ["Use Rome. How's it going?", [['Use Rome.']]],
    ["Thanks. How's it going?", []]
  ])('a short change said with a status question mid-task still reaches Hermes: %s', async (said, asides) => {
    // Review of the status split: judged on the change alone, a 2-word correction was too short to
    // read as one and was lost; a reaction plus a status question is still the voice's to answer.
    const onAside = vi.fn(async () => true)
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: true,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onAside,
        onSubmit: vi.fn(),
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const fragment = (speaker: 'assistant' | 'user', text: string) => ({ endMs: 1, speaker, startMs: 0, text })

    act(() => {
      handlers.onDelegation('d1', [fragment('user', 'Weekend weather in Lisbon, Madrid and Paris')])
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000)
    })
    act(() => handlers.onTranscript?.(fragment('user', said)))
    transport.context = [fragment('user', said), fragment('assistant', 'Still on it.')]
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_600)
      void handlers.onDelegation('d1', transport.context, { action: 'aside', request: said })
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(onAside.mock.calls).toEqual(asides)
  })

  it('a status question said right after a change mid-task reaches Hermes without the status question', async () => {
    // Live (GPT-Live, lvf-gpt-02 / lvf-s3-01): "Actually, swap Paris for Rome." then "How's it going?"
    // 1.4 s later settle as ONE aside; the whole of it went to Hermes, which answered "I'm doing well".
    const onAside = vi.fn(async () => true)
    const onSubmit = vi.fn()
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: true,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onAside,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const fragment = (speaker: 'assistant' | 'user', text: string) => ({ endMs: 1, speaker, startMs: 0, text })
    const said = "Actually swap Paris for Rome. How's it going?"

    act(() => {
      handlers.onDelegation('d1', [fragment('user', 'Weekend weather in Lisbon, Madrid and Paris')])
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000)
    })
    act(() => handlers.onTranscript?.(fragment('user', said)))
    transport.context = [fragment('user', said), fragment('assistant', 'Still on it, checking Rome now.')]
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_600)
      void handlers.onDelegation('d1', transport.context, { action: 'aside', request: said })
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(onAside.mock.calls).toEqual([['Actually swap Paris for Rome.']])
    expect(onSubmit).toHaveBeenCalledTimes(1)

    // Grok Voice delegates the same breath (lvf-s3-02): the change is the request, not the question.
    act(() => {
      void handlers.onDelegation('d2', [fragment('user', "Actually, swap Paris for Madrid. How's it going?")])
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(100)
    })
    expect(onSubmit).toHaveBeenLastCalledWith('Actually, swap Paris for Madrid.', expect.any(String))
  })

  it('a running turn\'s partial answer is not carried into the request that supersedes it', async () => {
    const onSubmit = vi.fn()
    const reply = voiceReply(true, ['a1', 'Lisbon will be'])
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: true,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onInterrupt: vi.fn(),
        onSubmit,
        pendingResponse: () => reply,
        seedHistory: () => []
      })
    )
    await act(async () => {
      await hook.result.current.start()
    })
    act(() => {
      transport.handlers.at(-1)!.onDelegation('d2', [{ endMs: 2, speaker: 'user', startMs: 1, text: 'check Rome instead' }])
    })

    expect(String(onSubmit.mock.calls.at(-1)?.[1])).not.toContain('never spoken')
  })

  /** Every sentence the voice was handed, in order (speak chunks split back into sentences). */
  const spokenSentences = (speak: ReturnType<typeof vi.fn>, delegationId: string) =>
    speak.mock.calls
      .filter(([id]) => id === delegationId)
      .flatMap(([, text]) => String(text).split(/(?<=[.!?])\s+/))
      .map(sentence => sentence.trim())

  it('after a steer, every sentence of the redirected answer is spoken exactly once, under the same delegation', async () => {
    const onSteer = vi.fn(async () => true)
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        mode: 'gemini-live',
        onSteer,
        onSubmit: vi.fn(),
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.geminiHandlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

    act(() => {
      handlers.onDelegation('d1', [], { action: 'ask', request: 'Weekend weather in Lisbon, Madrid and Paris' })
    })
    hook.rerender({ busy: true })
    await wait(3_000)
    reply = voiceReply(true, ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris'])
    await wait(2_000)

    // "Actually, swap Paris for Rome." The redirect seals the partial answer and the turn restarts:
    // busy reads false for a beat in between.
    await act(async () => {
      handlers.onDelegation('d1', [], { action: 'steer', request: 'Swap Paris for Rome' })
    })
    // The correction row entered the chat below the partial answer as the steer went out.
    reply = belowCorrection(voiceReply(false, ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris']))
    hook.rerender({ busy: false })
    await wait(400)
    hook.rerender({ busy: true })
    reply = voiceReply(
      true,
      ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris'],
      ['a2', 'Rome will be 22 degrees. Lisbon is warmest', 1]
    )
    await wait(2_000)
    reply = voiceReply(
      false,
      ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris'],
      ['a2', 'Rome will be 22 degrees. Lisbon is warmest at 24 degrees.', 1]
    )
    hook.rerender({ busy: false })
    await wait(5_000)

    const said = spokenSentences(session.speak, 'd1')
    expect(said.filter(s => s === 'Madrid will be cooler with highs around 12 degrees.')).toHaveLength(1)
    expect(said.filter(s => s === 'Rome will be 22 degrees.')).toHaveLength(1)
    expect(said.filter(s => s === 'Lisbon is warmest at 24 degrees.')).toHaveLength(1)
    // The partial answer the steer cut off mid-sentence is never voiced.
    expect(said.join(' ')).not.toContain('Paris')
    expect(hook.result.current.status).toBe('listening')
  })

  it('after a steer, words the cut-off answer gains before the redirect resolves are never voiced', async () => {
    let accept: (accepted: boolean) => void = () => {}
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        mode: 'gemini-live',
        onSteer: () => new Promise<boolean>(resolve => (accept = resolve)),
        onSubmit: vi.fn(),
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.geminiHandlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

    act(() => {
      handlers.onDelegation('d1', [], { action: 'ask', request: 'Weekend weather in Lisbon, Madrid and Paris' })
    })
    hook.rerender({ busy: true })
    await wait(3_000)
    reply = voiceReply(true, ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris'])
    await wait(2_000)

    act(() => {
      handlers.onDelegation('d1', [], { action: 'steer', request: 'Swap Paris for Rome' })
    })
    // The old answer keeps streaming above the correction row while the redirect is in flight.
    reply = belowCorrection(voiceReply(true, ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris will be']))
    await wait(400)
    reply = belowCorrection(
      voiceReply(true, ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris will be 15 degrees.'])
    )
    await wait(400)
    // Accepted: the seal flushes the old bubble and the corrected answer streams below it.
    await act(async () => {
      accept(true)
    })
    reply = voiceReply(
      false,
      ['a1', 'Madrid will be cooler with highs around 12 degrees. Paris will be 15 degrees. And'],
      ['a2', 'Rome will be 22 degrees.', 1]
    )
    hook.rerender({ busy: false })
    await wait(5_000)

    const said = spokenSentences(session.speak, 'd1')
    expect(said.filter(s => s === 'Madrid will be cooler with highs around 12 degrees.')).toHaveLength(1)
    expect(said.filter(s => s === 'Rome will be 22 degrees.')).toHaveLength(1)
    expect(said.join(' ')).not.toContain('Paris')
    expect(said.join(' ')).not.toContain('And')
  })

  it('a steer before the answer says anything still cuts the old words its stream writes above the correction', async () => {
    let accept: (accepted: boolean) => void = () => {}
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        mode: 'gemini-live',
        onSteer: () => new Promise<boolean>(resolve => (accept = resolve)),
        onSubmit: vi.fn(),
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.geminiHandlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

    act(() => {
      handlers.onDelegation('d1', [], { action: 'ask', request: 'Weekend weather in Lisbon, Madrid and Paris' })
    })
    hook.rerender({ busy: true })
    await wait(3_000)

    // Steered while Hermes was still searching: no answer text exists yet.
    act(() => {
      handlers.onDelegation('d1', [], { action: 'steer', request: 'Swap Paris for Rome' })
    })
    // The old turn's first words arrive while the redirect is in flight, in the bubble its stream
    // had open: above the correction row.
    reply = belowCorrection(voiceReply(true, ['a1', 'Paris will be 15 degrees.']))
    await wait(2_000)
    await act(async () => {
      accept(true)
    })
    reply = voiceReply(false, ['a1', 'Paris will be 15 degrees.'], ['a2', 'Rome will be 22 degrees.', 1])
    hook.rerender({ busy: false })
    await wait(5_000)

    const said = spokenSentences(session.speak, 'd1')
    expect(said.join(' ')).not.toContain('Paris')
    expect(said.filter(s => s === 'Rome will be 22 degrees.')).toHaveLength(1)
  })

  it.each([
    ['had started its answer', ['a1', 'Paris will be 15 degrees.'] as [string, string]],
    ['had said nothing yet', null]
  ])('a redirected answer that shows before the steer is acknowledged is spoken (the old turn %s)', async (_, oldWords) => {
    let accept: (accepted: boolean) => void = () => {}
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        mode: 'gemini-live',
        onSteer: () => new Promise<boolean>(resolve => (accept = resolve)),
        onSubmit: vi.fn(),
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.geminiHandlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
    const old: [string, string][] = oldWords ? [oldWords] : []

    act(() => {
      handlers.onDelegation('d1', [], { action: 'ask', request: 'Weekend weather in Lisbon, Madrid and Paris' })
    })
    hook.rerender({ busy: true })
    reply = old.length ? voiceReply(true, ...old) : null
    await wait(3_000)

    act(() => {
      handlers.onDelegation('d1', [], { action: 'steer', request: 'Swap Paris for Rome' })
    })
    // The redirect took effect and its answer shows 800 ms later, below the correction row; the
    // acknowledgement takes 2 s (review repro: elapsed time since the steer silenced this answer).
    await wait(800)
    reply = voiceReply(true, ...old, ['a2', 'Rome will be 22 degrees.', 1])
    await wait(1_200)
    await act(async () => {
      accept(true)
    })
    reply = voiceReply(false, ...old, ['a2', 'Rome will be 22 degrees.', 1])
    hook.rerender({ busy: false })
    await wait(6_000)

    const said = spokenSentences(session.speak, 'd1')
    expect(said.join(' ')).not.toContain('Paris')
    expect(said.filter(s => s === 'Rome will be 22 degrees.')).toHaveLength(1)
  })

  it('an aside newer speech overtakes while the voice answers it does not start the older request', async () => {
    const onSubmit = vi.fn()
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        onAside: vi.fn(async () => true),
        onSubmit,
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
    const fragment = (speaker: 'assistant' | 'user', text: string) => ({ endMs: 1, speaker, startMs: 0, text })

    act(() => {
      handlers.onDelegation('d1', [fragment('user', 'Weekend weather in Lisbon, Madrid and Paris')])
    })
    hook.rerender({ busy: true })
    await wait(3_000)
    reply = voiceReply(false, ['a1', 'Lisbon is warmest at 15 degrees.'])
    hook.rerender({ busy: false })
    await wait(3_000)
    act(() => handlers.onSpeakingChange?.(true))
    await wait(2_000)
    act(() => handlers.onSpeakingChange?.(false))
    await wait(3_000)
    expect(onSubmit).toHaveBeenCalledTimes(1)

    // Heard in full; GPT-Live keeps "Thanks" to itself, and while it answers, the user asks for
    // something new, which it promises to check: that promise is not the old words' request.
    act(() => handlers.onTranscript?.(fragment('user', 'Thanks, that sounds great.')))
    transport.context = [fragment('user', 'Thanks, that sounds great.')]
    await wait(1_600)
    act(() => {
      void handlers.onDelegation('d1', transport.context, { action: 'aside', request: 'Thanks, that sounds great.' })
    })
    await wait(400)
    act(() => handlers.onTranscript?.(fragment('user', 'What about Berlin?')))
    transport.context = [
      fragment('user', 'Thanks, that sounds great.'),
      fragment('user', 'What about Berlin?'),
      fragment('assistant', "Let me check Berlin's weekend weather.")
    ]
    await wait(5_000)

    expect(onSubmit).not.toHaveBeenCalledWith('Thanks, that sounds great.', expect.any(String))
  })

  it('words GPT-Live keeps to itself reach the task while it runs, when they break into its result or win a promise of work', async () => {
    const onAside = vi.fn(async () => true)
    const onSubmit = vi.fn()
    let reply: null | VoiceReply = null
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        onAside,
        onSubmit,
        pendingResponse: () => reply,
        seedHistory: () => []
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
    const fragment = (speaker: 'assistant' | 'user', text: string) => ({ endMs: 1, speaker, startMs: 0, text })
    // The user says it, GPT-Live answers (`voice`) and opens no delegation.
    const keptToItself = async (said: string, voice: string) => {
      act(() => handlers.onTranscript?.(fragment('user', said)))
      transport.context = [fragment('user', said), fragment('assistant', voice)]
      await wait(1_600)
      act(() => {
        void handlers.onDelegation('d1', transport.context, { action: 'aside', request: said })
      })
      await wait(5_000)
    }

    act(() => {
      handlers.onDelegation('d1', [fragment('user', 'Weekend weather in Lisbon, Madrid and Paris')])
    })
    hook.rerender({ busy: true })
    await wait(3_000)

    // While Hermes still works, the change joins the running task as a note.
    await keptToItself('Actually, swap Paris for Rome.', 'Okay, checking Lisbon, Madrid and Rome.')
    expect(onAside).toHaveBeenCalledWith('Actually, swap Paris for Rome.')
    expect(onSubmit).toHaveBeenCalledTimes(1)

    reply = voiceReply(false, ['a1', 'Lisbon is warmest at 15 degrees. Rome reaches 14.'])
    hook.rerender({ busy: false })
    await wait(6_000)
    expect(session.speak).toHaveBeenCalledWith('d1', 'Lisbon is warmest at 15 degrees. Rome reaches 14.')
    act(() => handlers.onSpeakingChange?.(true))
    await wait(3_000)
    act(() => handlers.onSpeakingChange?.(false))
    await wait(2_000)

    // After the result was heard in full, small talk is the voice's to answer...
    await keptToItself('Thanks, that sounds great.', "You're welcome!")
    expect(onSubmit).toHaveBeenCalledTimes(1)

    // ...but a change it promises to go and check is a new request.
    await keptToItself('And can you add Berlin too?', "Sure, I'll add Berlin and compare all four.")
    expect(onSubmit).toHaveBeenCalledTimes(2)
    expect(onSubmit).toHaveBeenLastCalledWith('And can you add Berlin too?', expect.any(String))

    hook.rerender({ busy: true })
    await wait(3_000)
    reply = voiceReply(false, ['a2', 'Berlin is coldest at 4 degrees.'])
    hook.rerender({ busy: false })
    await wait(2_500)
    expect(session.speak).toHaveBeenCalledWith('d1', 'Berlin is coldest at 4 degrees.')

    // Words breaking into a result the voice is saying count, whatever it answers.
    act(() => handlers.onSpeakingChange?.(true))
    await keptToItself('No, I meant Munich, not Berlin.', 'Oh.')
    expect(onSubmit).toHaveBeenCalledTimes(3)
    expect(onAside).toHaveBeenCalledOnce()
  })

  it('a request superseding a running one still gets its answer spoken across the turn gap', async () => {
    const turn: Turn = { reply: null, tool: null }
    const { handlers, hook, session, wait } = await delegating(turn)

    await wait(3_000)
    act(() => {
      handlers.onDelegation('d2', [{ endMs: 2, speaker: 'user', startMs: 1, text: 'actually make it Rome' }])
    })
    await wait(400)
    // The interrupted turn ends; the new one starts a couple of seconds later.
    hook.rerender({ busy: false })
    await wait(2_500)
    hook.rerender({ busy: true })
    await wait(3_000)
    turn.reply = voiceReply(false, ['a2', 'Rome is 22 degrees and sunny.'])
    hook.rerender({ busy: false })
    await wait(400)

    expect(session.speak).toHaveBeenCalledWith('d2', 'Rome is 22 degrees and sunny.')
  })

  it('a settled answer is spoken in full once the voice stops talking, however long that takes', async () => {
    const turn: Turn = { reply: null, tool: null }
    const { handlers, hook, session, wait } = await delegating(turn)

    await wait(4_000)
    act(() => handlers.onSpeakingChange?.(true))
    turn.reply = voiceReply(false, ['a1', 'Lisbon is warmest at 24 degrees. Madrid is 12. Rome is 22.'])
    hook.rerender({ busy: false })
    await wait(20_000)
    expect(session.speak).not.toHaveBeenCalled()

    act(() => handlers.onSpeakingChange?.(false))
    await wait(1_000)
    expect(spokenSentences(session.speak, 'd1')).toEqual([
      'Lisbon is warmest at 24 degrees.',
      'Madrid is 12.',
      'Rome is 22.'
    ])
  })

  it('a long list answer: the intro and first item are spoken, then the voice closes it and points to the chat', async () => {
    const turn: Turn = { reply: null, tool: null }
    const { hook, session, wait } = await delegating(turn)
    const intro = 'I compared the five tents you asked about.'
    const first = '1. REI Half Dome at 229 dollars, the best value.'

    await wait(5_000)
    turn.reply = voiceReply(false, ['a1', [intro, first, '2. Big Agnes at 449 dollars.', '3. Nemo Dagger at 399 dollars.'].join('\n')])
    hook.rerender({ busy: false })
    await wait(2_000)

    const said = session.speak.mock.calls.map(([, text]) => String(text)).join(' ')
    expect(said).toContain('I compared the five tents you asked about.')
    expect(said).toContain('REI Half Dome at 229 dollars, the best value.')
    expect(said).not.toContain('Big Agnes')
    expect(session.wrapUp).toHaveBeenCalledOnce()
    expect(session.wrapUp).toHaveBeenCalledWith('d1', expect.stringContaining('Big Agnes'), 2)
  })

  it('a long answer that asks the user to pick ends on its question, said word for word', async () => {
    const turn: Turn = { reply: null, tool: null }
    const { hook, session, wait } = await delegating(turn)

    await wait(5_000)
    turn.reply = voiceReply(false, ['a1', [
        'Three good downtown Austin options for Saturday dinner are:',
        '1. Hestia — contemporary American, live-fire cooking; a standout chef-driven pick.',
        '2. La Condesa — upscale Mexican; lively, creative food in the heart of downtown.',
        '3. Roaring Fork — wood-fired American; a warm, polished spot.',
        'Which one would you like to choose?'
      ].join('\n')])
    hook.rerender({ busy: false })
    await wait(2_000)

    const said = session.speak.mock.calls.map(([, text]) => String(text)).join(' ')
    for (const name of ['Hestia', 'La Condesa', 'Roaring Fork']) {
      expect(said).toContain(name)
    }
    expect(said.endsWith('the full answer is in the chat. Which one would you like to choose?')).toBe(true)
    expect(session.wrapUp).not.toHaveBeenCalled()
  })

  it('a clarify the turn blocks on is asked aloud once, and "the second one" answers it instead of starting a task', async () => {
    const prompt = {
      choices: ['Book the 7 pm table', 'Book the 8 pm table'],
      key: 'clarify:r1:q1',
      kind: 'clarify' as const,
      question: 'Which table should I book?',
      sessionId: 's1'
    }
    let pending: null | typeof prompt = null
    const answer = vi.fn(async () => {
      pending = null

      return true
    })
    const onSubmit = vi.fn()
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => [],
        voicePrompts: { answer, pending: () => pending, speech: p => `${p.question} Options: 1, 7 pm; 2, 8 pm.` }
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
    act(() => {
      handlers.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'book me a table at Nopa' }])
    })
    hook.rerender({ busy: true })
    await wait(3_000)
    pending = prompt
    await wait(3_000)

    expect(session.speak.mock.calls.filter(([, text]) => String(text).startsWith('Which table'))).toEqual([
      ['d1', 'Which table should I book? Options: 1, 7 pm; 2, 8 pm.']
    ])

    // The voice may also hand the answer off as a request: it is the card's answer, not a new task.
    act(() => handlers.onTranscript?.({ endMs: 2, speaker: 'user', startMs: 1, text: 'The second one.' }))
    act(() => {
      handlers.onDelegation('d2', [{ endMs: 2, speaker: 'user', startMs: 1, text: 'The second one.' }])
    })
    await wait(2_000)

    expect(answer).toHaveBeenCalledOnce()
    expect(answer).toHaveBeenCalledWith(prompt, 'The second one.')
    expect(onSubmit).toHaveBeenCalledOnce()
  })

  it.each([
    ['the card settle claims it first', 1_500],
    ['the aside claims it first', 1_400]
  ])('"the second one" kept to itself answers the card and is never also sent as a steer (%s)', async (_, asideAt) => {
    const prompt = {
      choices: ['Book the 7 pm table', 'Book the 8 pm table'],
      key: 'clarify:r1:q1',
      kind: 'clarify' as const,
      question: 'Which table should I book?',
      sessionId: 's1'
    }
    let pending: null | typeof prompt = null
    const answer = vi.fn(async () => {
      pending = null

      return true
    })
    const onAside = vi.fn(async () => true)
    const onSubmit = vi.fn()
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onAside,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => [],
        voicePrompts: { answer, pending: () => pending, speech: p => `${p.question} Options: 1, 7 pm; 2, 8 pm.` }
      }), { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const wait = (ms: number) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
    act(() => {
      handlers.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'book me a table at Nopa' }], {
        utterance: 1
      })
    })
    hook.rerender({ busy: true })
    await wait(3_000)
    pending = prompt
    await wait(3_000)

    // GPT-Live keeps it to itself: the transport settles it as an aside of utterance 2.
    const said = { endMs: 2, speaker: 'user' as const, startMs: 1, text: 'The second one.', utterance: 2 }
    act(() => handlers.onTranscript?.(said))
    await wait(asideAt)
    act(() => {
      void handlers.onDelegation('d1', [said], { action: 'aside', request: 'The second one.', utterance: 2 })
    })
    await wait(6_000)

    expect(answer).toHaveBeenCalledOnce()
    expect(onAside).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledOnce()
  })
})

describe('Words the voice answered itself never join the next request', () => {
  beforeEach(() => {
    resetToasts()
    vi.useFakeTimers()
  })
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  it('Greptile repro: a status question the voice answered is not prepended to the next request', async () => {
    const onSubmit = vi.fn()
    const turn: { reply: null | VoiceReply } = { reply: null }
    const hook = renderHook(
      ({ busy }: { busy: boolean }) =>
        useVoiceLiveConversation({
          busy,
          consumePendingResponse: () => {
            turn.reply = null
          },
          enabled: true,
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
    const request = { endMs: 1, speaker: 'user' as const, startMs: 0, text: 'plan a hike for the better weekend day' }
    const ack = { endMs: 2, speaker: 'assistant' as const, startMs: 1, text: "Sure, I'll check the forecast." }
    const status = { endMs: 3, speaker: 'user' as const, startMs: 2, text: 'How far along are you?' }
    const reply = { endMs: 4, speaker: 'assistant' as const, startMs: 3, text: 'Still on it.' }
    const more = { endMs: 5, speaker: 'user' as const, startMs: 4, text: 'Also email it to Sam.' }

    // Braces: `onDelegation` is async, and an act() handed its promise unawaited wedges React's act
    // queue for every later test in the worker (the ui project does not isolate files).
    act(() => {
      handlers.onDelegation('d1', [request])
    })
    hook.rerender({ busy: true })
    act(() => {
      handlers.onDelegation('d2', [request, ack, status])
    })
    act(() => {
      handlers.onDelegation('d3', [request, ack, status, reply, more])
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000)
    })

    expect(onSubmit.mock.calls.map(call => call[0])).toEqual([
      'plan a hike for the better weekend day',
      'Also email it to Sam.'
    ])
  })
})

describe('idle auto-stop (voice.idle_timeout_seconds)', () => {
  beforeEach(() => {
    resetToasts()
    $voiceIdleTimeoutMs.set(0)
    vi.useFakeTimers()
  })

  afterEach(() => {
    $voiceIdleTimeoutMs.set(0)
    cleanup()
    vi.useRealTimers()
  })

  const advance = (ms: number) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

  async function startIdleLive(turn: { reply: null | VoiceReply } = { reply: null }) {
    const onIdleTimeout = vi.fn()
    const hook = renderHook(
      ({ busy }: { busy: boolean }) =>
        useVoiceLiveConversation({
          busy,
          consumePendingResponse: () => {
            turn.reply = null
          },
          enabled: true,
          onIdleTimeout,
          onSubmit: vi.fn(),
          pendingResponse: () => turn.reply,
          seedHistory: () => []
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })

    return { handlers: transport.handlers.at(-1)!, hook, onIdleTimeout }
  }

  it('stays disabled when $voiceIdleTimeoutMs is 0', async () => {
    const { hook, onIdleTimeout } = await startIdleLive()
    expect(hook.result.current.status).toBe('listening')

    await advance(120_000)

    expect(hook.result.current.status).toBe('listening')
    expect(onIdleTimeout).not.toHaveBeenCalled()
    expect($notifications.get()).toEqual([])
  })

  it('ends silently and calls onIdleTimeout after configured quiet duration', async () => {
    $voiceIdleTimeoutMs.set(10_000)
    const { hook, onIdleTimeout } = await startIdleLive()
    expect(hook.result.current.status).toBe('listening')

    await advance(9_900)
    expect(hook.result.current.status).toBe('listening')
    expect(onIdleTimeout).not.toHaveBeenCalled()

    await advance(100)
    expect(hook.result.current.status).toBe('idle')
    expect(onIdleTimeout).toHaveBeenCalledTimes(1)
    expect($notifications.get()).toEqual([])
  })

  it('resets the countdown on user speech (onUserSpeaking / onTranscript) and assistant speech (onSpeakingChange)', async () => {
    $voiceIdleTimeoutMs.set(10_000)
    const { handlers, hook, onIdleTimeout } = await startIdleLive()

    await advance(6_000)
    act(() => handlers.onUserSpeaking?.(true))
    await advance(1_000)
    act(() => handlers.onUserSpeaking?.(false))

    await advance(9_000)
    expect(onIdleTimeout).not.toHaveBeenCalled()

    act(() => {
      handlers.onTranscript?.({ endMs: 16_000, speaker: 'user', startMs: 15_500, text: 'hello' })
    })
    await advance(9_000)
    expect(onIdleTimeout).not.toHaveBeenCalled()

    act(() => handlers.onSpeakingChange?.(true))
    expect(hook.result.current.status).toBe('speaking')
    await advance(4_000)
    act(() => handlers.onSpeakingChange?.(false))
    expect(hook.result.current.status).toBe('listening')

    await advance(9_500)
    expect(onIdleTimeout).not.toHaveBeenCalled()
    await advance(500)
    expect(onIdleTimeout).toHaveBeenCalledTimes(1)
    expect(hook.result.current.status).toBe('idle')
    expect($notifications.get()).toEqual([])
  })

  it('does not fire while busy or delegating, and starts a fresh countdown after delegation finishes', async () => {
    $voiceIdleTimeoutMs.set(10_000)
    const turn: { reply: null | VoiceReply } = { reply: null }
    const { handlers, hook, onIdleTimeout } = await startIdleLive(turn)

    await advance(4_000)
    act(() => {
      void handlers.onDelegation('d1', [{ endMs: 1, speaker: 'user', startMs: 0, text: 'check status' }])
    })
    hook.rerender({ busy: true })

    await advance(25_000)
    expect(onIdleTimeout).not.toHaveBeenCalled()
    expect(hook.result.current.status).toBe('thinking')

    turn.reply = voiceReply(false, ['m1', 'All done.'])
    hook.rerender({ busy: false })
    await advance(2_000)
    expect(hook.result.current.status).toBe('listening')
    expect(onIdleTimeout).not.toHaveBeenCalled()

    await advance(9_000)
    expect(onIdleTimeout).not.toHaveBeenCalled()
    await advance(1_500)
    expect(onIdleTimeout).toHaveBeenCalledTimes(1)
    expect(hook.result.current.status).toBe('idle')
  })

  it('pauses while manually muted and restarts a fresh countdown after unmuting', async () => {
    $voiceIdleTimeoutMs.set(10_000)
    const { hook, onIdleTimeout } = await startIdleLive()

    await advance(6_000)
    act(() => hook.result.current.toggleMute())
    expect(hook.result.current.muted).toBe(true)

    await advance(30_000)
    expect(onIdleTimeout).not.toHaveBeenCalled()
    expect(hook.result.current.muted).toBe(true)

    act(() => hook.result.current.toggleMute())
    expect(hook.result.current.muted).toBe(false)

    await advance(9_500)
    expect(onIdleTimeout).not.toHaveBeenCalled()
    await advance(500)
    expect(onIdleTimeout).toHaveBeenCalledTimes(1)
    expect(hook.result.current.status).toBe('idle')
  })
})
