// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import type { PrimedLiveAudio } from '@/lib/live-audio'
import type { LiveTransportDeps } from '@/lib/live-voice-transport'
import { sanitizeTextForSpeech } from '@/lib/speech-text'
import type {
  LiveTranscriptFragment,
  LiveVoiceEngine,
  LiveVoiceTransport,
  VoiceLiveHandlers
} from '@/lib/voice-live'
import { notifyError } from '@/store/notifications'

import { useVoiceLiveChatGuard } from './use-voice-live-chat-guard'
import { DELEGATION_TIMEOUT_MS, useVoiceLiveConversation } from './use-voice-live-conversation'

// The hook drives any LiveVoiceTransport, and the only thing that differs
// between GPT-Live and Gemini Live is `streamsReplies`: a streaming transport
// is fed Hermes' sentences as they are written, a non-streaming one gets ONE
// `deliverResult` when the turn settles. The transport is the only seam, so a
// fake records every call the hook makes and hands back the handlers it was
// given (tests play the vendor side through them).

interface FakeTransport extends LiveVoiceTransport {
  acceptDelegation: Mock<LiveVoiceTransport['acceptDelegation']>
  close: Mock<LiveVoiceTransport['close']>
  deliverResult: Mock<LiveVoiceTransport['deliverResult']>
  interrupt?: Mock<() => void>
  resume: Mock<LiveVoiceTransport['resume']>
  speak: Mock<LiveVoiceTransport['speak']>
  stopTurn: Mock<LiveVoiceTransport['stopTurn']>
}

interface CreatedTransport {
  deps: LiveTransportDeps
  engine: LiveVoiceEngine
  handlers: VoiceLiveHandlers
  /** Ack/result calls in the order the hook made them. */
  order: string[]
  transport: FakeTransport
}

const live = vi.hoisted(() => ({
  /** What the transport's transcript holds when a delegation snapshots it. */
  transcript: [] as LiveTranscriptFragment[],
  created: [] as CreatedTransport[],
  interruptible: true,
  streams: false
}))

function buildFake(order: string[]): FakeTransport {
  return {
    acceptDelegation: vi.fn<LiveVoiceTransport['acceptDelegation']>((id, accepted) => {
      order.push(`accept:${id}:${accepted}`)
    }),
    activeDelegationId: null,
    beginDelegation: vi.fn<NonNullable<LiveVoiceTransport['beginDelegation']>>(() => live.transcript),
    close: vi.fn<LiveVoiceTransport['close']>(),
    deliverResult: vi.fn<LiveVoiceTransport['deliverResult']>(id => {
      order.push(`deliver:${id}`)
    }),
    ...(live.interruptible ? { interrupt: vi.fn<() => void>() } : {}),
    resume: vi.fn<LiveVoiceTransport['resume']>(),
    setMuted: vi.fn<LiveVoiceTransport['setMuted']>(),
    speak: vi.fn<LiveVoiceTransport['speak']>(),
    start: vi.fn<LiveVoiceTransport['start']>(async () => {}),
    stopTurn: vi.fn<LiveVoiceTransport['stopTurn']>(),
    streamsReplies: live.streams,
    think: vi.fn<LiveVoiceTransport['think']>()
  }
}

vi.mock('@/lib/live-voice-transport', () => ({
  createLiveVoiceTransport: (
    engine: LiveVoiceEngine,
    handlers: VoiceLiveHandlers,
    _owner: unknown,
    deps: LiveTransportDeps = {}
  ) => {
    const order: string[] = []
    const transport = buildFake(order)

    live.created.push({ deps, engine, handlers, order, transport })

    return transport
  }
}))

vi.mock('@/store/notifications', async importOriginal => ({
  ...((await importOriginal()) as Record<string, unknown>),
  notify: vi.fn(),
  notifyError: vi.fn()
}))

interface TurnResponse {
  id: string
  pending: boolean
  text: string
}

interface MountOptions {
  onInterrupt?: Mock<() => Promise<void> | void>
  onSubmit?: Mock<(text: string, voiceContext: string, onAccepted?: unknown) => Promise<boolean> | boolean>
  streams?: boolean
  takePrimedAudio?: () => null | PrimedLiveAudio
}

const WEATHER = 'What is the weather in Paris?'

const TIMEOUT_TEXT = 'Hermes is still working on that; the answer will appear in the chat.'
const SUPERSEDED_TEXT = 'Superseded by a newer request.'

function fragments(text: string): LiveTranscriptFragment[] {
  return [{ endMs: 1000, speaker: 'user', startMs: 0, text }]
}

function advance(ms: number) {
  return act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

/** Let the in-flight `onSubmit` continuation run. */
function settle() {
  return advance(0)
}

/**
 * Mount the conversation hook over a fake transport and start it. `turn` is the
 * Hermes side the hook polls: `turn.response` is the pending response and
 * `setBusy` flips the gateway's running flag.
 */
async function mountStarted(options: MountOptions = {}) {
  live.streams = options.streams ?? false
  live.interruptible = !live.streams
  const turn = { response: null as null | TurnResponse }
  const consumePendingResponse = vi.fn()
  const onSubmit = options.onSubmit ?? vi.fn(async () => true)
  let stopRunning: () => void = () => {}
  // Stop ends the turn: the gateway reports idle once the cancel lands.
  const onInterrupt = options.onInterrupt ?? vi.fn(() => stopRunning())

  const hook = renderHook(
    (props: { busy: boolean; sessionId: null | string }) =>
      useVoiceLiveConversation({
        busy: props.busy,
        consumePendingResponse,
        enabled: true,
        engine: live.streams ? 'gpt-live' : 'gemini-live',
        onInterrupt,
        onSubmit,
        pendingResponse: () => turn.response,
        seedHistory: () => [],
        sessionId: props.sessionId,
        takePrimedAudio: options.takePrimedAudio
      }),
    { initialProps: { busy: false, sessionId: 'chat-a' as null | string } }
  )

  let currentSession: null | string = 'chat-a'
  let currentBusy = false
  stopRunning = () => {
    currentBusy = false
    hook.rerender({ busy: false, sessionId: currentSession })
  }

  await act(async () => {
    await hook.result.current.start()
  })

  const session = live.created.at(-1) as CreatedTransport

  return {
    consumePendingResponse,
    hook,
    onInterrupt,
    onSubmit,
    session,
    setBusy: (busy: boolean) => {
      currentBusy = busy
      hook.rerender({ busy, sessionId: currentSession })
    },
    switchChat: (sessionId: null | string) => {
      currentSession = sessionId
      hook.rerender({ busy: currentBusy, sessionId })
    },
    turn
  }
}

type Mounted = Awaited<ReturnType<typeof mountStarted>>

/** The vendor asks Hermes for help, and the submit round-trip settles. */
async function delegate(mounted: Mounted, id: string, text = WEATHER, request?: string) {
  await act(async () => {
    mounted.session.handlers.onDelegation(id, fragments(text), request)
    await vi.advanceTimersByTimeAsync(0)
  })
}

function deferredSubmit() {
  let resolve!: (accepted: boolean) => void

  const onSubmit = vi.fn<(text: string, voiceContext: string, onAccepted?: unknown) => Promise<boolean> | boolean>(
    () =>
      new Promise<boolean>(done => {
        resolve = done
      })
  )

  return { onSubmit, resolve: (accepted: boolean) => resolve(accepted) }
}

beforeEach(() => {
  vi.useFakeTimers()
  live.created.length = 0
  live.transcript = []
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
})

describe('Gemini Live conversation: transport wiring', () => {
  it('builds the transport for the engine it was given, passing the primed audio and a barge-in boolean', async () => {
    const primed = {} as PrimedLiveAudio
    await mountStarted({ takePrimedAudio: () => primed })

    const [created] = live.created

    expect(live.created).toHaveLength(1)
    expect(created.engine).toBe('gemini-live')
    expect(created.deps.primed).toBe(primed)
    expect(typeof created.deps.speakerBargeIn).toBe('boolean')
  })

  it('passes no primed audio when the composer has none', async () => {
    await mountStarted()

    expect(live.created[0].deps.primed).toBeNull()
  })
})

describe('Gemini Live conversation: delegation', () => {
  it('submits the latest user words with the exchange as context, then acks the call as running', async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')

    expect(mounted.onSubmit).toHaveBeenCalledWith(WEATHER, `User: ${WEATHER}`, expect.any(Function))
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d1', true)
    expect(mounted.hook.result.current.status).toBe('thinking')
  })

  it("falls back to the model's own request wording only when the transcript is empty", async () => {
    const empty = await mountStarted()

    await act(async () => {
      empty.session.handlers.onDelegation('d1', [], '  Check   the\nweather ')
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(empty.onSubmit).toHaveBeenCalledWith('Check the weather', '', expect.any(Function))
    cleanup()

    const spoken = await mountStarted()

    await delegate(spoken, 'd2', WEATHER, 'something the model paraphrased')

    expect(spoken.onSubmit).toHaveBeenCalledWith(WEATHER, `User: ${WEATHER}`, expect.any(Function))
  })

  it('acks failed and clears the delegation when no turn was started', async () => {
    const onSubmit = vi.fn(async () => false)
    const mounted = await mountStarted({ onSubmit })

    await delegate(mounted, 'd1')

    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d1', false)
    expect(mounted.hook.result.current.status).toBe('listening')

    // No delegation is left to settle, and a non-streaming voice is never spoken to.
    await advance(2_000)

    expect(mounted.session.transport.deliverResult).not.toHaveBeenCalled()
    expect(mounted.session.transport.speak).not.toHaveBeenCalled()
  })

  it('acks failed and surfaces the error when the submit throws', async () => {
    const onSubmit = vi.fn(async () => {
      throw new Error('gateway down')
    })

    const mounted = await mountStarted({ onSubmit })

    await delegate(mounted, 'd1')

    expect(notifyError).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d1', false)
    expect(mounted.hook.result.current.status).toBe('listening')
  })

  it('answers a superseded call once and interrupts the running turn', async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    await delegate(mounted, 'd2', 'Actually, check the build status')
    // The cancel lands on the next idle poll.
    await advance(100)

    const { deliverResult } = mounted.session.transport

    expect(mounted.onInterrupt).toHaveBeenCalledTimes(1)
    expect(deliverResult).toHaveBeenCalledTimes(1)
    expect(deliverResult).toHaveBeenCalledWith('d1', SUPERSEDED_TEXT)
    expect(mounted.onSubmit).toHaveBeenLastCalledWith('Actually, check the build status', expect.any(String), expect.any(Function))
    expect(mounted.session.order).toEqual(['accept:d1:true', 'deliver:d1', 'accept:d2:true'])

    // The old call stays answered once, however long the new turn runs.
    await advance(2_000)

    expect(deliverResult).toHaveBeenCalledTimes(1)
  })

  it('submits a new delegation only after the prior submit settled and its turn stopped', async () => {
    const first = deferredSubmit()
    const onSubmit = vi
      .fn<(text: string, voiceContext: string) => Promise<boolean> | boolean>()
      .mockImplementationOnce(first.onSubmit)
      .mockResolvedValue(true)

    const mounted = await mountStarted({ onSubmit })

    await delegate(mounted, 'd1')
    await delegate(mounted, 'd2', 'Actually, check the build status')

    // d1's submit is still in flight: d2 queues behind it and cancels nothing yet.
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(mounted.onInterrupt).not.toHaveBeenCalled()

    mounted.setBusy(true)
    first.resolve(true)
    await settle()
    await advance(100)

    // d1's turn is owned and running: it is cancelled before d2 submits.
    expect(mounted.onInterrupt).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenCalledTimes(2)
    // d1's answer waits for its own ack.
    expect(mounted.session.order).toEqual(['accept:d1:true', 'deliver:d1', 'accept:d2:true'])
  })

  it('waits for the cancelled turn to stop running before it submits', async () => {
    const onInterrupt = vi.fn()
    const mounted = await mountStarted({ onInterrupt })

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    await delegate(mounted, 'd2', 'Actually, check the build status')

    expect(onInterrupt).toHaveBeenCalledTimes(1)
    expect(mounted.onSubmit).toHaveBeenCalledTimes(1)

    mounted.setBusy(false)
    await advance(100)

    expect(mounted.onSubmit).toHaveBeenCalledTimes(2)
  })

  it('snapshots the transcript only after the Stop settles, so words spoken meanwhile ride the submit', async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    live.transcript = fragments('Actually, check the build status')
    await delegate(mounted, 'd2', 'Actually, check the build status')

    expect(mounted.onSubmit).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.beginDelegation).not.toHaveBeenCalledWith('d2')

    // Spoken while the Stop is still pending.
    live.transcript = [...fragments('Actually, check the build status'), ...fragments(' and the lint run')]
    mounted.setBusy(false)
    await advance(100)

    expect(mounted.onSubmit).toHaveBeenLastCalledWith(
      'Actually, check the build status and the lint run',
      expect.stringContaining('lint run'),
      expect.any(Function)
    )
  })

  it('does not hand the cancelled turn reply to the new delegation', async () => {
    const onInterrupt = vi.fn()
    const mounted = await mountStarted({ onInterrupt })

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    mounted.turn.response = { id: 'old', pending: false, text: 'Old answer.' }
    await delegate(mounted, 'd2', 'Actually, check the build status')
    await advance(1_000)

    expect(mounted.session.transport.deliverResult).not.toHaveBeenCalledWith('d2', expect.anything())
    expect(mounted.session.transport.acceptDelegation).not.toHaveBeenCalledWith('d2', true)
  })

  it('withdraws a call superseded before its submit ever started', async () => {
    const first = deferredSubmit()
    const onSubmit = vi
      .fn<(text: string, voiceContext: string) => Promise<boolean> | boolean>()
      .mockImplementationOnce(first.onSubmit)
      .mockResolvedValue(true)

    const mounted = await mountStarted({ onSubmit })

    await delegate(mounted, 'd1')
    await delegate(mounted, 'd2', 'second')
    await delegate(mounted, 'd3', 'third')
    first.resolve(true)
    await settle()
    await advance(100)

    const texts = onSubmit.mock.calls.map(call => call[0])

    expect(texts).toEqual([WEATHER, 'third'])
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d2', false)
    expect(mounted.session.transport.acceptDelegation).not.toHaveBeenCalledWith('d2', true)
  })

  it('does not submit a second turn when the cancel never lands, and reports the new call as not accepted', async () => {
    const onInterrupt = vi.fn()
    const mounted = await mountStarted({ onInterrupt })

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    await delegate(mounted, 'd2', 'Actually, check the build status')
    await advance(6_000)

    expect(onInterrupt).toHaveBeenCalledTimes(1)
    expect(mounted.onSubmit).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d2', false)
    expect(mounted.session.transport.acceptDelegation).not.toHaveBeenCalledWith('d2', true)
  })

  it('withdraws a queued call, without cancelling anything, once the chat changed', async () => {
    const first = deferredSubmit()
    const onSubmit = vi
      .fn<(text: string, voiceContext: string) => Promise<boolean> | boolean>()
      .mockImplementationOnce(first.onSubmit)
      .mockResolvedValue(true)

    const mounted = await mountStarted({ onSubmit })

    await delegate(mounted, 'd1')
    await delegate(mounted, 'd2', 'second')
    mounted.setBusy(true)
    mounted.switchChat('chat-b')
    first.resolve(true)
    await settle()
    await advance(100)

    expect(mounted.onInterrupt).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d1', false)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d2', false)
    expect(mounted.session.transport.acceptDelegation).not.toHaveBeenCalledWith('d2', true)
  })

  it("never speaks another chat's reply into the call after the chat changed", async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    mounted.switchChat('chat-b')
    mounted.turn.response = { id: 'b1', pending: false, text: 'Reply from chat B.' }
    mounted.setBusy(false)
    await advance(2_000)

    const { deliverResult } = mounted.session.transport

    expect(deliverResult).toHaveBeenCalledTimes(1)
    expect(deliverResult).not.toHaveBeenCalledWith('d1', 'Reply from chat B.')
    expect(mounted.onInterrupt).not.toHaveBeenCalled()
  })

  it('treats a request after the switch as a fresh call of the new chat', async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    mounted.switchChat('chat-b')
    await delegate(mounted, 'd2', 'Actually, check the build status')
    await advance(100)

    // d1 (chat A) is already settled and owns nothing; d2 is its own call.
    expect(mounted.onInterrupt).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d2', true)
  })

  it('interrupts a busy turn of the same chat on the very first call, then submits (GPT-Live)', async () => {
    const mounted = await mountStarted({ streams: true })

    mounted.setBusy(true)
    await delegate(mounted, 'd1')
    await advance(100)

    expect(mounted.onInterrupt).toHaveBeenCalledTimes(1)
    expect(mounted.onSubmit).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d1', true)
  })

  it('does not interrupt on a supersede when no turn is running', async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')
    await delegate(mounted, 'd2', 'Actually, check the build status')

    expect(mounted.onInterrupt).not.toHaveBeenCalled()
    expect(mounted.session.transport.deliverResult).toHaveBeenCalledWith('d1', SUPERSEDED_TEXT)
  })

  it('delivers the new turn its own result after superseding the old one', async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    await delegate(mounted, 'd2', 'Actually, check the build status')

    mounted.turn.response = { id: 'r2', pending: false, text: 'The build is green.' }
    mounted.setBusy(false)
    await advance(1_000)

    const { deliverResult } = mounted.session.transport

    expect(deliverResult).toHaveBeenCalledTimes(2)
    expect(deliverResult).toHaveBeenLastCalledWith('d2', 'The build is green.')
  })
})

describe('Gemini Live conversation: result delivery', () => {
  it('delivers the full sanitized answer exactly once when the turn settles, and never streams', async () => {
    const mounted = await mountStarted()
    const { deliverResult, speak } = mounted.session.transport

    await delegate(mounted, 'd1')
    mounted.setBusy(true)

    // Mid-turn, with sentences already written: a non-streaming voice hears nothing yet.
    mounted.turn.response = { id: 'r1', pending: true, text: 'It is **sunny** in Paris. Highs near' }
    await advance(1_000)

    expect(deliverResult).not.toHaveBeenCalled()
    expect(speak).not.toHaveBeenCalled()

    const text = 'It is **sunny** in Paris. Highs near 20 degrees, see `forecast`.'

    mounted.turn.response = { id: 'r1', pending: false, text }
    mounted.setBusy(false)
    await advance(2_000)

    expect(sanitizeTextForSpeech(text)).not.toContain('*')
    expect(deliverResult).toHaveBeenCalledTimes(1)
    expect(deliverResult).toHaveBeenCalledWith('d1', sanitizeTextForSpeech(text))
    expect(speak).not.toHaveBeenCalled()
    expect(mounted.consumePendingResponse).toHaveBeenCalled()
    expect(mounted.hook.result.current.status).toBe('listening')
  })

  it('holds the result until the call is acked, so the ack always comes first', async () => {
    const submit = deferredSubmit()
    const mounted = await mountStarted({ onSubmit: submit.onSubmit })

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    mounted.turn.response = { id: 'r1', pending: false, text: 'It is sunny.' }
    mounted.setBusy(false)
    await advance(1_000)

    expect(mounted.session.transport.deliverResult).not.toHaveBeenCalled()

    submit.resolve(true)
    await settle()
    await advance(400)

    expect(mounted.session.order).toEqual(['accept:d1:true', 'deliver:d1'])
    expect(mounted.session.transport.deliverResult).toHaveBeenCalledWith('d1', 'It is sunny.')
  })

  it('reports a turn that settled without a spoken reply once, with some non-empty text', async () => {
    const mounted = await mountStarted()

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    await advance(400)
    mounted.setBusy(false)
    await advance(2_000)

    const { deliverResult } = mounted.session.transport

    expect(deliverResult).toHaveBeenCalledTimes(1)
    expect(deliverResult).toHaveBeenCalledWith('d1', expect.stringMatching(/\S/))
    expect(mounted.hook.result.current.status).toBe('listening')
  })

  it('tells the voice the turn is still running after DELEGATION_TIMEOUT_MS, without interrupting Hermes', async () => {
    const mounted = await mountStarted()
    const { deliverResult } = mounted.session.transport

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    mounted.turn.response = { id: 'r1', pending: true, text: 'Still digging through the logs' }

    await advance(DELEGATION_TIMEOUT_MS - 1_000)

    expect(deliverResult).not.toHaveBeenCalled()

    await advance(2_000)

    expect(deliverResult).toHaveBeenCalledTimes(1)
    expect(deliverResult).toHaveBeenCalledWith('d1', TIMEOUT_TEXT)
    expect(mounted.onInterrupt).not.toHaveBeenCalled()
    expect(mounted.hook.result.current.status).toBe('listening')

    // The late answer lands in the chat only: the call already has its one result.
    mounted.turn.response = { id: 'r1', pending: false, text: 'Found it.' }
    mounted.setBusy(false)
    await advance(2_000)

    expect(deliverResult).toHaveBeenCalledTimes(1)
    expect(mounted.onInterrupt).not.toHaveBeenCalled()
  })
})

describe('Gemini Live conversation: ending mid-submit', () => {
  it('sends no ack to a closed session and cancels a turn that landed anyway', async () => {
    const submit = deferredSubmit()
    const mounted = await mountStarted({ onSubmit: submit.onSubmit })

    await delegate(mounted, 'd1')

    await act(async () => {
      await mounted.hook.result.current.end()
    })

    submit.resolve(true)
    await settle()

    expect(mounted.session.transport.close).toHaveBeenCalled()
    expect(mounted.session.transport.acceptDelegation).not.toHaveBeenCalled()
    expect(mounted.session.transport.deliverResult).not.toHaveBeenCalled()
    expect(mounted.hook.result.current.status).toBe('idle')
  })

  it('never fires the generic Stop for a turn that landed after the session closed', async () => {
    const submit = deferredSubmit()
    const mounted = await mountStarted({ onSubmit: submit.onSubmit })

    await delegate(mounted, 'd1')
    mounted.setBusy(true)

    await act(async () => {
      await mounted.hook.result.current.end()
    })

    submit.resolve(true)
    await settle()
    await advance(1_000)

    // The turn can no longer be told apart from the user's own: leave it alone.
    expect(mounted.onInterrupt).not.toHaveBeenCalled()
  })

  it('has nothing to cancel when the submit that outlived the session started no turn', async () => {
    const submit = deferredSubmit()
    const mounted = await mountStarted({ onSubmit: submit.onSubmit })

    await delegate(mounted, 'd1')

    await act(async () => {
      await mounted.hook.result.current.end()
    })

    submit.resolve(false)
    await settle()

    expect(mounted.session.transport.acceptDelegation).not.toHaveBeenCalled()
    expect(mounted.onInterrupt).not.toHaveBeenCalled()
  })
})

describe('Gemini Live conversation: session state', () => {
  it('surfaces the tap-to-resume need and resumes inside the same call', async () => {
    const mounted = await mountStarted()

    act(() => {
      mounted.session.handlers.onNeedsResume?.(true)
    })

    expect(mounted.hook.result.current.needsResume).toBe(true)

    // Not wrapped in act and not awaited: the browser only restarts audio from
    // inside the gesture's own call stack.
    mounted.hook.result.current.resume()

    expect(mounted.session.transport.resume).toHaveBeenCalledTimes(1)

    act(() => {
      mounted.session.handlers.onNeedsResume?.(false)
    })

    expect(mounted.hook.result.current.needsResume).toBe(false)
  })

  it('does not end the mic stream while audio is paused', async () => {
    const mounted = await mountStarted()

    act(() => {
      mounted.session.handlers.onPausedChange?.(true)
    })

    mounted.hook.result.current.stopTurn()
    expect(mounted.session.transport.stopTurn).not.toHaveBeenCalled()

    act(() => {
      mounted.session.handlers.onPausedChange?.(false)
    })

    mounted.hook.result.current.stopTurn()
    expect(mounted.session.transport.stopTurn).toHaveBeenCalledTimes(1)
  })

  it('follows the audio lifecycle pause', async () => {
    const mounted = await mountStarted()

    act(() => {
      mounted.session.handlers.onPausedChange?.(true)
    })

    expect(mounted.hook.result.current.paused).toBe(true)

    act(() => {
      mounted.session.handlers.onPausedChange?.(false)
    })

    expect(mounted.hook.result.current.paused).toBe(false)
  })

  it('shows thinking while the model is busy and listening once it is not', async () => {
    const mounted = await mountStarted()

    expect(mounted.hook.result.current.status).toBe('listening')

    act(() => {
      mounted.session.handlers.onModelBusy?.(true)
    })

    expect(mounted.hook.result.current.status).toBe('thinking')

    act(() => {
      mounted.session.handlers.onModelBusy?.(false)
    })

    expect(mounted.hook.result.current.status).toBe('listening')
  })

  it('shows speaking over a busy model and offers a manual interrupt that reaches the transport', async () => {
    const mounted = await mountStarted()

    act(() => {
      mounted.session.handlers.onModelBusy?.(true)
      mounted.session.handlers.onSpeakingChange?.(true)
    })

    expect(mounted.hook.result.current.status).toBe('speaking')
    expect(mounted.hook.result.current.levelStore.get()).toBeGreaterThan(0)
    expect(mounted.hook.result.current.interrupt).toBeDefined()

    mounted.hook.result.current.interrupt?.()

    expect(mounted.session.transport.interrupt).toHaveBeenCalledTimes(1)

    act(() => {
      mounted.session.handlers.onSpeakingChange?.(false)
    })

    expect(mounted.hook.result.current.status).toBe('thinking')
    expect(mounted.hook.result.current.levelStore.get()).toBe(0)
  })
})

describe('streaming transport (GPT-Live) through the same hook', () => {
  it('still streams the reply as sentences and never delivers a one-shot result', async () => {
    const mounted = await mountStarted({ streams: true })
    const { deliverResult, speak } = mounted.session.transport

    await delegate(mounted, 'd1')
    mounted.setBusy(true)

    mounted.turn.response = { id: 'r1', pending: true, text: 'First sentence. Second part still going' }
    await advance(400)

    // Only the completed sentence is spoken while the rest is still being written.
    expect(speak).toHaveBeenCalledTimes(1)
    expect(speak).toHaveBeenCalledWith('d1', 'First sentence.')

    const text = 'First sentence. Second part done.'

    mounted.turn.response = { id: 'r1', pending: false, text }
    mounted.setBusy(false)
    await advance(2_000)

    expect(speak.mock.calls.map(([, chunk]) => chunk).join('')).toBe(sanitizeTextForSpeech(text))
    expect(deliverResult).not.toHaveBeenCalled()
    expect(mounted.hook.result.current.status).toBe('listening')
  })

  it('has no manual interrupt when the transport offers none', async () => {
    const mounted = await mountStarted({ streams: true })

    expect(mounted.hook.result.current.interrupt).toBeUndefined()
  })

  it('does not apply the delegation timeout to a long streamed reply', async () => {
    const mounted = await mountStarted({ streams: true })

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    await advance(DELEGATION_TIMEOUT_MS + 2_000)

    expect(mounted.session.transport.deliverResult).not.toHaveBeenCalled()
    expect(mounted.hook.result.current.status).toBe('thinking')
  })

  it('does not deliver a superseded result either', async () => {
    const mounted = await mountStarted({ streams: true })

    await delegate(mounted, 'd1')
    mounted.setBusy(true)
    await delegate(mounted, 'd2', 'Actually, check the build status')

    expect(mounted.onInterrupt).toHaveBeenCalledTimes(1)
    expect(mounted.session.transport.deliverResult).not.toHaveBeenCalled()
  })

  it('speaks a failure line when the turn could not be started', async () => {
    const onSubmit = vi.fn(async () => false)
    const mounted = await mountStarted({ onSubmit, streams: true })

    await delegate(mounted, 'd1')

    expect(mounted.session.transport.speak).toHaveBeenCalledWith('d1', expect.stringMatching(/\S/))
    expect(mounted.session.transport.deliverResult).not.toHaveBeenCalled()
    expect(mounted.hook.result.current.status).toBe('listening')
  })
})

describe('Gemini Live conversation: queue integrity', () => {
  it('never delivers a result for a queued call that was never accepted', async () => {
    const first = deferredSubmit()
    const onSubmit = vi
      .fn<(text: string, voiceContext: string) => Promise<boolean> | boolean>()
      .mockImplementationOnce(first.onSubmit)
      .mockResolvedValue(true)

    const mounted = await mountStarted({ onSubmit })

    await delegate(mounted, 'd1')
    await delegate(mounted, 'd2', 'second')
    await delegate(mounted, 'd3', 'third')
    first.resolve(true)
    await settle()
    await advance(100)

    const { deliverResult } = mounted.session.transport

    expect(deliverResult).not.toHaveBeenCalledWith('d2', expect.anything())
    expect(mounted.session.order.indexOf('accept:d2:false')).toBeGreaterThan(-1)
    expect(mounted.session.order).not.toContain('accept:d2:true')
  })

  it('keeps running later delegations after the transport threw while acking one', async () => {
    const mounted = await mountStarted()

    mounted.session.transport.acceptDelegation.mockImplementationOnce(() => {
      throw new Error('socket closed')
    })

    await delegate(mounted, 'd1')
    await delegate(mounted, 'd2', 'second')
    await advance(100)

    expect(notifyError).toHaveBeenCalled()
    expect(mounted.onSubmit).toHaveBeenCalledTimes(2)
    expect(mounted.session.transport.acceptDelegation).toHaveBeenCalledWith('d2', true)
  })
})

describe('Gemini Live conversation: fresh chat switched mid-submit', () => {
  it("drops an existing chat's reply and never stops it when the composer left the unallocated chat", async () => {
    live.streams = false
    live.interruptible = true
    const haltRun = vi.fn()
    let admit: (accepted: boolean) => void = () => {}
    let admittedOptions: SubmitTextOptions | undefined
    const turn = { response: null as null | TurnResponse }

    const rawSubmit = vi.fn(
      (_text: string, options?: SubmitTextOptions) =>
        new Promise<boolean>(done => {
          admittedOptions = options
          admit = done
        })
    )

    const hook = renderHook(
      (props: { busy: boolean; sessionId: null | string }) => {
        const sessionIdRef = useRef<null | string>(props.sessionId)
        sessionIdRef.current = props.sessionId
        const guard = useVoiceLiveChatGuard({ haltRun, onSubmit: rawSubmit, sessionIdRef })

        return useVoiceLiveConversation({
          busy: props.busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          engine: 'gemini-live',
          onInterrupt: guard.interruptFromVoice,
          onSubmit: (text, voiceContext, onAccepted) =>
            guard.submitFromVoice(text, { onAccepted, surface: 'voice-live', voiceContext }),
          pendingResponse: () => turn.response,
          seedHistory: () => [],
          sessionId: props.sessionId
        })
      },
      { initialProps: { busy: false, sessionId: null as null | string } }
    )

    await act(async () => {
      await hook.result.current.start()
    })

    const session = live.created.at(-1) as CreatedTransport

    await act(async () => {
      session.handlers.onDelegation('d1', fragments(WEATHER))
      await vi.advanceTimersByTimeAsync(0)
    })

    // The user opens existing chat B while the fresh chat's submit is in flight.
    hook.rerender({ busy: false, sessionId: 'chat-b' })

    await act(async () => {
      admittedOptions?.onAccepted?.({ runtimeSessionId: 'chat-new', storedSessionId: null })
      admit(true)
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(session.transport.acceptDelegation).toHaveBeenCalledWith('d1', false)

    // Chat B answers something of its own; a later request must not stop B.
    turn.response = { id: 'b1', pending: false, text: 'Reply from chat B.' }
    hook.rerender({ busy: true, sessionId: 'chat-b' })

    await act(async () => {
      session.handlers.onDelegation('d2', fragments('second'))
      await vi.advanceTimersByTimeAsync(6_000)
    })

    expect(session.transport.deliverResult).not.toHaveBeenCalledWith(expect.anything(), 'Reply from chat B.')
    expect(haltRun).not.toHaveBeenCalled()
  })

  it("never answers the call with existing chat B's reply when A's receipt lands before B renders", async () => {
    live.streams = false
    live.interruptible = true
    const haltRun = vi.fn()
    let admit: (accepted: boolean) => void = () => {}
    let admittedOptions: SubmitTextOptions | undefined
    const turn = { response: null as null | TurnResponse }

    const rawSubmit = vi.fn(
      (_text: string, options?: SubmitTextOptions) =>
        new Promise<boolean>(done => {
          admittedOptions = options
          admit = done
        })
    )

    const hook = renderHook(
      (props: { busy: boolean; sessionId: null | string }) => {
        const sessionIdRef = useRef<null | string>(props.sessionId)
        sessionIdRef.current = props.sessionId
        const guard = useVoiceLiveChatGuard({ haltRun, onSubmit: rawSubmit, sessionIdRef })

        return useVoiceLiveConversation({
          busy: props.busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          engine: 'gemini-live',
          onInterrupt: guard.interruptFromVoice,
          onSubmit: (text, voiceContext, onAccepted) =>
            guard.submitFromVoice(text, { onAccepted, surface: 'voice-live', voiceContext }),
          pendingResponse: () => turn.response,
          seedHistory: () => [],
          sessionId: props.sessionId
        })
      },
      { initialProps: { busy: false, sessionId: null as null | string } }
    )

    await act(async () => {
      await hook.result.current.start()
    })

    const session = live.created.at(-1) as CreatedTransport

    await act(async () => {
      session.handlers.onDelegation('d1', fragments(WEATHER))
      await vi.advanceTimersByTimeAsync(0)
    })

    // A's receipt resolves while the composer still shows no id.
    await act(async () => {
      admittedOptions?.onAccepted?.({ runtimeSessionId: 'chat-new', storedSessionId: null })
      admit(true)
      await vi.advanceTimersByTimeAsync(0)
    })

    // Only then does the composer commit existing chat B, which answers on its own.
    turn.response = { id: 'b1', pending: false, text: 'Reply from existing-b' }
    hook.rerender({ busy: true, sessionId: 'existing-b' })
    hook.rerender({ busy: false, sessionId: 'existing-b' })
    await advance(6_000)

    expect(session.transport.deliverResult).not.toHaveBeenCalledWith('d1', expect.stringContaining('existing-b'))
    expect(haltRun).not.toHaveBeenCalled()
  })

  it("drops chat B's reply when one render switches to B and settles its turn", async () => {
    live.streams = false
    live.interruptible = true
    const haltRun = vi.fn()
    let admit: (accepted: boolean) => void = () => {}
    let admittedOptions: SubmitTextOptions | undefined
    const turn = { response: null as null | TurnResponse }

    const rawSubmit = vi.fn(
      (_text: string, options?: SubmitTextOptions) =>
        new Promise<boolean>(done => {
          admittedOptions = options
          admit = done
        })
    )

    const hook = renderHook(
      (props: { busy: boolean; sessionId: null | string }) => {
        const sessionIdRef = useRef<null | string>(props.sessionId)
        sessionIdRef.current = props.sessionId
        const guard = useVoiceLiveChatGuard({ haltRun, onSubmit: rawSubmit, sessionIdRef })

        return useVoiceLiveConversation({
          busy: props.busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          engine: 'gemini-live',
          onInterrupt: guard.interruptFromVoice,
          onSubmit: (text, voiceContext, onAccepted) =>
            guard.submitFromVoice(text, { onAccepted, surface: 'voice-live', voiceContext }),
          pendingResponse: () => turn.response,
          seedHistory: () => [],
          sessionId: props.sessionId
        })
      },
      { initialProps: { busy: false, sessionId: null as null | string } }
    )

    await act(async () => {
      await hook.result.current.start()
    })

    const session = live.created.at(-1) as CreatedTransport

    await act(async () => {
      session.handlers.onDelegation('d1', fragments(WEATHER))
      await vi.advanceTimersByTimeAsync(0)
    })

    // A's receipt resolves while the composer still shows no id.
    await act(async () => {
      admittedOptions?.onAccepted?.({ runtimeSessionId: 'chat-new', storedSessionId: null })
      admit(true)
      await vi.advanceTimersByTimeAsync(0)
    })

    // Only then does the composer commit existing chat B, which answers on its own.
    hook.rerender({ busy: true, sessionId: null })
    await advance(0)

    // ONE render both commits existing chat B and settles its turn with B's reply already there.
    turn.response = { id: 'b1', pending: false, text: 'Reply from existing-b' }
    hook.rerender({ busy: false, sessionId: 'existing-b' })
    await advance(6_000)

    expect(session.transport.deliverResult).not.toHaveBeenCalledWith('d1', expect.stringContaining('existing-b'))
    expect(haltRun).not.toHaveBeenCalled()
  })
})
