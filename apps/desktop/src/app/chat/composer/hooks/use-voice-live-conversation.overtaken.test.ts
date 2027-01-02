// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

// An answer the user's change overtook is never read out ahead of the answer to the change
// (live-voice-corrections.ts::overtakenByAside, requestSuperseded). GPT-Live is the transport.

interface VoiceReply {
  bubbles: { correction: number; id: string; startedAt?: number; text: string }[]
  corrections: number
  id: string
  pending: boolean
  text: string
}

/** A bubble's third field is when its message began (seconds, the chat's message clock). */
function voiceReply(pending: boolean, ...bubbles: [id: string, text: string, startedAt?: number][]): VoiceReply {
  return {
    bubbles: bubbles.map(([id, text, startedAt]) => ({
      correction: 0,
      id,
      ...(startedAt !== undefined && { startedAt }),
      text
    })),
    corrections: 0,
    id: bubbles[0][0],
    pending,
    text: bubbles.map(([, text]) => text).join('\n\n')
  }
}

const transport = vi.hoisted(() => ({
  handlers: [] as VoiceLiveHandlers[],
  sessions: [] as { dropQueuedSpeech: ReturnType<typeof vi.fn>; speak: ReturnType<typeof vi.fn> }[]
}))

vi.mock('@/lib/voice-live', async importOriginal => {
  const actual = (await importOriginal()) as Record<string, unknown>

  return {
    ...actual,
    VoiceLiveSession: class {
      activeDelegationId: null | string = null
      close = vi.fn()
      connected = true
      dropQueuedSpeech = vi.fn()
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

interface Turn {
  reply: null | VoiceReply
  steps?: number
  tool: null | { args?: Record<string, unknown>; name: string }
}

describe('Live voice: an answer the user changed is never read out', () => {
  beforeEach(() => {
    transport.handlers.length = 0
    transport.sessions.length = 0
    vi.useFakeTimers()
  })
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  /** `delegating`, plus words GPT-Live kept to itself joining the turn as a note (accepted). */
  async function delegatingWithAside(turn: Turn) {
    const onAside = vi.fn(async () => true)
    const hook = renderHook(
      ({ busy }) =>
        useVoiceLiveConversation({
          turnProgress: () => ({ stepsDone: turn.steps ?? 0, tool: turn.tool }),
          busy,
          consumePendingResponse: () => {
            turn.reply = null
          },
          enabled: true,
          onAside,
          onSubmit: vi.fn(),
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
    const request = { endMs: 1, speaker: 'user' as const, startMs: 0, text: 'warmest of Lisbon, Madrid and Paris' }
    act(() => {
      handlers.onDelegation('d1', [request])
    })
    hook.rerender({ busy: true })
    const wait = (ms: number) =>
      act(async () => {
        await vi.advanceTimersByTimeAsync(ms)
      })
    const steer = { endMs: 3, speaker: 'user' as const, startMs: 2, text: 'Actually, swap Paris for Rome.' }
    const aside = async () => {
      await act(async () => {
        await handlers.onDelegation('d1', [request, steer], { action: 'aside', request: steer.text, utterance: 2 })
      })
    }
    const said = () => session.speak.mock.calls.map(([, text]) => String(text)).join(' ')
    const now = () => Date.now() / 1000

    return { aside, handlers, hook, now, onAside, said, session, wait }
  }

  const PARIS = voiceReply(false, ['a1', 'Lisbon will be warmest at 15 degrees. Paris reaches 11.'])
  const ROME: [string, string] = ['a2', 'Lisbon is still warmest at 15 degrees. Rome reaches 14.']

  // lvf-s3-01: the steer joined the turn as it was finishing its Paris answer. Hermes never read it;
  // the gateway ran it as a follow-up turn whose Rome answer the voice never said, because the Paris
  // answer was read out first (the follow-up's aside row only reaches the chat on a later refresh).
  it('an answer finished before Hermes could read an aside is never voiced: the follow-up answer is', async () => {
    const turn: Turn = { reply: null, steps: 2, tool: null }
    const { aside, hook, onAside, said, wait } = await delegatingWithAside(turn)

    await wait(4_000)
    await aside()
    expect(onAside).toHaveBeenCalledOnce()
    turn.reply = PARIS
    hook.rerender({ busy: false })
    await wait(300)
    // The gateway runs the aside as its own turn; its answer lands below the Paris one.
    hook.rerender({ busy: true })
    await wait(2_000)
    turn.reply = voiceReply(false, ['a1', PARIS.text], ROME)
    hook.rerender({ busy: false })
    await wait(6_000)

    expect(said()).not.toContain('Paris')
    expect(said()).toContain('Rome reaches 14.')
  })

  // glr-fix-02: GPT-Live delegated the steer itself just as the Paris answer finished; the new
  // request's turn ran, and the Paris answer, delivered again below its prompt row, was read first.
  it('a request that supersedes a finished, unheard answer never has that answer voiced for it', async () => {
    const turn: Turn = { reply: null, steps: 2, tool: null }
    const { handlers, hook, now, said, wait } = await delegatingWithAside(turn)

    await wait(4_000)
    act(() => handlers.onSpeakingChange?.(true))
    const parisAt = now()
    turn.reply = voiceReply(false, ['a1', PARIS.text, parisAt])
    hook.rerender({ busy: false })
    await wait(300)
    act(() => {
      handlers.onDelegation('d2', [{ endMs: 3, speaker: 'user', startMs: 2, text: 'Actually, swap Paris for Rome.' }])
    })
    act(() => handlers.onSpeakingChange?.(false))
    hook.rerender({ busy: true })
    await wait(2_000)
    // The earlier turn's answer, delivered again as a new message below the new request's row.
    turn.reply = voiceReply(false, ['a1-again', PARIS.text, parisAt], [...ROME, now()])
    hook.rerender({ busy: false })
    await wait(6_000)

    expect(said()).not.toContain('Paris')
    expect(said()).toContain('Rome reaches 14.')
  })

  // Greptile on #168915: matching the abandoned answer by its words also dropped the new turn's
  // own result when it repeated a sentence.
  it("the new request's result is voiced in full even when it repeats the unheard answer's words", async () => {
    const turn: Turn = { reply: null, steps: 2, tool: null }
    const { handlers, hook, now, said, wait } = await delegatingWithAside(turn)

    await wait(4_000)
    act(() => handlers.onSpeakingChange?.(true))
    turn.reply = voiceReply(false, ['b1', 'The build passed.', now()])
    hook.rerender({ busy: false })
    await wait(300)
    act(() => {
      handlers.onDelegation('d2', [{ endMs: 3, speaker: 'user', startMs: 2, text: 'Rerun it and deploy.' }])
    })
    act(() => handlers.onSpeakingChange?.(false))
    hook.rerender({ busy: true })
    await wait(2_000)
    turn.reply = voiceReply(false, ['b2', 'The build passed.', now()], ['b3', 'Deployment finished.', now()])
    hook.rerender({ busy: false })
    await wait(6_000)

    expect(said()).toContain('The build passed.')
    expect(said()).toContain('Deployment finished.')
  })

  // Greptile on #168915: a request replaced on the app's side (not by a new GPT-Live delegation)
  // left its sentences queued in the transport, read out once the voice went quiet.
  it('a request replaced while its reply is queued for the voice has that queue dropped', async () => {
    const turn: Turn = { reply: null, steps: 2, tool: null }
    const { handlers, session, wait } = await delegatingWithAside(turn)

    await wait(4_000)
    session.dropQueuedSpeech.mockClear()
    await act(async () => {
      await handlers.onDelegation('d1', [{ endMs: 3, speaker: 'user', startMs: 2, text: 'Cancel that.' }], {
        action: 'cancel'
      })
    })

    expect(session.dropQueuedSpeech).toHaveBeenCalled()
  })

  it('an aside Hermes read at a later step leaves its answer to be voiced as usual', async () => {
    const turn: Turn = { reply: null, steps: 2, tool: null }
    const { aside, hook, said, wait } = await delegatingWithAside(turn)

    await wait(4_000)
    await aside()
    turn.steps = 3
    await wait(1_000)
    turn.reply = voiceReply(false, ROME)
    hook.rerender({ busy: false })
    await wait(1_000)

    expect(said()).toContain('Rome reaches 14.')
  })

  it('when no follow-up comes, the answer written before the aside is voiced once the turn stays over', async () => {
    const turn: Turn = { reply: null, steps: 2, tool: null }
    const { aside, hook, said, wait } = await delegatingWithAside(turn)

    await wait(4_000)
    await aside()
    turn.reply = PARIS
    hook.rerender({ busy: false })
    await wait(1_000)
    expect(said()).toBe('')

    await wait(5_000)
    expect(said()).toContain('Paris reaches 11.')
  })
})

describe('Live voice: a side question while Hermes works', () => {
  beforeEach(() => {
    transport.handlers.length = 0
    transport.sessions.length = 0
    vi.useFakeTimers()
  })
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  // Hermes answers questions (Teknium): GPT-Live only acknowledges one asked mid-task, and the words
  // join the running turn as one aside note; nothing restarts, cancels or answers it beside Hermes.
  it('joins the running task as one aside: no new request, no cancel, nothing spoken for it', async () => {
    const onAside = vi.fn(async () => true)
    const onInterrupt = vi.fn()
    const onSubmit = vi.fn()
    const hook = renderHook(
      ({ busy }) =>
        useVoiceLiveConversation({
          busy,
          consumePendingResponse: () => {},
          enabled: true,
          onAside,
          onInterrupt,
          onSubmit,
          pendingResponse: () => null,
          seedHistory: () => []
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers.at(-1)!
    const session = transport.sessions.at(-1)!
    const request = {
      endMs: 1,
      speaker: 'user' as const,
      startMs: 0,
      text: "Compare this weekend's highs in Lisbon and Rome"
    }
    act(() => {
      handlers.onDelegation('d1', [request])
    })
    hook.rerender({ busy: true })
    const side = { endMs: 3, speaker: 'user' as const, startMs: 2, text: "What's the capital of Australia?" }
    const ack = { endMs: 4, speaker: 'assistant' as const, startMs: 3, text: "Good question, I'll find that out too." }
    await act(async () => {
      await handlers.onDelegation('d1', [request, side, ack], { action: 'aside', request: side.text, utterance: 2 })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000)
    })

    expect(onAside.mock.calls).toEqual([["What's the capital of Australia?"]])
    expect(onSubmit).toHaveBeenCalledOnce()
    expect(onInterrupt).not.toHaveBeenCalled()
    expect(session.speak).not.toHaveBeenCalled()
  })
})
