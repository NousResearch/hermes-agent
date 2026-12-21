// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type ChatMessage, collectUnspokenTurnSpeech, toChatMessages } from '@/lib/chat-messages'
import type { VoiceLiveHandlers } from '@/lib/voice-live'
import { $notifications, clearNotifications } from '@/store/notifications'

import { inTurnWindow, type LiveAdmission, type TurnStart } from './live-voice-admissions'
import { useVoiceLiveConversation } from './use-voice-live-conversation'

// #142410: under display.busy_input_mode steer/queue a newer spoken request never kills the
// running turn (and its tool call): steer joins it, queue waits behind it for its own owner
// admission (live-voice-admissions.ts). Gemini Live is the transport (its hand-offs carry the
// explicit request).

const transport = vi.hoisted(() => ({
  dropped: 0,
  handlers: [] as VoiceLiveHandlers[],
  // What reached the voice as notes (`think`): progress and finished notes.
  notes: [] as [null | string, string][],
  speak: [] as [null | string, string][]
}))

vi.mock('@/lib/gemini-live', () => ({
  GeminiLiveSession: class {
    activeDelegationId: null | string = null
    close = vi.fn()
    connected = true
    dropQueuedSpeech = vi.fn(() => (transport.dropped += 1))
    instruct = vi.fn()
    progress = vi.fn()
    sessionId: null | string = null
    setMuted = vi.fn()
    speak = vi.fn((id: null | string, text: string) => transport.speak.push([id, text]))
    think = vi.fn((id: null | string, text: string) => transport.notes.push([id, text]))
    wrapUp = vi.fn()
    contextWindow = () => []

    constructor(handlers: VoiceLiveHandlers) {
      transport.handlers.push(handlers)
    }

    async start(): Promise<void> {}
  }
}))

describe('Live voice: busy_input_mode keeps a running turn for a newer request', () => {
  beforeEach(() => {
    transport.handlers.length = 0
    transport.speak.length = 0
    transport.notes.length = 0
  })
  afterEach(cleanup)

  /** A call whose voice handed off `Run the slow build`, now running (busy). */
  async function runningCall(
    busyInputMode: 'queue' | 'steer',
    steerResult: (() => Promise<boolean>) | boolean | Promise<boolean>
  ) {
    let admitted = 0
    const onSubmit = vi.fn((): LiveAdmission => ({ admissionId: `adm-${++admitted}` }))
    const onInterrupt = vi.fn()
    const onSteer = vi.fn(() => (typeof steerResult === 'function' ? steerResult() : steerResult))

    const hook = renderHook(
      ({ busy }: { busy: boolean }) =>
        useVoiceLiveConversation({
          busy,
          busyInputMode,
          consumePendingResponse: vi.fn(),
          enabled: true,
          mode: 'gemini-live',
          onInterrupt,
          onSteer,
          onSubmit,
          pendingResponse: () => null,
          seedHistory: () => [],
          turnStarts: () => []
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    const handlers = transport.handlers[0]
    const heard = [{ endMs: 1_000, speaker: 'user' as const, startMs: 0, text: 'Run the slow build' }]

    act(() => {
      void handlers.onDelegation('del-1', heard, { action: 'ask', request: 'Run the slow build' })
    })
    hook.rerender({ busy: true })

    const handOff = (id: string, action?: 'ask') =>
      act(async () => {
        void handlers.onDelegation(id, heard, { action, request: 'And also run the linter' })
        await Promise.resolve()
      })

    return { handOff, onInterrupt, onSteer, onSubmit }
  }

  // A refused steer is a fresh request, still without the interrupt.
  // A hand-off with no action (GPT-Live's ordinary one) is a request too.
  it.each([
    ['steer', true, 'ask', 1, 1],
    ['steer', true, undefined, 1, 1],
    ['steer', false, 'ask', 1, 2],
    ['queue', true, 'ask', 0, 2]
  ] as const)('busy_input_mode %s (steer accepted: %s, action %s) never interrupts the running turn', async (mode, accepted, action, steers, submits) => {
    const { handOff, onInterrupt, onSteer, onSubmit } = await runningCall(mode, accepted)
    await handOff('del-2', action)

    expect(onInterrupt).not.toHaveBeenCalled()
    expect(onSteer).toHaveBeenCalledTimes(steers)

    if (steers) {
      expect(onSteer).toHaveBeenCalledWith('And also run the linter', 'steer')
    }

    expect(onSubmit).toHaveBeenCalledTimes(submits)
  })

  // Gemini can hand one request off twice: the steered follow-up is the running request then, and
  // a refusal landing after the repeat still submits it once.
  it('a repeated hand-off of a steered request is not steered twice, nor lost when refused', async () => {
    let refuse = (_accepted: boolean) => {}
    const pending = new Promise<boolean>(resolve => (refuse = resolve))
    const { handOff, onInterrupt, onSteer, onSubmit } = await runningCall('steer', pending)
    await handOff('del-2', 'ask')
    await handOff('del-3', 'ask')
    await act(async () => {
      refuse(false)
      await pending
      await Promise.resolve()
    })

    expect(onSteer).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenCalledTimes(2)
    expect(onInterrupt).not.toHaveBeenCalled()
  })


  // An ambiguous steer failure (a timeout: it may have landed) is never sent again as a request.
  it('a steer that fails ambiguously is not resent', async () => {
    const { handOff, onInterrupt, onSteer, onSubmit } = await runningCall('steer', () => Promise.reject(new Error('timeout')))
    await handOff('del-2', 'ask')
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onSteer).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onInterrupt).not.toHaveBeenCalled()
  })
})

describe('Live voice: each queued request is its own owner admission', () => {
  beforeEach(() => {
    transport.handlers.length = 0
    transport.speak.length = 0
    transport.notes.length = 0
  })
  afterEach(cleanup)

  /** A call in a fake chat: the owner's turn starts by admission (what `turnAdmissionId` and
   *  `turnAnchorId` record live), real reply windows and collection. */
  async function admissionChat({
    busyInputMode = 'queue' as 'queue' | 'steer',
    held = [] as string[],
    numbered = false,
    onSteer = undefined as undefined | ((text: string, mode?: 'interrupt' | 'steer') => Promise<boolean>),
    refuse = [] as string[],
    untracked = [] as string[]
  } = {}) {
    const continuesTurn = (message: ChatMessage) => message.voiceAside === true
    // The running turn's commentary: what the newest message says.
    const commentary = (message: ChatMessage | undefined) => (message?.parts[0] as undefined | { text: string })?.text
    const chat = { messages: [] as ChatMessage[], spoken: null as null | string, starts: [] as TurnStart[] }
    const onInterrupt = vi.fn()
    // The chat's `prompt.cancel`; a chat switch gives the hook another one.
    const cancels = { current: vi.fn<(admissionId: string) => Promise<unknown> | void>() }
    const cancelAdmission = cancels.current
    // Each admission's receipt status (`prompt.receipt`); queued unless set.
    const receipts = new Map<string, string>()
    // A receipt read can be held in flight (`receiptGate.hold()`) until `receiptGate.open()`.
    const receiptGate = {
      held: null as null | Promise<void>,
      hold: () => void (receiptGate.held = new Promise<void>(resolve => (receiptGate.open = resolve))),
      open: () => {}
    }

    const admissionStatus = vi.fn(async (admission: string) => {
      const asked = receipts.get(admission) ?? 'queued'
      await receiptGate.held

      return asked
    })
    // Acks held back (`held`) until `ack(name)`.
    const acks = new Map<string, () => void>()

    // Each spoken request is admitted as `adm-<request's first word>`, or refused.
    const onSubmit = vi.fn((text: string, _context?: string): LiveAdmission | Promise<LiveAdmission> => {
      const name = text.split(' ')[0].toLowerCase()
      const admitted: LiveAdmission = refuse.includes(name)
        ? false
        : { admissionId: untracked.includes(name) ? null : `adm-${name}${numbered ? `-${onSubmit.mock.calls.length}` : ''}` }

      return held.includes(name) ? new Promise(resolve => acks.set(name, () => resolve(admitted))) : admitted
    })

    const hook = renderHook(
      ({ busy }: { busy: boolean }) =>
        useVoiceLiveConversation({
          busy,
          admissionStatus,
          busyInputMode,
          cancelAdmission: cancels.current,
          consumePendingResponse: turn => {
            chat.spoken = inTurnWindow(chat.messages, turn).findLast(message => message.role === 'assistant')?.id ?? chat.spoken
          },
          enabled: true,
          mode: 'gemini-live',
          onInterrupt,
          onSteer,
          onSubmit,
          pendingResponse: turn => collectUnspokenTurnSpeech(inTurnWindow(chat.messages, turn), chat.spoken, continuesTurn),
          seedHistory: () => [],
          turnProgress: () => ({ commentary: commentary(chat.messages.at(-1)), stepsDone: 0, tool: null }),
          turnStarts: () => chat.starts
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    // The current call's handlers (a new call registers its own).
    const handlersNow = () => transport.handlers.at(-1)!
    const heard = [{ endMs: 1_000, speaker: 'user' as const, startMs: 0, text: 'Run the slow build' }]
    const push = (id: string, role: 'assistant' | 'user', text: string) =>
      chat.messages.push({ id, parts: [{ text, type: 'text' }], role } as ChatMessage)
    const wait = (ms: number) => act(() => void vi.advanceTimersByTime(ms))

    const say = (id: string, request: string, action: 'ask' | 'cancel' = 'ask') =>
      act(async () => {
        void handlersNow().onDelegation(id, heard, { action, request })
        await Promise.resolve()
        await Promise.resolve()
      })

    /** The owner starts `admission`'s turn: its prompt row, then the stamped start. */
    const start = (admission: string, row: string, text: string) => {
      push(row, 'user', text)
      chat.starts.push({ admissionId: admission, anchor: { id: row } })
      hook.rerender({ busy: true })
    }

    const idle = () => hook.rerender({ busy: false })
    const said = (id: string) => transport.speak.filter(([to]) => to === id).map(([, text]) => text).join(' ')
    const speaking = (on: boolean) => act(() => handlersNow().onSpeakingChange?.(on))

    const ack = (name: string) =>
      act(async () => {
        acks.get(name)?.()
        await Promise.resolve()
        await Promise.resolve()
      })

    return { ack, cancelAdmission, cancels, chat, handlersNow, hook, idle, receiptGate, receipts, onInterrupt, onSubmit, push, said, say, speaking, start, wait }
  }

  /** Voice A (`Run the slow build`) handed off and running. */
  async function runningA(options?: Parameters<typeof admissionChat>[0]) {
    const chat = await admissionChat(options)
    await chat.say('del-1', 'Run the slow build')
    chat.start('adm-run', 'u-a', 'Run the slow build')
    await chat.wait(500)

    return chat
  }

  beforeEach(() => {
    vi.useFakeTimers()
    transport.dropped = 0
    clearNotifications()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  // A answers after B queued (then a quiet gap, or B's turn at once), then B answers: each is said
  // under its own delegation, and A's speech is never dropped when B takes over.
  it.each(['a quiet gap', 'no gap'])('each queued turn is spoken under its own delegation (%s)', async gap => {
    const { idle, onInterrupt, onSubmit, push, said, say, start, wait } = await runningA()
    await say('del-2', 'And also run the linter')
    await wait(500)
    push('a-1', 'assistant', 'The build passed.')
    transport.dropped = 0

    if (gap === 'a quiet gap') {
      idle()
      await wait(3_000)
    }

    start('adm-and', 'u-b', 'And also run the linter')
    await wait(3_000)
    push('b-1', 'assistant', 'The linter is clean.')
    idle()
    await wait(5_000)

    expect(onInterrupt).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledTimes(2)
    expect(said('del-1')).toContain('The build passed.')
    expect(said('del-1')).not.toContain('linter')
    expect(said('del-2')).toContain('The linter is clean.')
    expect(said('del-2')).not.toContain('build passed')
    expect(transport.dropped).toBe(0)
  })

  // C queued after B's row showed, while A still holds the call (its answer waits for quiet).
  it('a request queued after a queued turn began is its own turn', async () => {
    const { idle, push, said, say, speaking, start, wait } = await runningA()
    await say('del-2', 'And also run the linter')
    push('a-1', 'assistant', 'The build passed.')
    speaking(true)
    start('adm-and', 'u-b', 'And also run the linter')
    await wait(500)
    await say('del-3', 'Then deploy it')
    speaking(false)
    await wait(3_000)
    push('b-1', 'assistant', 'The linter is clean.')
    start('adm-then', 'u-c', 'Then deploy it')
    await wait(3_000)
    push('c-1', 'assistant', 'Deployed.')
    idle()
    await wait(5_000)

    expect(said('del-1')).toContain('The build passed.')
    expect(said('del-2')).toContain('The linter is clean.')
    expect(said('del-2')).not.toContain('Deployed')
    expect(said('del-3')).toContain('Deployed.')
  })

  // A typed turn is another admission: B spoken while it runs waits for its own, and the typed
  // answer is never said under B.
  it('a request spoken during a typed turn waits for its own turn', async () => {
    const { idle, onInterrupt, push, said, say, start, wait } = await admissionChat()
    start('adm-typed', 'u-t', 'Summarise the log')
    await wait(500)
    await say('del-2', 'And also run the linter')
    push('t-1', 'assistant', 'The typed answer.')
    idle()
    await wait(3_000)
    start('adm-and', 'u-b', 'And also run the linter')
    await wait(1_000)
    push('b-1', 'assistant', 'The linter is clean.')
    idle()
    await wait(5_000)

    expect(onInterrupt).not.toHaveBeenCalled()
    expect(said('del-2')).toContain('The linter is clean.')
    expect(said('del-2')).not.toContain('typed answer')
  })

  // "Cancel that" with A running and B waiting: A stops as today, and B's admission is retired on
  // the owner (prompt.cancel), so B never answers.
  it('a spoken cancel retires the waiting admissions', async () => {
    const { cancelAdmission, idle, onInterrupt, push, said, say, start, wait } = await runningA()
    await say('del-2', 'And also run the linter')
    await say('del-3', 'Cancel that', 'cancel')

    expect(onInterrupt).toHaveBeenCalledTimes(1)
    expect(cancelAdmission).toHaveBeenCalledExactlyOnceWith('adm-and')

    // Even if the owner ran it anyway, nothing waits for it: it is never said in the call.
    idle()
    start('adm-and', 'u-b', 'And also run the linter')
    push('b-1', 'assistant', 'The linter is clean.')
    idle()
    await wait(5_000)

    expect(said('del-2')).toBe('')
  })

  // Cancelled before its ack came back, then the call moved to another chat: the late retirement
  // still goes to the chat it was submitted in.
  it('a late cancel retires the admission in its own chat', async () => {
    const { ack, cancelAdmission, cancels, hook, say } = await runningA({ held: ['and'] })
    await say('del-2', 'And also run the linter')
    await say('del-3', 'Cancel that', 'cancel')
    const elsewhere = vi.fn<(admissionId: string) => Promise<unknown> | void>()
    cancels.current = elsewhere
    hook.rerender({ busy: true })
    await ack('and')

    expect(cancelAdmission).toHaveBeenCalledExactlyOnceWith('adm-and')
    expect(elsewhere).not.toHaveBeenCalled()
  })

  // A cancel the owner did not take is said, with a retry: the request would otherwise still run.
  it('a failed cancel is reported with a retry', async () => {
    const { cancelAdmission, say } = await runningA()
    cancelAdmission.mockRejectedValueOnce(new Error('gateway unavailable'))
    await say('del-2', 'And also run the linter')
    await say('del-3', 'Cancel that', 'cancel')
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
      await Promise.resolve()
    })

    const failed = $notifications.get().find(notification => notification.action?.label === 'Retry')
    expect(failed).toBeDefined()
    act(() => failed?.action?.onClick())
    await act(async () => {
      await Promise.resolve()
    })

    expect(cancelAdmission).toHaveBeenCalledTimes(2)
    expect(cancelAdmission).toHaveBeenLastCalledWith('adm-and')
  })

  // Refused while a typed turn runs (no delegation holds the call): nothing waits, the call listens.
  it('a refused request spoken during a typed turn leaves the call listening', async () => {
    const { hook, say, start, wait } = await admissionChat({ refuse: ['and'] })
    start('adm-typed', 'u-t', 'Summarise the log')
    await wait(500)
    await say('del-2', 'And also run the linter')
    await wait(500)

    expect(hook.result.current.status).toBe('listening')
  })

  // A typed request queued between voice A and B is its own admission: its answer is neither A's
  // nor B's, and B still gets its own turn.
  it('a typed turn between two voice turns belongs to neither', async () => {
    const { idle, push, said, say, start, wait } = await runningA()
    await say('del-2', 'And also run the linter')
    push('a-1', 'assistant', 'The build passed.')
    start('adm-typed', 'u-t', 'Summarise the log')
    await wait(3_000)
    push('t-1', 'assistant', 'The typed answer.')
    start('adm-and', 'u-b', 'And also run the linter')
    await wait(1_000)
    push('b-1', 'assistant', 'The linter is clean.')
    idle()
    await wait(5_000)

    expect(said('del-1')).toContain('The build passed.')
    expect(said('del-1')).not.toContain('typed answer')
    expect(said('del-2')).toContain('The linter is clean.')
    expect(said('del-2')).not.toContain('typed answer')
  })

  // A queued request the owner refused holds no slot: the next one is answered under its own id.
  it('a refused queued request leaves its slot', async () => {
    const { idle, push, said, say, start, wait } = await runningA({ refuse: ['and'] })
    await say('del-2', 'And also run the linter')
    await say('del-3', 'Then deploy it')
    push('a-1', 'assistant', 'The build passed.')
    start('adm-then', 'u-c', 'Then deploy it')
    await wait(3_000)
    push('c-1', 'assistant', 'Deployed.')
    idle()
    await wait(5_000)

    expect(said('del-1')).toContain('The build passed.')
    expect(said('del-2')).toBe('')
    expect(said('del-3')).toContain('Deployed.')
  })

  // C spoken in the idle gap after A finished (its answer not yet said) with B waiting: nothing is
  // replaced. A's answer is still said, B and C each get their own turn.
  it('a request spoken in the idle gap keeps every waiting turn and unsaid answer', async () => {
    const { idle, onSubmit, push, said, say, speaking, start, wait } = await runningA()
    await say('del-2', 'And also run the linter')
    speaking(true)
    push('a-1', 'assistant', 'The build passed.')
    idle()
    await wait(2_000)
    transport.dropped = 0
    await say('del-3', 'Then deploy it')
    speaking(false)
    await wait(3_000)
    start('adm-and', 'u-b', 'And also run the linter')
    await wait(1_000)
    push('b-1', 'assistant', 'The linter is clean.')
    start('adm-then', 'u-c', 'Then deploy it')
    await wait(3_000)
    push('c-1', 'assistant', 'Deployed.')
    idle()
    await wait(5_000)

    expect(onSubmit).toHaveBeenCalledTimes(3)
    expect(transport.dropped).toBe(0)
    expect(said('del-1')).toContain('The build passed.')
    expect(said('del-2')).toContain('The linter is clean.')
    expect(said('del-2')).not.toContain('Deployed')
    expect(said('del-3')).toContain('Deployed.')
  })

  // Cancel with only a typed turn running and voice B waiting: B is retired, the typed turn (not
  // the voice's) is never interrupted.
  it('a spoken cancel never interrupts a typed turn', async () => {
    const { cancelAdmission, onInterrupt, say, start } = await admissionChat()
    start('adm-typed', 'u-t', 'Summarise the log')
    await say('del-2', 'And also run the linter')
    await say('del-3', 'Cancel that', 'cancel')

    expect(cancelAdmission).toHaveBeenCalledExactlyOnceWith('adm-and')
    expect(onInterrupt).not.toHaveBeenCalled()
  })

  // Gemini repeats B while a typed turn runs (no voice delegation holds the call): B is one request.
  it('a repeated hand-off of a waiting request is submitted once', async () => {
    const { onSubmit, say, start, wait } = await admissionChat()
    start('adm-typed', 'u-t', 'Summarise the log')
    await say('del-2', 'And also run the linter')
    await wait(1_000)
    await say('del-3', 'And also run the linter')

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  // A's ack arrives only after a typed turn answered: nothing is read for A before its own
  // admission is known and has started.
  it('nothing is read for a request before its admission is known', async () => {
    const chat = await admissionChat({ held: ['run'] })
    await chat.say('del-1', 'Run the slow build')
    chat.push('u-a', 'user', 'Run the slow build')
    chat.hook.rerender({ busy: true })
    await chat.say('del-2', 'And also run the linter')
    chat.start('adm-typed', 'u-t', 'Summarise the log')
    chat.push('t-1', 'assistant', 'The typed reply.')
    chat.idle()
    await chat.wait(4_000)
    await chat.ack('run')
    await chat.wait(4_000)

    expect(chat.said('del-1')).not.toContain('typed reply')
  })

  // The chat re-read from the transcript (new message ids) while A still holds the floor: A's
  // window cannot be found by id and never widens to the whole chat.
  it('a re-read transcript never widens a turn to the whole chat', async () => {
    const { chat, idle, push, said, say, speaking, start, wait } = await runningA()
    await say('del-2', 'And also run the linter')
    speaking(true)
    push('a-1', 'assistant', 'The build passed.')
    start('adm-typed', 'u-t', 'Summarise the log')
    push('t-1', 'assistant', 'The typed reply.')
    chat.messages = toChatMessages(
      chat.messages.map((message, index) => ({
        content: (message.parts[0] as { text: string }).text,
        id: index + 1,
        role: message.role
      })) as never
    )
    speaking(false)
    idle()
    await wait(4_000)

    expect(said('del-1')).not.toContain('typed reply')
  })

  // An ack naming no admission is a legacy gateway's: the reply is read and said as before, and a
  // spoken cancel still stops the turn.
  it('a request with no admission to follow keeps the legacy reply and cancel', async () => {
    const chat = await admissionChat({ untracked: ['run'] })
    await chat.say('del-1', 'Run the slow build')
    chat.push('u-a', 'user', 'Run the slow build')
    chat.hook.rerender({ busy: true })
    await chat.wait(500)
    chat.push('a-1', 'assistant', 'The build passed.')
    chat.idle()
    await chat.wait(4_000)

    expect(chat.said('del-1')).toContain('The build passed.')

    await chat.say('del-2', 'Run the slow build again')
    chat.hook.rerender({ busy: true })
    await chat.wait(500)
    await chat.say('del-3', 'Cancel that', 'cancel')

    expect(chat.onInterrupt).toHaveBeenCalledTimes(1)
  })

  // The running request's admission ended without starting (cancelled from the queue panel): the
  // call lets it go, and a waiting request still takes over when its own turn starts.
  it('a running request whose admission ended unstarted lets the call go', async () => {
    const chat = await admissionChat()
    await chat.say('del-1', 'Run the slow build')
    await chat.say('del-2', 'And also run the linter')
    chat.receipts.set('adm-run', 'terminal')
    await chat.wait(3_000)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    chat.start('adm-and', 'u-b', 'And also run the linter')
    await chat.wait(500)
    chat.push('b-1', 'assistant', 'The linter is clean.')
    chat.idle()
    await chat.wait(5_000)

    expect(chat.said('del-2')).toContain('The linter is clean.')
  })

  // A refused send (middleware, the session lock) has no turn of its own: it releases the call,
  // and neither a typed turn's answer nor a cancel ever lands on it.
  it('a refused send releases the call', async () => {
    const chat = await admissionChat({ refuse: ['run'] })
    await chat.say('del-1', 'Run the slow build')
    await chat.wait(500)

    expect(chat.hook.result.current.status).toBe('listening')

    chat.start('adm-typed', 'u-t', 'Summarise the log')
    chat.push('t-1', 'assistant', 'The typed reply.')
    chat.idle()
    await chat.wait(4_000)
    await chat.say('del-2', 'Cancel that', 'cancel')

    expect(chat.said('del-1')).toBe('')
    expect(chat.onInterrupt).not.toHaveBeenCalled()
  })

  // A late result of an ended call (its admission receipt, or its submit's refusal) answers after a
  // new call reused the request id (`recovered_1`): the new request keeps the call, and its own
  // answer is said.
  it.each(['receipt', 'refusal'] as const)('a late %s from an ended call never clears the new one', async late => {
    const chat = await admissionChat(late === 'refusal' ? { held: ['run'], refuse: ['run'] } : {})
    await chat.say('del-1', 'Run the slow build')

    if (late === 'receipt') {
      chat.receipts.set('adm-run', 'terminal')
      chat.receiptGate.hold()
      await chat.wait(3_000)
    }

    await act(async () => {
      await chat.hook.result.current.end()
    })
    await act(async () => {
      await chat.hook.result.current.start()
    })
    await chat.say('del-1', 'Rerun the slow build')
    await act(async () => {
      chat.receiptGate.open()
      await Promise.resolve()
      await Promise.resolve()
    })

    if (late === 'refusal') {
      await chat.ack('run')
    }

    chat.start('adm-rerun', 'u-r', 'Rerun the slow build')
    await chat.wait(500)
    chat.push('r-1', 'assistant', 'The rerun passed.')
    chat.idle()
    await chat.wait(5_000)

    expect(chat.said('del-1')).toContain('The rerun passed.')
  })

  // A spoken correction steered into A while A ran: A finishes (and lets the call go) before the
  // steer comes back refused. The correction is still sent as a fresh request, never lost.
  it('a correction refused after its turn finished is still sent', async () => {
    let refuse = (_accepted: boolean) => {}
    const steered = new Promise<boolean>(resolve => (refuse = resolve))
    const onSteer = vi.fn(() => steered)
    const { idle, onSubmit, push, say, wait } = await runningA({ busyInputMode: 'steer', onSteer })
    await say('del-2', 'And also run the linter')

    expect(onSteer).toHaveBeenCalledTimes(1)

    push('a-1', 'assistant', 'The build passed.')
    idle()
    await wait(6_000)
    await act(async () => {
      refuse(false)
      await steered
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onSubmit).toHaveBeenCalledTimes(2)
    expect(onSubmit).toHaveBeenLastCalledWith('And also run the linter', expect.any(String))
  })

  // A hang-up, or a cancel, between a hand-off and its deferred steer: the steer is never sent;
  // a hang-up while an aside is judged submits nothing either.
  it.each(['hang-up', 'cancel'] as const)('a %s before the deferred steer sends nothing', async stop => {
    const onSteer = vi.fn(async () => true)
    const { handlersNow, hook, onSubmit } = await runningA({ busyInputMode: 'steer', onSteer })
    await act(async () => {
      const handlers = handlersNow()
      void handlers.onDelegation('del-2', [], { action: 'ask', request: 'And run the linter' })
      await (stop === 'hang-up' ? hook.result.current.end() : handlers.onDelegation('del-3', [], { action: 'cancel' }))
    })

    expect(onSteer).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it.each(['hang-up', 'cancel'] as const)('a %s while an aside is judged submits nothing', async stop => {
    const { handlersNow, hook, onSubmit } = await runningA()
    await act(async () => {
      const handlers = handlersNow()
      void handlers.onDelegation('del-2', [], {
        action: 'aside',
        request: 'Actually please also run the linter and report those results'
      })
      await (stop === 'hang-up' ? hook.result.current.end() : handlers.onDelegation('del-3', [], { action: 'cancel' }))
    })

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  // The chat's own Stop/Esc while a steer is in flight: the run is halted, so the steer's refusal
  // never resubmits the correction as a fresh request.
  it('a chat Stop while a steer is pending never resubmits it', async () => {
    let refuse = (_accepted: boolean) => {}
    const steered = new Promise<boolean>(resolve => (refuse = resolve))
    const onSteer = vi.fn(() => steered)
    const { hook, onSubmit, say } = await runningA({ busyInputMode: 'steer', onSteer })
    await say('del-2', 'And also run the linter')

    expect(onSteer).toHaveBeenCalledTimes(1)

    act(() => hook.result.current.cancelPending())
    await act(async () => {
      refuse(false)
      await steered
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  // Two distinct requests in one Gemini functionCalls frame: a newer request is not a cancel, so
  // both are steered into the running turn.
  it('two requests in one hand-off frame are both steered', async () => {
    const onSteer = vi.fn(async (_text: string) => true)
    const { handlersNow } = await runningA({ busyInputMode: 'steer', onSteer })
    await act(async () => {
      const handlers = handlersNow()
      void handlers.onDelegation('del-2', [], { action: 'ask', request: 'Also check Linux builds' })
      void handlers.onDelegation('del-3', [], { action: 'ask', request: 'Also check Windows builds' })
    })

    expect(onSteer.mock.calls.map(([text]) => text)).toEqual(['Also check Linux builds', 'Also check Windows builds'])
  })

  // A finished typed reply is never the next voice request's "not heard yet" context, and a typed
  // turn's commentary never reaches the voice as a note while a voice answer holds the call.
  it('a finished typed reply is never the next voice request\'s context', async () => {
    const typed = await admissionChat()
    typed.start('adm-typed', 'u-t', 'Summarise the log')
    typed.push('t-1', 'assistant', 'The typed reply.')
    typed.idle()
    await typed.wait(2_000)
    await typed.say('del-1', 'Run the slow build')

    expect(typed.onSubmit.mock.calls[0][1]).not.toContain('The typed reply.')
  })

  it('a typed turn\'s commentary never reaches the voice while a voice answer holds the call', async () => {
    const { push, speaking, start, wait } = await runningA()
    speaking(true)
    push('a-1', 'assistant', 'The build passed.')
    start('adm-typed', 'u-t', 'Summarise the log')
    push('t-1', 'assistant', 'Typed only commentary.')
    await wait(3_000)

    expect(JSON.stringify(transport.notes)).not.toContain('Typed only commentary.')
  })

  // The recorded turn starts stay bounded: once no request needs them, settled starts are dropped
  // (a running request keeps its own start and the next one, its window's end).
  // Reply state belongs to one admission: a stopped answer (Desktop Stop) holds the call only until
  // the next voice request's turn starts; that one is promoted and spoken.
  it('a stopped answer gives the call to the next voice request once its turn starts', async () => {
    const { chat, hook, idle, push, said, say, start, wait } = await runningA()
    await say('del-2', 'And also run the linter')
    await wait(500)
    chat.messages.push({ id: 'a-1', interrupted: true, parts: [{ text: 'The build is', type: 'text' }], role: 'assistant' } as ChatMessage)
    idle()
    await wait(500)
    start('adm-and', 'u-b', 'And also run the linter')
    await wait(1_000)
    push('b-1', 'assistant', 'The linter is clean.')
    idle()
    await wait(5_000)

    expect(said('del-2')).toContain('The linter is clean.')
    expect(hook.result.current.status).toBe('listening')
  })

  // New user speech always makes a new request, whatever holds the call: the same words said
  // again after a Stop are sent again.
  it('the same request said again after a Stop is a new request', async () => {
    const { chat, handlersNow, idle, onSubmit, wait } = await runningA()
    chat.messages.push({ id: 'a-1', interrupted: true, parts: [{ text: 'Building', type: 'text' }], role: 'assistant' } as ChatMessage)
    idle()
    await wait(2_000)
    await act(async () => {
      const again = [{ endMs: 5_000, speaker: 'user' as const, startMs: 4_000, text: 'Run the slow build' }]
      void handlersNow().onDelegation('del-2', again, { action: 'ask', request: 'Run the slow build' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onSubmit).toHaveBeenCalledTimes(2)
  })

  // Gemini answers a tool call before it transcribes the words: the late transcript never makes
  // the same request again 1 s later a second submit. The same words said again while that request
  // still runs (no Stop) are, as on main, the running request: not submitted again.
  it('a late transcript belongs to the hand-off it came before', async () => {
    const { handlersNow, onSubmit, start, wait } = await admissionChat()
    const ask = (id: string, context: { endMs: number; speaker: 'assistant' | 'user'; startMs: number; text: string }[]) =>
      act(async () => {
        void handlersNow().onDelegation(id, context, { action: 'ask', request: 'Run the slow build' })
        await Promise.resolve()
        await Promise.resolve()
      })
    const late = { endMs: 1_000, speaker: 'user' as const, startMs: 0, text: 'Run the slow build' }
    await ask('del-1', [])
    start('adm-run', 'u-a', 'Run the slow build')
    await wait(1_000)
    await ask('del-2', [late])

    expect(onSubmit).toHaveBeenCalledTimes(1)

    const ack = { endMs: 2_000, speaker: 'assistant' as const, startMs: 1_500, text: 'On it.' }
    await ask('del-3', [late, ack, { endMs: 4_000, speaker: 'user', startMs: 3_000, text: 'Run the slow build' }])

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  // A new call starts with no reply state of the last one: the same request, handed off before its
  // transcript arrives, is not taken for the last call's.
  it("a call started again never takes a request for the last call's", async () => {
    const { handlersNow, hook, onSubmit, say } = await admissionChat()
    await say('del-1', 'Run the slow build')
    await act(async () => {
      await hook.result.current.end()
    })
    await act(async () => {
      await hook.result.current.start()
    })
    await act(async () => {
      void handlersNow().onDelegation('del-2', [], { action: 'ask', request: 'Run the slow build' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onSubmit).toHaveBeenCalledTimes(2)
  })

  it('settled turn starts are pruned', async () => {
    const { chat, idle, push, said, say, start, wait } = await runningA()
    push('a-1', 'assistant', 'The build passed.')

    for (const n of [1, 2, 3]) {
      start(`adm-typed-${n}`, `u-t${n}`, `Typed ${n}`)
      push(`t-${n}`, 'assistant', `Typed answer ${n}.`)
    }

    idle()
    await wait(5_000)

    expect(said('del-1')).toContain('The build passed.')
    expect(chat.starts.length).toBeLessThanOrEqual(1)

    await say('del-2', 'Then deploy it')
    start('adm-then', 'u-c', 'Then deploy it')
    push('c-1', 'assistant', 'Deployed.')
    idle()
    await wait(5_000)

    expect(said('del-2')).toContain('Deployed.')
    expect(chat.starts.map(entry => entry.admissionId)).toEqual(['adm-then'])
  })

  // The duplicate-request check is main's (`joinRunningTurn`): an engine-named request already
  // waiting, or the running request while a delegation holds the call, is the same request. The
  // only input this PR adds: a reply stopped from the chat stops holding the call when main's
  // stopped turn would have released it (its idle settle), though its delegation stays open here.
  describe('a repeated request, over a generated corpus of hand-off orderings', () => {
    type Step = 'dup' | 'end' | 'respeak' | 'stop' | 'stopRefused'

    interface Ordering {
      engine: 'gemini' | 'gpt-live'
      late: boolean
      mode: 'queue' | 'steer'
      steps: Step[]
    }

    type Fragment = { endMs: number; speaker: 'assistant' | 'user'; startMs: number; text: string }

    const REQUEST = 'Run the slow build'
    const STEPS: Step[] = ['dup', 'respeak', 'stop', 'stopRefused', 'end']

    /** A duplicate is Gemini's second copy of the hand-off just made (~1 s after it, a Stop may land
     *  between them): never of a hand-off from an earlier call or seconds before. */
    const dupAllowed = (prefix: Step[]) => {
      const before = prefix.at(-1)
      const hand = (step: Step | undefined) => step === undefined || step === 'respeak'

      return hand(before) || ((before === 'stop' || before === 'stopRefused') && hand(prefix.at(-2)))
    }

    /** Every ordering of up to three steps after the first hand-off, no step twice in a row. */
    const sequences = (length: number): Step[][] =>
      length === 0
        ? [[]]
        : sequences(length - 1).flatMap(prefix =>
            STEPS.filter(step => step !== prefix.at(-1) && (step !== 'dup' || dupAllowed(prefix))).map(step => [
              ...prefix,
              step
            ])
          )

    const corpus: Ordering[] = (['gemini', 'gpt-live'] as const).flatMap(engine =>
      [false, true].flatMap(late =>
        (['queue', 'steer'] as const).flatMap(mode =>
          [1, 2, 3].flatMap(length => sequences(length)).map(steps => ({ engine, late, mode, steps }))
        )
      )
    )

    const label = ({ engine, late, mode, steps }: Ordering) =>
      `${engine} ${mode}${late ? ' late-transcript' : ''}: handoff ${steps.join(' ')}`

    /** Plays one ordering; returns the requests sent (submits and steers) after each step, the
     *  first hand-off included. Each request sent starts its own owner turn at once. */
    async function play({ engine, late, mode, steps }: Ordering): Promise<number[]> {
      const onSteer = vi.fn(async (_text: string, _mode?: 'interrupt' | 'steer') => true)
      const chat = await admissionChat({ busyInputMode: mode, numbered: true, onSteer })
      const sent = () => chat.onSubmit.mock.calls.length + onSteer.mock.calls.length
      let clock = 0
      let context: Fragment[] = []
      let pendingLate: Fragment | null = null
      let n = 0
      const trace: number[] = []

      const words = (): Fragment => ({ endMs: (clock += 1_000), speaker: 'user', startMs: clock - 1_000, text: REQUEST })

      const arrive = () => {
        if (pendingLate) {
          context = [...context, pendingLate]
          pendingLate = null
        }
      }

      const handOff = async () => {
        const submits = chat.onSubmit.mock.calls.length
        n += 1
        await act(async () => {
          void chat
            .handlersNow()
            .onDelegation(`del-${n}`, [...context], engine === 'gemini' ? { action: 'ask', request: REQUEST } : undefined)
          await Promise.resolve()
          await Promise.resolve()
        })

        if (chat.onSubmit.mock.calls.length > submits) {
          const admitted = (await chat.onSubmit.mock.results.at(-1)?.value) as LiveAdmission

          if (admitted && admitted.admissionId) {
            chat.start(admitted.admissionId, `u-${n}`, REQUEST)
          }
        }
      }

      const interrupted = (id: string) =>
        chat.chat.messages.push({ id, interrupted: true, parts: [{ text: 'Building', type: 'text' }], role: 'assistant' } as ChatMessage)

      if (late) {
        pendingLate = words()
      } else {
        context = [words()]
      }

      await handOff()
      trace.push(sent())

      for (const [i, step] of steps.entries()) {
        if (step === 'dup') {
          await chat.wait(600)
          arrive()
          await handOff()
        } else if (step === 'respeak') {
          await chat.wait(3_000)
          arrive()
          context = [...context, { endMs: (clock += 500), speaker: 'assistant', startMs: clock - 500, text: 'On it.' }, words()]
          await handOff()
        } else if (step === 'end') {
          await chat.wait(500)
          await act(async () => {
            await chat.hook.result.current.end()
          })
          await act(async () => {
            await chat.hook.result.current.start()
          })
          context = []
          pendingLate = null
        } else {
          await chat.wait(300)
          interrupted(`stopped-${i}`)
          chat.idle()
          await chat.wait(step === 'stop' ? 200 : 300)

          if (step === 'stopRefused') {
            const restored = chat.chat.messages.find(message => message.id === `stopped-${i}`)!
            restored.interrupted = false
            chat.hook.rerender({ busy: true })
            await chat.wait(200)
          }
        }

        trace.push(sent())
      }

      cleanup()

      return trace
    }

    // Requests sent per ordering (final count, one digit each, corpus order), frozen from main's
    // hook (`git show origin/main:` copies) on the same corpus: VOICE_DEDUPE_RECORD=<file> writes them.
    const MAIN_SENT =
      '111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211121112111222212111211211222221121121132222322232232221112222211211211122222112112222211211121112111222212111211211222221121121132222322232232221112222211211211122222112112222211211110002111111111001100100222221121121121111211121121121111111100100211111111001001111100100110002111111111001100100222221121121121111211121121121111111100100211111111001001111100100'

    it(`sends what main sends on every ordering; after a Stop a repeat with no new speech never submits and the same words said again do (${corpus.length} orderings)`, async () => {
      const finals: number[] = []
      const failures: string[] = []

      for (const [index, ordering] of corpus.entries()) {
        const trace = await play(ordering)
        finals.push(trace.at(-1)!)

        if (process.env.VOICE_DEDUPE_RECORD) {
          continue
        }

        if (String(trace.at(-1)) !== MAIN_SENT[index]) {
          failures.push(`${label(ordering)}: sent ${trace.at(-1)}, main ${MAIN_SENT[index]}`)
        }

        // A Stop: per step, a duplicate (no new speech) of a request already sent adds nothing; the
        // same words said again after a confirmed Stop of the request that was sent add one (unless
        // a refused Stop since restored the running turn: then it is that turn's request again).
        let stoppedSinceSend = false

        for (const [i, step] of ordering.steps.includes('stop') ? ordering.steps.entries() : []) {
          const added = trace[i + 1] - trace[i]

          if (step === 'dup' && trace[i] > 0 && added !== 0) {
            failures.push(`${label(ordering)}: duplicate #${i + 1} submitted`)
          }

          if (step === 'respeak' && stoppedSinceSend && added !== 1) {
            failures.push(`${label(ordering)}: re-said after Stop, sent ${added}`)
          }

          stoppedSinceSend = added > 0 || step === 'stopRefused' ? false : stoppedSinceSend || step === 'stop'
        }
      }

      if (process.env.VOICE_DEDUPE_RECORD) {
        const { writeFileSync } = await import('node:fs')
        writeFileSync(process.env.VOICE_DEDUPE_RECORD, finals.join(''))

        return
      }

      expect(MAIN_SENT).toHaveLength(corpus.length)
      expect(failures).toEqual([])
    }, 600_000)

    // The four orderings earlier rounds of this check got wrong, as explicit rows.
    it.each([
      // Greptile 4998153521: Stop between Gemini's two identical hand-offs restarted the cancelled task.
      ['Stop between two identical hand-offs never restarts the task', ['stop', 'dup'], false, 1],
      // Review P2: Stop, then the same request genuinely said again, was swallowed.
      ['the same words said again after a Stop are sent', ['stop', 'respeak'], false, 2],
      // Review P2: Gemini's late transcript made one request submit twice.
      ["a late transcript never sends one request twice", ['dup'], true, 1],
      // Greptile 4999650322: a dropped duplicate made a later genuine repeat read as its missing words.
      ['a transcribed request, its duplicate, Stop, then the same words again: sent again', ['dup', 'stop', 'respeak'], false, 2]
    ] as [string, Step[], boolean, number][])('%s', async (_name, steps, late, expected) => {
      const trace = await play({ engine: 'gemini', late, mode: 'queue', steps })

      expect(trace.at(-1)).toBe(expected)
    })
  })
})
