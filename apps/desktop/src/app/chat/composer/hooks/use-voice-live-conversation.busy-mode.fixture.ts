import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import type { VoiceLiveHandlers } from '@/lib/voice-live'
import { clearNotifications } from '@/store/notifications'

import type { LiveAdmission, LiveUndelivered, TurnStart } from './live-voice-admissions'

// Shared harness of the busy-mode hook tests (#142410): a fake Gemini Live transport and a fake
// chat whose owner turns start by admission. Each test file mocks the transport with
//   vi.mock('@/lib/gemini-live', async () => (await import('./use-voice-live-conversation.busy-mode.fixture')).geminiLiveMock())
// so the hook and its chat helpers are imported lazily here: a static import would load the mocked
// module while its factory still waits on this one.

export const transport = {
  dropped: 0,
  handlers: [] as VoiceLiveHandlers[],
  // What reached the voice as notes (`think`): progress and finished notes.
  notes: [] as [null | string, string][],
  speak: [] as [null | string, string][]
}

export const geminiLiveMock = () => ({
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
})

/** GPT-Live's transport, with its real reading queue (voice-live-commentary.ts): what reached the
 *  voice, in order, and `voice()` for the voice producing output (it started the reading). A test
 *  file mocks it with
 *    vi.mock('@/lib/voice-live', async importOriginal => (await import('./use-voice-live-conversation.busy-mode.fixture')).voiceLiveMock(importOriginal))
 */
export const gptLive = {
  sent: [] as [null | string, string][],
  voice: () => {}
}

export const voiceLiveMock = async (importOriginal: () => Promise<unknown>) => {
  const actual = (await importOriginal()) as Record<string, unknown>
  const { LiveCommentaryQueue } = await import('@/lib/voice-live-commentary')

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
      think = vi.fn((id: null | string, text: string) => transport.notes.push([id, text]))
      wrapUp = vi.fn()
      contextWindow = () => []
      private readonly commentary: InstanceType<typeof LiveCommentaryQueue>

      constructor(handlers: VoiceLiveHandlers) {
        transport.handlers.push(handlers)
        this.commentary = new LiveCommentaryQueue(
          (id, text) => gptLive.sent.push([id, text]),
          () => false,
          (ids, id, text) => handlers.onSpeechUnheard?.(ids, id, text),
          ids => handlers.onSpeechHeard?.(ids)
        )
        gptLive.voice = () => this.commentary.voiceHeard()
      }

      speak = (id: null | string, text: string) => {
        transport.speak.push([id, text])

        return this.commentary.say(id, text)
      }

      dropQueuedSpeech = (ids?: readonly number[]) => (ids ? this.commentary.drop(ids) : this.commentary.clear())

      async start(): Promise<void> {}
    }
  }
}

/** Per-test reset of the transport, unmounting each hook. */
export function useTransportReset() {
  beforeEach(() => {
    transport.handlers.length = 0
    transport.speak.length = 0
    transport.notes.length = 0
    gptLive.sent.length = 0
  })
  afterEach(cleanup)
}

/** The admission-chat suites' setup: the transport reset, fake timers and no notifications. */
export function useAdmissionChatSetup() {
  useTransportReset()
  beforeEach(() => {
    vi.useFakeTimers()
    transport.dropped = 0
    clearNotifications()
  })
  afterEach(() => {
    vi.useRealTimers()
  })
}

/** A call in a fake chat: the owner's turn starts by admission (what `turnAdmissionId` and
 *  `turnAnchorId` record live), real reply windows and collection. */
export async function admissionChat({
  busyInputMode = 'queue' as 'interrupt' | 'queue' | 'steer',
  held = [] as string[],
  offline = false,
  mode = 'gemini-live' as 'gemini-live' | 'gpt-live',
  numbered = false,
  onSteer = undefined as undefined | ((text: string, mode?: 'interrupt' | 'steer') => Promise<boolean>),
  refuse = [] as string[],
  untracked = [] as string[]
} = {}) {
  const { collectUnspokenTurnSpeech } = await import('@/lib/chat-messages')
  const { inTurnWindow } = await import('./live-voice-admissions')
  const { useVoiceLiveConversation } = await import('./use-voice-live-conversation')
  const continuesTurn = (message: ChatMessage) => message.voiceAside === true
  // The running turn's commentary: what the newest message says.
  const commentary = (message: ChatMessage | undefined) => (message?.parts[0] as undefined | { text: string })?.text
  const chat = { messages: [] as ChatMessage[], spoken: null as null | string, starts: [] as TurnStart[] }
  const onInterrupt = vi.fn()
  const link = { offline }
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
  const onSubmit = vi.fn((text: string, _context?: string): LiveAdmission | LiveUndelivered | Promise<LiveAdmission> => {
    if (link.offline) {
      return { undelivered: 'offline' }
    }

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
        chatOffline: () => link.offline,
        consumePendingResponse: turn => {
          chat.spoken = inTurnWindow(chat.messages, turn).findLast(message => message.role === 'assistant')?.id ?? chat.spoken
        },
        enabled: true,
        mode,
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

  return { ack, cancelAdmission, cancels, chat, handlersNow, hook, idle, link, receiptGate, receipts, onInterrupt, onSubmit, push, said, say, speaking, start, wait }
}
