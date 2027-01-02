import { act, cleanup, renderHook } from '@testing-library/react'
import type * as Nanostores from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { LiveEngineMode, VoiceLiveStatus } from '@/lib/voice-live'

import { useComposerVoice } from './use-composer-voice'

// "Hey Hermes" can fire with nobody there. The call it starts gets a quiet limit, so it ends by
// itself; a call started by hand (the button, the shortcut, "Call again") gets none (#159337).

interface CallProps {
  enabled: boolean
  onFatalError?: () => void
  onQuietEnd?: () => void
  onReconnect?: () => void
  quietLimitMs?: null | number
}

const mocks = vi.hoisted(() => ({
  chainedRenders: [] as CallProps[],
  // Dictation is on, and `dictationDone` ends it (the call a press started waits for that).
  dictating: false,
  dictationDone: () => {},
  idleConversation: () => ({
    end: async () => undefined,
    levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
    muted: false,
    start: async () => undefined,
    status: 'idle',
    stopTurn: () => {},
    toggleMute: () => {}
  }),
  liveRenders: [] as CallProps[],
  status: null as null | VoiceLiveStatus,
  // A wake detection the main composer has not taken yet.
  wakeRequested: false
}))

vi.mock('@nanostores/react', () => ({
  useStore: (store: unknown) => store
}))

vi.mock('nanostores', async () => {
  const actual = await vi.importActual<typeof Nanostores>('nanostores')
  const isStore = (dep: unknown) => typeof (dep as { listen?: unknown } | null)?.listen === 'function'

  return {
    ...actual,
    computed: (deps: unknown, fn: unknown) =>
      [deps].flat().every(isStore) ? actual.computed(deps as never, fn as never) : fn
  }
})

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      assistant: { thread: { readAloudFailed: '' } },
      notifications: { voice: { liveUnavailable: () => '', sayStopToEnd: () => '' } },
      settings: { config: { autosaveFailed: '' } }
    }
  })
}))

vi.mock('@/lib/tts-lease', () => ({
  CONVERSATION_LEASE: 'conversation',
  READ_ALOUD_LEASE: 'read-aloud',
  syncTtsLease: vi.fn(async () => undefined)
}))

vi.mock('@/lib/wake-indicator', () => ({
  clearWakeIndicator: vi.fn(),
  syncWakeIndicatorWithVoice: vi.fn(() => false)
}))

vi.mock('@/store/composer', () => ({
  $voiceConversationStartRequest: { get: () => null },
  isFreshDraftScope: () => false,
  takeVoiceConversationStart: () => {
    const requested = mocks.wakeRequested
    mocks.wakeRequested = false

    return requested
  }
}))

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

vi.mock('@/store/voice-live', () => ({
  $voiceLiveStatus: { get: () => mocks.status },
  engineStatusFor: (status: null | VoiceLiveStatus, mode: LiveEngineMode) => status?.engines[mode] ?? null,
  liveEngineToStart: (status: null | VoiceLiveStatus) => {
    const mode = status?.mode ?? 'chained'

    return mode !== 'chained' && status?.engines[mode]?.available ? mode : null
  },
  refreshVoiceLiveStatus: vi.fn(async () => mocks.status),
  selectedVoiceChatMode: (status: null | VoiceLiveStatus) => status?.mode ?? 'chained',
  voiceLiveStatusFor: () => mocks.status
}))

vi.mock('@/store/voice-prefs', () => ({
  $autoSpeakReplies: { get: () => false },
  $voiceStopPhrase: { get: () => null },
  setAutoSpeakReplies: vi.fn(async () => undefined)
}))

vi.mock('@/store/wake-word', () => ({
  cancelWakeUtteranceOffer: vi.fn(),
  pauseWakeWord: vi.fn(async () => undefined),
  peekWakeUtteranceOffer: vi.fn(() => null),
  resumeWakeAfterVoice: vi.fn(async () => undefined),
  takeWakeUtteranceOffer: vi.fn(() => null)
}))

vi.mock('../focus', () => ({
  onComposerDictationRequest: vi.fn(() => () => undefined),
  onComposerVoiceToggleRequest: vi.fn(() => () => undefined)
}))

vi.mock('../scope', () => ({
  useComposerScope: () => ({ $messages: { get: () => [] } }),
  useComposerSurfaceId: () => null
}))

vi.mock('./use-auto-speak-replies', () => ({ useAutoSpeakReplies: vi.fn() }))

vi.mock('./use-voice-conversation', () => ({
  useVoiceConversation: (props: CallProps) => {
    mocks.chainedRenders.push(props)

    return mocks.idleConversation()
  }
}))

vi.mock('./use-voice-live-conversation', () => ({
  useVoiceLiveConversation: (props: CallProps) => {
    mocks.liveRenders.push(props)

    return mocks.idleConversation()
  }
}))

vi.mock('./use-voice-recorder', () => ({
  useVoiceRecorder: () => ({
    cancel: vi.fn(),
    dictate: vi.fn(),
    finishDictation: () =>
      new Promise<void>(resolve => {
        mocks.dictationDone = () => {
          mocks.dictating = false
          resolve()
        }
      }),
    hasDictation: () => mocks.dictating,
    voiceActivityState: {
      elapsedSeconds: 0,
      levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
      status: 'idle'
    },
    voiceStatus: 'idle'
  })
}))

const ready = { available: true, model: 'm', reason: null, source: 'API key', voice: 'v' }

function statusFor(mode: 'chained' | LiveEngineMode): VoiceLiveStatus {
  return {
    available: true,
    engines: { 'grok-live': ready },
    greeting: false,
    mode,
    model: 'm',
    reason: null,
    selected: mode,
    voice: 'v'
  }
}

/** Mount the main composer; with `wake`, a wake detection is waiting for it. */
function renderVoice(mode: 'chained' | LiveEngineMode, wake: boolean) {
  mocks.status = statusFor(mode)
  mocks.wakeRequested = wake

  return renderHook(() =>
    useComposerVoice({
      busy: false,
      clearDraft: vi.fn(),
      disabled: false,
      focusInput: vi.fn(),
      insertText: vi.fn(),
      onSubmit: vi.fn(async () => true),
      onTranscribeAudio: vi.fn(async () => ''),
      sessionId: 'session-1',
      sessionKey: 'session-1',
      target: 'main'
    })
  )
}

const chained = () => mocks.chainedRenders.at(-1) as CallProps
const live = () => mocks.liveRenders.at(-1) as CallProps

describe('useComposerVoice wake-started call', () => {
  afterEach(() => {
    cleanup()
    mocks.chainedRenders.length = 0
    mocks.liveRenders.length = 0
    mocks.status = null
    mocks.wakeRequested = false
    mocks.dictating = false
  })

  it('gives a call the wake phrase started a 30 second quiet limit, and ends it when that is reached', () => {
    const hook = renderVoice('chained', true)

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(chained()).toMatchObject({ enabled: true, quietLimitMs: 30_000 })

    act(() => chained().onQuietEnd?.())

    expect(hook.result.current.voiceConversationActive).toBe(false)
  })

  it('gives a live call the wake phrase started the same limit', () => {
    const hook = renderVoice('grok-live', true)

    expect(live()).toMatchObject({ enabled: true, quietLimitMs: 30_000 })

    act(() => live().onQuietEnd?.())

    expect(hook.result.current.voiceConversationActive).toBe(false)
  })

  it('gives a call started by hand no limit', () => {
    const chainedHook = renderVoice('chained', false)

    act(() => chainedHook.result.current.startConversation())

    expect(chained()).toMatchObject({ enabled: true, quietLimitMs: null })

    cleanup()
    const liveHook = renderVoice('grok-live', false)

    act(() => liveHook.result.current.startConversation())

    expect(live()).toMatchObject({ enabled: true, quietLimitMs: null })
  })

  it('gives the call started by hand after a wake-started one no limit', () => {
    const hook = renderVoice('chained', true)

    act(() => chained().onQuietEnd?.())
    act(() => hook.result.current.startConversation())

    expect(chained()).toMatchObject({ enabled: true, quietLimitMs: null })
  })

  it('keeps a call started by hand limitless when the wake phrase fires while that start is waiting', async () => {
    const hook = renderVoice('chained', false)

    // A press while dictating: the call starts once dictation has ended.
    mocks.dictating = true
    act(() => hook.result.current.startConversation())
    expect(hook.result.current.voiceConversationActive).toBe(false)

    mocks.wakeRequested = true
    hook.rerender()
    await act(async () => {
      mocks.dictationDone()
    })

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(chained()).toMatchObject({ enabled: true, quietLimitMs: null })
  })

  it('gives "Call again" after a wake-started live call no limit', () => {
    const hook = renderVoice('grok-live', true)

    act(() => live().onFatalError?.())
    expect(hook.result.current.voiceConversationActive).toBe(false)
    act(() => live().onReconnect?.())

    expect(live()).toMatchObject({ enabled: true, quietLimitMs: null })
  })
})
