import { act, cleanup, renderHook } from '@testing-library/react'
import type * as Nanostores from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { LiveEngineMode, VoiceLiveStatus } from '@/lib/voice-live'

import { useComposerVoice } from './use-composer-voice'

interface LiveProps {
  enabled: boolean
  mode: LiveEngineMode
  onFatalError?: () => void
  onReconnect?: () => void
}

const mocks = vi.hoisted(() => ({
  idleConversation: () => ({
    end: async () => undefined,
    levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
    muted: false,
    start: async () => undefined,
    status: 'idle',
    stopTurn: () => {},
    toggleMute: () => {}
  }),
  liveRenders: [] as LiveProps[],
  status: null as null | VoiceLiveStatus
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
  takeVoiceConversationStart: vi.fn(() => false)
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
  cancelWakeUtteranceOffer: vi.fn(() => undefined),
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

vi.mock('./use-voice-conversation', () => ({ useVoiceConversation: mocks.idleConversation }))

// The live engine connects whenever it renders enabled; record each render's engine.
vi.mock('./use-voice-live-conversation', () => ({
  useVoiceLiveConversation: (props: LiveProps) => {
    mocks.liveRenders.push(props)

    return mocks.idleConversation()
  }
}))

vi.mock('./use-voice-recorder', () => ({
  useVoiceRecorder: () => ({
    cancel: vi.fn(),
    dictate: vi.fn(),
    hasDictation: () => false,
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
    engines: { 'elevenlabs-live': ready, 'grok-live': ready },
    greeting: false,
    mode,
    model: 'm',
    reason: null,
    selected: mode,
    voice: 'v'
  }
}

function renderVoice() {
  return renderHook(
    ({ disabled }: { disabled: boolean }) =>
      useComposerVoice({
        busy: false,
        clearDraft: vi.fn(),
        disabled,
        focusInput: vi.fn(),
        insertText: vi.fn(),
        onSubmit: vi.fn(async () => true),
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        sessionKey: 'session-1',
        target: 'tile:test'
      }),
    { initialProps: { disabled: false } }
  )
}

/** Start a grok call and let the service end it: the end notice keeps that render's "Call again". */
function endedCall() {
  mocks.status = statusFor('grok-live')
  const hook = renderVoice()

  act(() => hook.result.current.startConversation())
  act(() => mocks.liveRenders.at(-1)?.onFatalError?.())
  const oldNoticeCallAgain = mocks.liveRenders.at(-1)?.onReconnect

  return { hook, oldNoticeCallAgain }
}

/** Start engine A, let the call end, switch Settings to `next`, press "Call again". */
function callAgainAfterSwitch(next: 'chained' | LiveEngineMode) {
  mocks.status = statusFor('grok-live')
  const hook = renderVoice()

  act(() => hook.result.current.startConversation())
  expect(mocks.liveRenders.at(-1)).toMatchObject({ enabled: true, mode: 'grok-live' })

  act(() => mocks.liveRenders.at(-1)?.onFatalError?.())
  expect(hook.result.current.voiceConversationActive).toBe(false)

  mocks.status = statusFor(next)
  const afterEnd = mocks.liveRenders.length
  act(() => mocks.liveRenders.at(-1)?.onReconnect?.())

  return { hook, rendersSinceCallAgain: mocks.liveRenders.slice(afterEnd) }
}

describe('useComposerVoice "Call again"', () => {
  afterEach(() => {
    cleanup()
    mocks.liveRenders.length = 0
    mocks.status = null
  })

  it('starts the engine selected now, never the live call that just ended', () => {
    const { hook, rendersSinceCallAgain } = callAgainAfterSwitch('elevenlabs-live')

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(rendersSinceCallAgain.at(-1)).toMatchObject({ enabled: true, mode: 'elevenlabs-live' })
    expect(rendersSinceCallAgain.filter(props => props.enabled && props.mode === 'grok-live')).toEqual([])
  })

  it('starts speech-to-text voice chat when Settings switched to chained', () => {
    const { hook, rendersSinceCallAgain } = callAgainAfterSwitch('chained')

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(rendersSinceCallAgain.filter(props => props.enabled)).toEqual([])
  })

  it('an old end notice does nothing while a newer call is running', () => {
    const { hook, oldNoticeCallAgain } = endedCall()

    act(() => hook.result.current.startConversation())
    expect(mocks.liveRenders.at(-1)).toMatchObject({ enabled: true, mode: 'grok-live' })

    mocks.status = statusFor('elevenlabs-live')
    const duringCall = mocks.liveRenders.length
    act(() => oldNoticeCallAgain?.())

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(mocks.liveRenders.slice(duringCall).filter(props => props.mode !== 'grok-live')).toEqual([])
  })

  it('does not start a call on a composer that is disabled now', () => {
    const { hook, oldNoticeCallAgain } = endedCall()

    hook.rerender({ disabled: true })
    act(() => oldNoticeCallAgain?.())

    expect(hook.result.current.voiceConversationActive).toBe(false)
  })
})
