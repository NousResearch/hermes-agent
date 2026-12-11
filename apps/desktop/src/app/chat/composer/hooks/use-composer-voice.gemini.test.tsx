// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type * as Nanostores from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { PrimedLiveAudio } from '@/lib/live-audio/unlock'
import { syncTtsLease } from '@/lib/tts-lease'
import type { VoiceChatMode, VoiceLiveEngineStatus, VoiceLiveStatus } from '@/lib/voice-live'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $voiceLiveStatus } from '@/store/voice-live'

import { onComposerVoiceToggleRequest } from '../focus'

import { useComposerVoice } from './use-composer-voice'

interface EngineOptions {
  enabled: boolean
  engine?: string
  owner?: { connectionId: null | string; profile: null | string }
  seedHistory?: () => unknown
  takePrimedAudio?: () => null | PrimedLiveAudio
}

// One ordered log of every side effect the click path may produce, so the
// tests can assert what ran before the click handler returned.
const mocks = vi.hoisted(() => ({
  calls: [] as string[],
  chainedOptions: [] as Array<{ enabled: boolean }>,
  enabledSeenAtPrime: [] as Array<boolean | undefined>,
  liveOptions: [] as Array<{
    enabled: boolean
    engine?: string
    owner?: { connectionId: null | string; profile: null | string }
    seedHistory?: () => unknown
    takePrimedAudio?: () => unknown
  }>,
  liveResult: {
    end: vi.fn(async () => undefined),
    interrupt: vi.fn(),
    needsResume: true,
    resume: vi.fn(),
    start: vi.fn(),
    status: 'idle'
  },
  isTouch: vi.fn(() => false),
  liveAudioSupport: vi.fn(),
  primeLiveAudio: vi.fn(),
  resumeWakeAfterVoice: vi.fn(async () => undefined),
  scopedStatus: vi.fn((_owner: unknown) => ({
    status: null as null | VoiceLiveStatus
  })),
  scope: {} as { connectionId?: string; profile?: string },
  reserveVoiceHandoff: vi.fn(),
  wake: { listening: false, pending: false },
  wakeStartPending: false,
  wakeRequest: vi.fn()
}))

vi.mock('@nanostores/react', () => ({
  useStore: (store: { get?: () => unknown } | unknown) =>
    typeof (store as { get?: unknown })?.get === 'function' ? (store as { get: () => unknown }).get() : store
}))

vi.mock('nanostores', async () => {
  const actual = await vi.importActual<typeof Nanostores>('nanostores')

  const isStore = (dep: unknown) => typeof (dep as { listen?: unknown } | null)?.listen === 'function'

  // The stores mocked below are plain values, which a real `computed` cannot listen to: those
  // derive to their function. Real stores loaded along the way keep the real `computed`.
  return {
    ...actual,
    computed: (deps: unknown, fn: unknown) =>
      [deps].flat().every(isStore) ? actual.computed(deps as never, fn as never) : fn
  }
})

vi.mock('@/i18n', () => {
  // Stable across renders, like the real provider's value: activation callbacks depend on it.
  const t = {
    assistant: { thread: { readAloudFailed: '' } },
    notifications: {
      voice: { liveUnavailable: (reason: string) => `gpt-unavailable:${reason}`, sayStopToEnd: () => '' }
    },
    settings: { config: { autosaveFailed: '' } },
    voiceLive: {
      engineGeminiNeedsKey: 'gemini-needs-key',
      engineGeminiShort: 'Gemini Live',
      insecureContext: 'insecure-context-copy',
      noAudioContext: 'no-audio-context-copy',
      noMediaDevices: 'no-media-devices-copy',
      wakePauseFailed: 'wake-pause-failed-copy'
    }
  }

  return { useI18n: () => ({ t }) }
})

vi.mock('@/app/settings/use-scoped-voice-live-status', () => ({
  useScopedVoiceLiveStatus: (owner: unknown) => mocks.scopedStatus(owner)
}))

// The owner-keyed source is the only one Start may read; it answers for whichever owner the hook asks.
vi.mock('@/store/connections', async () => {
  const { atom: makeAtom } = await import('nanostores')

  return { $activeConnectionId: makeAtom<null | string>('conn-a') }
})

vi.mock('@/store/profile', async () => {
  const { atom: makeAtom } = await import('nanostores')

  return { $activeGatewayProfile: makeAtom('venture') }
})

vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))

// The composer imports these two modules directly (not the facade) so the
// capture worklet asset never loads; the mocks target the same ids.
vi.mock('@/lib/live-audio/secure-context', () => ({
  isTouchAudioDevice: mocks.isTouch,
  liveAudioSupport: mocks.liveAudioSupport
}))
vi.mock('@/lib/live-audio/unlock', () => ({ primeLiveAudio: mocks.primeLiveAudio }))

vi.mock('@/lib/spoken-reply', () => ({
  adoptSpokenReplySession: vi.fn(),
  assistantTurnKey: vi.fn(() => 'turn'),
  markAssistantIdSpoken: vi.fn(),
  resolveSpokenReply: vi.fn(() => null)
}))

vi.mock('@/lib/tts-lease', () => ({
  CONVERSATION_LEASE: 'conversation',
  READ_ALOUD_LEASE: 'read-aloud',
  syncTtsLease: vi.fn(async () => undefined)
}))

vi.mock('@/lib/voice-live', () => ({
  liveEngineStatus: (status: null | VoiceLiveStatus, engine: string) =>
    status?.engines[engine as keyof VoiceLiveStatus['engines']] ?? null,
  toLiveHistory: vi.fn(() => [])
}))

vi.mock('@/lib/wake-indicator', () => ({
  clearWakeIndicator: vi.fn(),
  syncWakeIndicatorWithVoice: vi.fn(() => false)
}))

vi.mock('@/store/composer', () => ({
  $voiceConversationStartRequest: { get: () => null },
  // One-shot like the real store: a wake request is consumed once, not on every later render.
  takeVoiceConversationStart: vi.fn(() => {
    const pending = mocks.wakeStartPending

    mocks.wakeStartPending = false

    return pending
  })
}))

vi.mock('@/store/composer-input-history', () => ({ resetBrowseState: vi.fn() }))

vi.mock('@/store/gateway', () => ({
  $gateway: { get: () => ({ request: mocks.wakeRequest }) }
}))

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

// The mode selector is the only logic the hook takes from this module.
vi.mock('@/store/voice-live', async () => {
  const { atom: makeAtom } = await import('nanostores')

  return {
    $voiceLiveStatus: makeAtom(null),
    refreshVoiceLiveStatus: vi.fn(async () => null),
    selectedVoiceChatMode: (status: null | { mode: string }) => status?.mode ?? 'chained'
  }
})

vi.mock('@/store/voice-prefs', () => ({
  $autoSpeakReplies: { get: () => false },
  $voiceStopPhrase: { get: () => null },
  setAutoSpeakReplies: vi.fn(async () => undefined)
}))

vi.mock('@/store/wake-word', () => ({
  $wakeWord: { get: () => mocks.wake },
  resumeWakeAfterVoice: mocks.resumeWakeAfterVoice,
  reserveVoiceHandoff: mocks.reserveVoiceHandoff
}))

vi.mock('../floating-target', () => ({ pinFloatingComposerCapture: vi.fn(() => undefined) }))

vi.mock('../focus', () => ({
  onComposerDictationRequest: vi.fn(() => () => undefined),
  onComposerVoiceToggleRequest: vi.fn(() => () => undefined)
}))

vi.mock('../scope', () => ({
  useComposerScope: () => ({ $messages: { get: () => [] }, ...mocks.scope }),
  useComposerSurfaceId: () => null
}))

vi.mock('./use-auto-speak-replies', () => ({ useAutoSpeakReplies: vi.fn() }))

vi.mock('./use-voice-conversation', () => ({
  useVoiceConversation: (options: { enabled: boolean }) => {
    mocks.chainedOptions.push(options)

    return {
      end: vi.fn(async () => undefined),
      levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
      muted: false,
      start: vi.fn(async () => undefined),
      status: 'idle',
      stopTurn: vi.fn(),
      toggleMute: vi.fn()
    }
  }
}))

vi.mock('./use-voice-live-conversation', () => ({
  useVoiceLiveConversation: (options: EngineOptions) => {
    mocks.liveOptions.push(options)

    return mocks.liveResult
  }
}))

vi.mock('./use-voice-recorder', () => ({
  useVoiceRecorder: () => ({
    dictate: vi.fn(),
    voiceActivityState: {
      elapsedSeconds: 0,
      levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
      status: 'idle'
    },
    voiceStatus: 'idle'
  })
}))

type Voice = ReturnType<typeof useComposerVoice>

let voice: Voice

/** A click handler, because that is the only place iOS grants the audio unlock. */
function Harness() {
  voice = useComposerVoice({
    busy: false,
    clearDraft: vi.fn(),
    disabled: false,
    focusInput: vi.fn(),
    insertText: vi.fn(),
    maxRecordingSeconds: 60,
    onSubmit: vi.fn(async () => true),
    onTranscribeAudio: vi.fn(async () => ''),
    sessionId: 'session-1',
    sessionKey: 'session-1',
    target: 'main'
  })

  return (
    <button
      onClick={() => {
        voice.startConversation()
        mocks.calls.push('click:returned')
      }}
      type="button"
    >
      start
    </button>
  )
}

const engine = (available: boolean, reason: null | string = null): VoiceLiveEngineStatus => ({
  available,
  model: 'model',
  reason,
  voice: 'voice'
})

function setStatus(mode: VoiceChatMode, engines: VoiceLiveStatus['engines']) {
  $voiceLiveStatus.set({ available: false, engines, model: '', mode, reason: null, voice: '' })
}

function primedHandle() {
  const handle = { cancel: vi.fn(), claim: vi.fn(() => true), release: vi.fn() }

  mocks.primeLiveAudio.mockImplementation(() => {
    mocks.calls.push('primeLiveAudio')
    mocks.enabledSeenAtPrime.push(mocks.liveOptions.at(-1)?.enabled)

    return handle
  })

  return handle
}

const click = () => fireEvent.click(screen.getByRole('button'))
const end = () => act(() => voice.endConversation())
// The `composer.voice` hotkey handler the composer last subscribed (`../focus` is mocked).
const hotkeyToggle = () => vi.mocked(onComposerVoiceToggleRequest).mock.calls.at(-1)![0]
const clickCalls = () => mocks.calls.slice(0, mocks.calls.indexOf('click:returned') + 1)

beforeEach(() => {
  mocks.calls.length = 0
  mocks.chainedOptions.length = 0
  mocks.enabledSeenAtPrime.length = 0
  mocks.liveOptions.length = 0
  mocks.wake.listening = false
  mocks.wake.pending = false
  mocks.scope = {}
  mocks.scopedStatus.mockImplementation(() => ({ status: $voiceLiveStatus.get() }))
  mocks.wakeStartPending = false
  mocks.isTouch.mockReturnValue(false)
  mocks.primeLiveAudio.mockReset()
  mocks.liveAudioSupport.mockImplementation(() => {
    mocks.calls.push('liveAudioSupport')

    return { ok: true }
  })
  mocks.wakeRequest.mockImplementation((method: string) => {
    mocks.calls.push(method)

    return Promise.resolve({ paused: true })
  })
  $voiceLiveStatus.set(null)
  $activeGatewayProfile.set('venture')
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  mocks.liveResult.needsResume = true
})

describe('useComposerVoice with Gemini Live', () => {
  it('checks support, then unlocks audio, all before the click handler returns and before any state change', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    primedHandle()
    render(<Harness />)

    click()

    expect(clickCalls()).toEqual(['liveAudioSupport', 'primeLiveAudio', 'click:returned'])
    // The conversation was still off when the unlock ran: no state change precedes it.
    expect(mocks.enabledSeenAtPrime).toEqual([false])
    expect(voice.voiceConversationActive).toBe(true)
    expect(mocks.liveOptions.at(-1)).toMatchObject({ enabled: true, engine: 'gemini-live' })
    expect(mocks.chainedOptions.at(-1)?.enabled).toBe(false)
  })

  it('hands the unlock to the live hook exactly once and skips the TTS lease', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })

    const handle = primedHandle()

    render(<Harness />)
    click()

    const take = mocks.liveOptions.at(-1)?.takePrimedAudio

    expect(take?.()).toBe(handle)
    expect(take?.()).toBeNull()
    expect(syncTtsLease).not.toHaveBeenCalledWith('conversation', true)
  })

  it('without the wake word listening, opens the microphone immediately (no barrier)', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    primedHandle()
    render(<Harness />)

    click()

    expect(mocks.primeLiveAudio).toHaveBeenCalledWith({ micReleased: null })
    expect(clickCalls()).not.toContain('wake.pause')
  })

  it('when the wake word is listening, pauses it in the click and primes with its barrier as micReleased', async () => {
    let releaseMic: () => void = () => undefined

    mocks.wake.listening = true
    mocks.wakeRequest.mockImplementation((method: string) => {
      mocks.calls.push(method)

      return new Promise<{ paused: boolean }>(resolve => {
        releaseMic = () => resolve({ paused: true })
      })
    })
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    primedHandle()
    render(<Harness />)

    click()

    expect(clickCalls()).toEqual(['liveAudioSupport', 'wake.pause', 'primeLiveAudio', 'click:returned'])

    const micReleased = (mocks.primeLiveAudio.mock.calls[0][0] as { micReleased: Promise<void> }).micReleased

    expect(micReleased).toBeInstanceOf(Promise)

    let released = false

    void micReleased.then(() => {
      released = true
    })

    await Promise.resolve()
    expect(released).toBe(false)

    releaseMic()
    await micReleased
    expect(released).toBe(true)
    // The commit effect asks for the pause again; it must join the click's, not issue a second one.
    expect(mocks.wakeRequest).toHaveBeenCalledTimes(1)
  })

  it('an unsupported browser raises an error notice and never activates, primes or pauses the wake word', () => {
    mocks.wake.listening = true
    mocks.liveAudioSupport.mockImplementation(() => {
      mocks.calls.push('liveAudioSupport')

      return { ok: false, reason: 'insecure-context' }
    })
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    render(<Harness />)

    click()

    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error', message: 'insecure-context-copy' }))
    expect(mocks.calls).toEqual(['liveAudioSupport', 'click:returned'])
    expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
    expect(voice.voiceConversationActive).toBe(false)
    expect(mocks.liveOptions.every(options => !options.enabled)).toBe(true)
    expect(mocks.chainedOptions.every(options => !options.enabled)).toBe(true)
  })

  it('names each unsupported reason separately, and never blames HTTPS for a missing microphone API on a secure page', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    render(<Harness />)

    mocks.liveAudioSupport.mockReturnValue({ ok: false, reason: 'no-audio-context' })
    click()
    expect(notify).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'error', message: 'no-audio-context-copy' }))

    mocks.liveAudioSupport.mockReturnValue({ ok: false, reason: 'no-media-devices' })
    click()
    expect(notify).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'error', message: 'no-media-devices-copy' }))
    expect(voice.voiceConversationActive).toBe(false)
  })

  it('a prime that throws reports the error, re-arms the wake word and does not activate', () => {
    const failure = new Error('NotAllowedError')

    mocks.wake.listening = true
    mocks.primeLiveAudio.mockImplementation(() => {
      throw failure
    })
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    render(<Harness />)

    click()

    expect(notifyError).toHaveBeenCalledWith(failure, 'Gemini Live')
    expect(mocks.resumeWakeAfterVoice).toHaveBeenCalledTimes(1)
    expect(voice.voiceConversationActive).toBe(false)
  })

  it('ending before the transport claims the unlock cancels the primed handle', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })

    const handle = primedHandle()

    render(<Harness />)
    click()

    end()

    expect(handle.cancel).toHaveBeenCalledTimes(1)
    expect(voice.voiceConversationActive).toBe(false)
    expect(mocks.liveOptions.at(-1)?.takePrimedAudio?.()).toBeNull()
  })

  it('the hotkey Off cancels an unclaimed unlock before the handler returns', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })

    const handle = primedHandle()

    render(<Harness />)
    click()

    expect(voice.voiceConversationActive).toBe(true)

    act(() => {
      hotkeyToggle()('main')
      // Inside the handler, not on the effect flush after it: the microphone prompt must close now.
      expect(handle.cancel).toHaveBeenCalledTimes(1)
    })

    expect(handle.cancel).toHaveBeenCalledTimes(1)
    expect(voice.voiceConversationActive).toBe(false)
    expect(mocks.liveResult.end).toHaveBeenCalled()
    expect(mocks.liveOptions.at(-1)?.takePrimedAudio?.()).toBeNull()
  })

  it('ending after the transport claimed the unlock leaves it to the transport', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })

    const handle = primedHandle()

    render(<Harness />)
    click()
    mocks.liveOptions.at(-1)?.takePrimedAudio?.()

    end()

    expect(handle.cancel).not.toHaveBeenCalled()
  })

  it('a second click abandons the first click unlock instead of leaking its microphone', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })

    const first = primedHandle()

    render(<Harness />)
    click()

    const second = primedHandle()

    click()

    expect(first.cancel).toHaveBeenCalledTimes(1)
    expect(second.cancel).not.toHaveBeenCalled()
    expect(mocks.liveOptions.at(-1)?.takePrimedAudio?.()).toBe(second)
  })

  it('passes the live hook resume state and actions through, and gives the chained engine none', () => {
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    primedHandle()
    render(<Harness />)

    expect(voice.conversation).toMatchObject({ interrupt: undefined, needsResume: false, resume: undefined })

    click()

    expect(voice.conversation.needsResume).toBe(true)
    expect(voice.conversation.resume).toBe(mocks.liveResult.resume)
    expect(voice.conversation.interrupt).toBe(mocks.liveResult.interrupt)
  })

  it('an unavailable Gemini engine warns with its reason and starts the chained engine without unlocking audio', () => {
    setStatus('gemini-live', { 'gemini-live': engine(false, 'no Gemini key') })
    render(<Harness />)

    click()

    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'voice-live-unavailable', kind: 'warning', message: 'Gemini Live: no Gemini key' })
    )
    expect(mocks.liveAudioSupport).not.toHaveBeenCalled()
    expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
    expect(voice.voiceConversationActive).toBe(true)
    expect(mocks.chainedOptions.at(-1)?.enabled).toBe(true)
    expect(mocks.liveOptions.at(-1)?.enabled).toBe(false)
    expect(voice.conversation.needsResume).toBe(false)
    expect(syncTtsLease).toHaveBeenCalledWith('conversation', true)
  })

  it('a Gemini engine without a reason points at the missing key', () => {
    setStatus('gemini-live', { 'gemini-live': engine(false) })
    render(<Harness />)

    click()

    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'warning', message: 'gemini-needs-key' }))
    expect(mocks.chainedOptions.at(-1)?.enabled).toBe(true)
  })
})

describe('useComposerVoice with the other engines', () => {
  it('GPT-Live is not unlocked in the click: it runs its own WebRTC mic path', () => {
    setStatus('gpt-live', { 'gpt-live': engine(true) })
    render(<Harness />)

    click()

    expect(mocks.liveAudioSupport).not.toHaveBeenCalled()
    expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
    expect(mocks.liveOptions.at(-1)).toMatchObject({ enabled: true, engine: 'gpt-live' })
    expect(syncTtsLease).not.toHaveBeenCalledWith('conversation', true)
  })

  it('an unavailable GPT-Live engine keeps its own fallback notice', () => {
    setStatus('gpt-live', { 'gpt-live': engine(false, 'no OpenAI key') })
    render(<Harness />)

    click()

    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'warning', message: 'gpt-unavailable:no OpenAI key' })
    )
    expect(mocks.chainedOptions.at(-1)?.enabled).toBe(true)
  })

  it('chained mode never touches the live-audio unlock', () => {
    setStatus('chained', { 'gemini-live': engine(true) })
    render(<Harness />)

    click()

    expect(mocks.liveAudioSupport).not.toHaveBeenCalled()
    expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
    expect(mocks.chainedOptions.at(-1)?.enabled).toBe(true)
    expect(notify).not.toHaveBeenCalledWith(expect.objectContaining({ id: 'voice-live-unavailable' }))
  })
  it("a Bot tile's composer decides the engine from its own backend's status, not the active route's", async () => {
    mocks.scope = { connectionId: 'bot-host', profile: 'bot' }
    setStatus('gemini-live', { 'gemini-live': engine(true) })
    mocks.scopedStatus.mockImplementation(() => ({
      status: { available: false, engines: {}, model: '', mode: 'chained', reason: null, voice: '' }
    }))
    primedHandle()
    render(<Harness />)

    click()

    expect(mocks.scopedStatus).toHaveBeenCalledWith({ connectionId: 'bot-host', profile: 'bot' })
    expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
    expect(mocks.liveOptions.at(-1)?.engine).not.toBe('gemini-live')
  })

  describe('wake-word microphone handoff', () => {
    const settle = () => act(async () => void (await Promise.resolve()))

    const startWithWakeListening = (pauseResult: () => Promise<unknown>) => {
      mocks.wake.listening = true
      mocks.wakeRequest.mockImplementation((method: string) => {
        mocks.calls.push(method)

        return pauseResult()
      })
      setStatus('gemini-live', { 'gemini-live': engine(true) })
    }

    // The real primeLiveAudio only calls getUserMedia once micReleased resolves.
    const primeLikeReal = () => {
      const handle = { cancel: vi.fn(), claim: vi.fn(() => true), release: vi.fn() }

      mocks.primeLiveAudio.mockImplementation(({ micReleased }: { micReleased: null | Promise<void> }) => {
        void micReleased?.then(
          () => mocks.calls.push('getUserMedia'),
          () => undefined
        )

        return handle
      })

      return handle
    }

    it('drops the browser wake feed synchronously, then opens the microphone only after the backend confirmed the pause', async () => {
      startWithWakeListening(() => Promise.resolve({ paused: true }))
      primeLikeReal()
      render(<Harness />)

      click()
      expect(mocks.reserveVoiceHandoff).toHaveBeenCalledTimes(1)
      await settle()
      await settle()

      expect(mocks.calls).toContain('getUserMedia')
      expect(notify).not.toHaveBeenCalledWith(expect.objectContaining({ id: 'voice-live-wake-pause' }))
    })

    it.each([
      ['a refused pause', () => Promise.resolve({ paused: false })],
      ['a rejected pause', () => Promise.reject(new Error('gone'))]
    ])('%s never reaches getUserMedia, shows a retryable error and re-arms the wake word', async (_label, pause) => {
      startWithWakeListening(pause)

      const handle = primeLikeReal()

      render(<Harness />)

      click()
      await settle()
      await settle()

      expect(mocks.calls).not.toContain('getUserMedia')
      expect(notify).toHaveBeenCalledWith(
        expect.objectContaining({ id: 'voice-live-wake-pause', kind: 'error', message: 'wake-pause-failed-copy' })
      )
      expect(handle.cancel).toHaveBeenCalled()
      expect(voice.voiceConversationActive).toBe(false)
      expect(mocks.resumeWakeAfterVoice).toHaveBeenCalled()
    })

    it('an arm still in flight (cached listening false) is fenced and paused before Gemini opens its microphone', async () => {
      startWithWakeListening(() => Promise.resolve({ paused: true }))
      mocks.wake.listening = false
      mocks.wake.pending = true
      primeLikeReal()
      render(<Harness />)

      click()
      await settle()
      await settle()

      expect(mocks.reserveVoiceHandoff).toHaveBeenCalledTimes(1)
      expect(mocks.calls.indexOf('wake.pause')).toBeLessThan(mocks.calls.indexOf('getUserMedia'))
    })

    it('the unpinned composer decides by the displayed agent and a status read for another owner is not used', () => {
      mocks.scopedStatus.mockImplementation(owner => ({
        status:
          (owner as { profile: string }).profile === 'venture'
            ? { available: true, engines: {}, model: '', mode: 'chained', reason: null, voice: '' }
            : { available: true, engines: { 'gemini-live': engine(true) }, model: '', mode: 'gemini-live', reason: null, voice: '' }
      }))
      primedHandle()
      render(<Harness />)

      click()

      expect(mocks.scopedStatus).toHaveBeenLastCalledWith({ connectionId: 'conn-a', profile: 'venture' })
      expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
    })

    it('a wake start on a touch browser waits for a Start tap instead of unlocking audio without a gesture', async () => {
      mocks.isTouch.mockReturnValue(true)
      startWithWakeListening(() => Promise.resolve({ paused: true }))
      primeLikeReal()
      mocks.liveResult.needsResume = false
      mocks.wakeStartPending = true
      render(<Harness />)

      expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
      expect(voice.voiceConversationActive).toBe(true)
      expect(voice.conversation.needsResume).toBe(true)
      expect(mocks.liveOptions.at(-1)?.enabled).toBe(false)

      mocks.wakeStartPending = false
      act(() => voice.conversation.resume?.())

      expect(mocks.primeLiveAudio).toHaveBeenCalledTimes(1)
      expect(voice.conversation.needsResume).toBe(false)
      expect(mocks.liveOptions.at(-1)?.enabled).toBe(true)
    })

    it('the hotkey Off while awaiting the Start tap ends it at once and never unlocks audio', () => {
      mocks.isTouch.mockReturnValue(true)
      startWithWakeListening(() => Promise.resolve({ paused: true }))
      primeLikeReal()
      mocks.liveResult.needsResume = false
      mocks.wakeStartPending = true
      render(<Harness />)

      expect(voice.conversation.needsResume).toBe(true)

      act(() => {
        hotkeyToggle()('main')
        expect(mocks.liveResult.end).toHaveBeenCalled()
      })

      expect(voice.voiceConversationActive).toBe(false)
      expect(voice.conversation.needsResume).toBe(false)
      expect(mocks.primeLiveAudio).not.toHaveBeenCalled()
    })
  })

  it('builds the call from the owner and history Start captured, and cancels it when the owner changes during startup', async () => {
    const { toLiveHistory } = await import('@/lib/voice-live')

    vi.mocked(toLiveHistory).mockReturnValueOnce([{ content: [{ text: 'venture plans', type: 'input_text' as const }], role: 'user' as const, type: 'message' as const }])
    setStatus('gemini-live', { 'gemini-live': engine(true) })

    const handle = primedHandle()
    const { rerender } = render(<Harness />)

    click()

    const started = mocks.liveOptions.at(-1)

    expect(started?.owner).toEqual({ connectionId: 'conn-a', profile: 'venture' })
    expect(voice.voiceConversationActive).toBe(true)

    // The microphone prompt is still open when the user moves the composer to another agent.
    $activeGatewayProfile.set('research')
    rerender(<Harness />)

    expect(voice.voiceConversationActive).toBe(false)
    expect(handle.cancel).toHaveBeenCalled()
    expect(mocks.liveResult.end).toHaveBeenCalled()
    // Nothing built after the switch carries the new owner with the old chat.
    expect(mocks.liveOptions.every(options => !options.enabled || options.owner?.profile === 'venture')).toBe(true)
    expect(started?.seedHistory?.()).toEqual([{ content: [{ text: 'venture plans', type: 'input_text' as const }], role: 'user' as const, type: 'message' as const }])
  })
})
