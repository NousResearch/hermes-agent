import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $autoSpeakReplies, rememberVoiceMaxRecordingSeconds } from '@/store/voice-prefs'

import { useVoiceConversation } from './use-voice-conversation'
import { voiceTurnCapMs } from './voice-conversation-listener'

// A hands-free turn that never goes quiet ends only at the turn ceiling. These
// tests pin that ceiling to voice.max_recording_seconds, so continuous speech
// past a minute is no longer cut and submitted mid-sentence (#140482).

const mocks = vi.hoisted(() => ({
  owner: { connectionId: 'local', profile: 'default' },
  mic: {
    cancel: vi.fn(),
    // Never calls onSilence: the speaker keeps talking for the whole test.
    start: vi.fn(async (_options?: unknown): Promise<void> => undefined),
    stop: vi.fn(async () => ({
      audio: new Blob(['fixture']),
      heardSpeech: true,
      durationMs: 900
    }))
  }
}))

vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({
    handle: mocks.mic,
    levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
    recording: false
  })
}))
vi.mock('@/lib/stt-lease', () => ({ syncSttLease: vi.fn(async () => undefined), VOICE_INPUT_LEASE: 'voice-input' }))
vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => () => undefined }))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/i18n', () => ({ useI18n: () => ({ t: { notifications: { voice: {} } } }) }))
vi.mock('../scope', () => ({ useComposerScope: () => ({ connectionId: undefined, profile: undefined }) }))
vi.mock('@/hermes', () => ({ resolveOwnerNow: () => mocks.owner }))

beforeEach(({ task }) => {
  // Each test starts with a fresh owner, without resetting the real preference store.
  mocks.owner = { connectionId: 'local', profile: task.id }
  $autoSpeakReplies.set(false)
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
})

function loadCap(seconds: number, owner = mocks.owner) {
  rememberVoiceMaxRecordingSeconds(owner, { voice: { max_recording_seconds: seconds } })
}

async function listen(capSeconds?: number) {
  if (capSeconds !== undefined) {
    loadCap(capSeconds)
  }

  const onSubmit = vi.fn(async () => undefined)

  const hook = renderHook(() =>
    useVoiceConversation({
      busy: false,
      enabled: true,
      consumePendingResponse: vi.fn(),
      onSubmit,
      onTranscribeAudio: async () => 'a long thought that keeps going',
      pendingResponse: () => null
    })
  )

  await act(async () => {
    await hook.result.current.start()
  })

  const advance = async (ms: number) => {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
  }

  await advance(0)
  expect(mocks.mic.start).toHaveBeenCalledTimes(1)

  return { advance, onSubmit, unmount: hook.unmount }
}

describe('voiceTurnCapMs', () => {
  it('follows the configured seconds', () => {
    expect(voiceTurnCapMs(120)).toBe(120_000)
    expect(voiceTurnCapMs(600)).toBe(600_000)
    expect(voiceTurnCapMs(0.5)).toBe(1_000)
    expect(voiceTurnCapMs(90.9)).toBe(90_000)
  })

  it('treats 0 or less as no ceiling, like dictation, and a bad value as the old 60 s', () => {
    expect(voiceTurnCapMs(0)).toBe(0)
    expect(voiceTurnCapMs(-5)).toBe(0)
    expect(voiceTurnCapMs(Number.NaN)).toBe(60_000)
  })
})

describe('hands-free turn ceiling', () => {
  it('drops the default deadline when the first config arrives with no limit', async () => {
    const { advance, onSubmit } = await listen()

    await advance(1000)
    loadCap(0)
    await advance(120_000)
    expect(mocks.mic.stop).not.toHaveBeenCalled()
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('counts a late limit from mic-open and ignores other profiles and machines', async () => {
    const { advance, onSubmit } = await listen(120)

    loadCap(1, { ...mocks.owner, profile: 'other' })
    loadCap(1, { ...mocks.owner, connectionId: 'remote' })
    await advance(10_000)
    loadCap(15)
    await advance(4_999)
    expect(mocks.mic.stop).not.toHaveBeenCalled()
    await advance(1)
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it('does not arm a timer for a closed take when its limit arrives', async () => {
    const { unmount } = await listen(0)

    unmount()
    const timers = vi.getTimerCount()

    loadCap(10)
    expect(vi.getTimerCount()).toBe(timers)
  })

  it('keeps listening past a minute when the setting allows it', async () => {
    const { advance, onSubmit } = await listen(300)

    await advance(61_000)
    expect(mocks.mic.stop).not.toHaveBeenCalled()
    expect(onSubmit).not.toHaveBeenCalled()

    await advance(299_000 - 61_000)
    expect(onSubmit).not.toHaveBeenCalled()

    await advance(1_000)
    expect(mocks.mic.stop).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenCalledWith('a long thought that keeps going')
  })

  it('still ends a turn that never goes quiet when the setting is short', async () => {
    const { advance, onSubmit } = await listen(45)

    await advance(44_000)
    expect(onSubmit).not.toHaveBeenCalled()

    await advance(1_000)
    expect(mocks.mic.stop).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it('arms no ceiling when the setting is 0', async () => {
    const { advance, onSubmit } = await listen(0)

    await advance(900_000)
    expect(mocks.mic.stop).not.toHaveBeenCalled()
    expect(onSubmit).not.toHaveBeenCalled()
  })
})
