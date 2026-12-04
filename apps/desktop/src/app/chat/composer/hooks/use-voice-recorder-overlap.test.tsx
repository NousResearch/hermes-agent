import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceRecorder } from './use-voice-recorder'

// The microphone is released the instant a take stops; only the DECODE is
// still running. A second thought must be recordable before the first one
// lands, and its text must still arrive BELOW the first one's.

// The real recorder flips `recording` in start/stop; the hook routes on whether
// a take holds the microphone, not on that flag.
let recording = false
let micOpen = false

const micHandle = {
  cancel: vi.fn(),
  start: vi.fn(async () => {
    recording = true
    micOpen = true
  }),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => {
    // The real handle resolves null when the recorder never came up.
    const wasOpen = micOpen
    recording = false
    micOpen = false

    return wasOpen ? { audio: new Blob(), durationMs: 500, heardSpeech: true } : null
  })
}

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: micHandle,
    levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
    get recording() {
      return recording
    }
  })
}))

const syncSttLeaseSpy = vi.fn(async (..._args: unknown[]): Promise<void> => undefined)

vi.mock('@/lib/stt-lease', () => ({
  syncSttLease: (...args: unknown[]) => syncSttLeaseSpy(...args),
  VOICE_INPUT_LEASE: 'desktop:voice-input:test'
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

vi.mock('@/store/desktop-metrics', () => ({
  recordFeatureUse: vi.fn()
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      notifications: {
        voice: {
          noSpeechDetected: 'no speech',
          recordingFailed: 'recording failed',
          transcriptionFailed: 'transcription failed',
          transcriptionUnavailable: 'unavailable',
          tryRecordingAgain: 'try again',
          unavailable: 'unavailable'
        }
      }
    }
  })
}))

vi.mock('../scope', () => ({
  useComposerScope: () => ({ connectionId: undefined, profile: undefined })
}))

vi.mock('@/lib/voice-client-direct', () => ({
  fetchVoiceClientConfigFor: async () => ({ stt: { streaming: false } })
}))

const OWNER = { connectionId: 'gateway-a', profile: 'worker_alpha' }

vi.mock('@/hermes', () => ({
  resolveOwnerNow: () => ({ connectionId: 'gateway-a', profile: 'worker_alpha' })
}))

describe('useVoiceRecorder takes while a clip transcribes', () => {
  beforeEach(() => {
    cleanup()
    recording = false
    micOpen = false
    micHandle.start.mockClear()
    micHandle.stop.mockReset()
    micHandle.stop.mockImplementation(async () => {
      // The real handle resolves null when the recorder never came up.
      const wasOpen = micOpen
      recording = false
      micOpen = false

      return wasOpen ? { audio: new Blob(), durationMs: 500, heardSpeech: true } : null
    })
    syncSttLeaseSpy.mockReset()
    syncSttLeaseSpy.mockImplementation(async () => undefined)
  })

  afterEach(() => {
    cleanup()
  })

  /** One complete take: record, stop, and leave its transcript in flight. */
  async function take(hook: ReturnType<typeof renderHook<ReturnType<typeof useVoiceRecorder>, unknown>>) {
    await act(async () => {
      hook.result.current.dictate()
    })
    await act(async () => {
      await Promise.resolve()
    })
    await act(async () => {
      hook.result.current.dictate()
    })
  }

  it('opens a second take while the first clip is still decoding', async () => {
    const transcribe = vi.fn(() => new Promise<string>(() => undefined))

    const hook = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        maxRecordingSeconds: 30,
        onTranscribeAudio: transcribe,
        onTranscript: () => undefined
      })
    )

    await take(hook)

    expect(micOpen).toBe(false)
    expect(hook.result.current.voiceStatus).toBe('transcribing')
    expect(transcribe).toHaveBeenCalledTimes(1)

    // The record button is available again with the first clip still decoding.
    await act(async () => {
      hook.result.current.dictate()
    })
    await act(async () => {
      await Promise.resolve()
    })

    expect(micHandle.start).toHaveBeenCalledTimes(2)
    expect(micOpen).toBe(true)
    expect(hook.result.current.voiceStatus).toBe('recording')
  })

  it('inserts transcripts in take order when the second one decodes first', async () => {
    const resolvers: Array<(text: string) => void> = []

    const transcribe = vi.fn(
      () =>
        new Promise<string>(resolve => {
          resolvers.push(resolve)
        })
    )

    const onTranscript = vi.fn()
    const focusInput = vi.fn()

    const hook = renderHook(() =>
      useVoiceRecorder({
        focusInput,
        maxRecordingSeconds: 30,
        onTranscribeAudio: transcribe,
        onTranscript
      })
    )

    await take(hook)
    await take(hook)

    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(2))

    // The shorter second take lands first — it must not jump the queue.
    await act(async () => {
      resolvers[1]('second thought')
      await Promise.resolve()
    })
    expect(onTranscript).not.toHaveBeenCalled()

    await act(async () => {
      resolvers[0]('first thought')
      await Promise.resolve()
    })
    expect(onTranscript.mock.calls).toEqual([['first thought'], ['second thought']])

    // The caret comes back once, after the last take settled.
    expect(focusInput).toHaveBeenCalledTimes(1)
  })

  it('holds the STT lease until the last take settles', async () => {
    const resolvers: Array<(text: string) => void> = []

    const transcribe = vi.fn(
      () =>
        new Promise<string>(resolve => {
          resolvers.push(resolve)
        })
    )

    const hook = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        maxRecordingSeconds: 30,
        onTranscribeAudio: transcribe,
        onTranscript: () => undefined
      })
    )

    await take(hook)
    await take(hook)

    // One acquire per take (each mic-open re-warms; the backend treats a
    // resident model as a cache hit) and NO release while either is in flight.
    expect(syncSttLeaseSpy.mock.calls.filter(call => call[1] === false)).toHaveLength(0)

    await act(async () => {
      resolvers[0]('first')
      await Promise.resolve()
    })
    expect(syncSttLeaseSpy.mock.calls.filter(call => call[1] === false)).toHaveLength(0)

    await act(async () => {
      resolvers[1]('second')
      await Promise.resolve()
    })
    expect(syncSttLeaseSpy.mock.calls.filter(call => call[1] === false)).toEqual([
      ['desktop:voice-input:test', false, OWNER]
    ])
  })

  it('drops both clips and releases the engine once when the composer unmounts mid-overlap', async () => {
    const transcribe = vi.fn(() => new Promise<string>(() => undefined))
    const onTranscript = vi.fn()

    const hook = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        maxRecordingSeconds: 30,
        onTranscribeAudio: transcribe,
        onTranscript
      })
    )

    await take(hook)
    await take(hook)
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(2))

    hook.unmount()

    expect(syncSttLeaseSpy).toHaveBeenLastCalledWith('desktop:voice-input:test', false, OWNER)
    expect(syncSttLeaseSpy.mock.calls.filter(call => call[1] === false)).toHaveLength(1)
    expect(onTranscript).not.toHaveBeenCalled()
  })

  it('closes the microphone opened by a start that was stopped before it resolved', async () => {
    const transcribe = vi.fn(async () => 'hello')
    const gate = Promise.withResolvers<void>()
    micHandle.start.mockImplementationOnce(async () => {
      await gate.promise
      recording = true
      micOpen = true
    })

    const hook = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        maxRecordingSeconds: 30,
        onTranscribeAudio: transcribe,
        onTranscript: () => undefined
      })
    )

    // Press record, then press stop before the mic finished opening.
    act(() => hook.result.current.dictate())
    await act(async () => {
      hook.result.current.dictate()
      await Promise.resolve()
    })
    await act(async () => {
      gate.resolve()
      await Promise.resolve()
      await Promise.resolve()
    })

    // The recorder came up with no owner: it is closed instead of staying hot.
    await waitFor(() => expect(micHandle.stop).toHaveBeenCalled())
    expect(transcribe).not.toHaveBeenCalled()
  })
})
