import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceRecorder } from './use-voice-recorder'

// #105955 review: the mic-open warm-up must act as a READINESS BARRIER before
// transcription — `stop()` awaits the warm-up fired at start, so a cold local
// model load settles inside the lease request's own budget instead of eating
// the transcription request's decode deadline. Without the barrier, a 190 s
// cold load behind a 3 s recording exhausted the 180 s transcription floor
// before decoding began.

// The real recorder flips `recording` in start/stop; dictate() routes on it.
let recording = false

const micHandle = {
  cancel: vi.fn(),
  start: vi.fn(async () => {
    recording = true
  }),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => {
    recording = false

    return { audio: new Blob(), durationMs: 500, heardSpeech: true }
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

// The ambient selection resolveOwnerNow reads; tests flip it mid-recording.
const ambient = { connectionId: 'gateway-a' as null | string, profile: 'worker_alpha' as null | string }

vi.mock(import('@/api/client'), async importOriginal => ({
  ...(await importOriginal()),
  hermesApiAs: vi.fn().mockResolvedValue({})
}))

vi.mock('@/hermes', () => ({
  resolveOwnerNow: (owner?: { connectionId?: string; profile?: string }) => ({
    connectionId: owner?.connectionId || ambient.connectionId,
    profile: owner?.profile || ambient.profile
  })
}))

const OWNER_A = { connectionId: 'gateway-a', profile: 'worker_alpha' }

describe('useVoiceRecorder STT readiness barrier', () => {
  beforeEach(() => {
    cleanup()
    recording = false
    ambient.connectionId = 'gateway-a'
    ambient.profile = 'worker_alpha'
    micHandle.start.mockClear()
    micHandle.stop.mockReset()
    micHandle.stop.mockImplementation(async () => {
      recording = false

      return { audio: new Blob(), durationMs: 500, heardSpeech: true }
    })
    syncSttLeaseSpy.mockReset()
    syncSttLeaseSpy.mockImplementation(async () => undefined)
  })

  afterEach(() => {
    cleanup()
  })

  function renderRecorder(
    onTranscribeAudio: (audio: Blob, owner?: unknown) => Promise<string>,
    onTranscript: (text: string) => void = () => undefined,
    onTranscriptAndSend?: (text: string) => void
  ) {
    return renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        onTranscript,
        onTranscriptAndSend,
        onTranscribeAudio
      })
    )
  }

  it('does not reopen the dictation lease after unmount during detector startup', async () => {
    vi.useFakeTimers()
    const ready = Promise.withResolvers<void>()
    micHandle.start.mockImplementationOnce(() => ready.promise)
    const transcribe = vi.fn(async () => 'hello')
    const hook = renderRecorder(transcribe)

    try {
      await act(async () => {
        hook.result.current.dictate()
      })
      expect(micHandle.start).toHaveBeenCalledTimes(1)
      hook.unmount()
      await act(async () => {
        ready.resolve()
        await Promise.resolve()
      })

      expect(syncSttLeaseSpy).not.toHaveBeenCalledWith('desktop:voice-input:test', true, OWNER_A)
      expect(transcribe).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not submit the clip to transcription while the mic-open warm-up is still settling', async () => {
    // Model the cold load: the acquire stays on the wire after the mic opens.
    let settleWarmup!: () => void
    syncSttLeaseSpy.mockImplementation(
      () =>
        new Promise<void>(resolve => {
          settleWarmup = resolve
        })
    )

    const transcribe = vi.fn(async () => 'hello world')
    const hook = renderRecorder(transcribe)

    // Mic opens: recording starts without waiting on the warm-up.
    await act(async () => {
      hook.result.current.dictate()
    })
    await act(async () => {
      await Promise.resolve()
    })
    expect(micHandle.start).toHaveBeenCalledTimes(1)
    expect(syncSttLeaseSpy).toHaveBeenCalledWith('desktop:voice-input:test', true, OWNER_A)

    // User stops after a short clip — but the cold load is still in flight.
    let stopping: Promise<void> = Promise.resolve()
    await act(async () => {
      stopping = hook.result.current.dictate() ?? Promise.resolve()
      await Promise.resolve()
      await Promise.resolve()
    })

    // The barrier holds: the transcription request has not gone out yet,
    // so the load wait is not inside the transcribe request's budget.
    expect(transcribe).not.toHaveBeenCalled()

    settleWarmup()
    await act(async () => {
      await stopping
    })

    // Readiness established → the clip is submitted and transcribes.
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1))
    expect(await transcribe.mock.results[0].value).toBe('hello world')
  })

  // #128668 review: one owner per recording — resolved at mic-open, used for
  // the warm-up, the transcription and the release.
  it('keeps warm-up, transcription and release on the mic-open owner across a mid-recording switch', async () => {
    const transcribe = vi.fn(async (_audio: Blob, _owner?: unknown) => 'hello world')
    const hook = renderRecorder(transcribe)

    await act(async () => {
      hook.result.current.dictate()
    })
    await act(async () => {
      await Promise.resolve()
    })

    ambient.connectionId = null
    ambient.profile = null

    await act(async () => {
      hook.result.current.dictate() // stop
    })
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1))

    expect(transcribe.mock.calls[0][1]).toEqual(OWNER_A)
    expect(syncSttLeaseSpy.mock.calls).toEqual([
      ['desktop:voice-input:test', true, OWNER_A],
      ['desktop:voice-input:test', false, OWNER_A]
    ])
  })

  // #128668 review (P1): a warm-up settling after unmount must not transcribe
  // or insert text into a torn-down composer.
  it('drops the dictation when the composer unmounts while the warm-up is settling', async () => {
    let settleWarmup!: () => void
    syncSttLeaseSpy.mockImplementationOnce(
      () =>
        new Promise<void>(resolve => {
          settleWarmup = resolve
        })
    )

    const transcribe = vi.fn(async () => 'hello world')
    const onTranscript = vi.fn()
    const hook = renderRecorder(transcribe, onTranscript)

    await act(async () => {
      hook.result.current.dictate()
    })
    await act(async () => {
      await Promise.resolve()
    })

    let stopping: Promise<void> = Promise.resolve()
    await act(async () => {
      stopping = hook.result.current.dictate() ?? Promise.resolve()
      await Promise.resolve()
    })

    hook.unmount()
    // Unmount releases to the owner that acquired.
    expect(syncSttLeaseSpy).toHaveBeenLastCalledWith('desktop:voice-input:test', false, OWNER_A)

    settleWarmup()
    await stopping

    expect(transcribe).not.toHaveBeenCalled()
    expect(onTranscript).not.toHaveBeenCalled()
  })

  it('drops a transcript that settles after unmount', async () => {
    let finishTranscription!: (text: string) => void

    const transcribe = vi.fn(
      () =>
        new Promise<string>(resolve => {
          finishTranscription = resolve
        })
    )

    const onTranscript = vi.fn()
    const hook = renderRecorder(transcribe, onTranscript)

    await act(async () => {
      hook.result.current.dictate()
    })
    await act(async () => {
      await Promise.resolve()
    })

    let stopping: Promise<void> = Promise.resolve()
    await act(async () => {
      stopping = hook.result.current.dictate() ?? Promise.resolve()
    })
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1))

    hook.unmount()
    finishTranscription('late words')
    await stopping

    expect(onTranscript).not.toHaveBeenCalled()
  })
  it('delivers a plugin take to its latched destination without inserting into the ordinary draft', async () => {
    const ordinary = vi.fn()
    const recipient = { onTranscript: vi.fn(), onState: vi.fn(), focusInput: vi.fn() }
    const transcribe = vi.fn(async () => 'Dictated annotation')
    const hook = renderRecorder(transcribe, ordinary)
    await act(async () => {
      await hook.result.current.start(recipient)
    })
    await act(async () => {
      await hook.result.current.stop()
    })
    expect(recipient.onTranscript).toHaveBeenCalledWith('Dictated annotation')
    expect(ordinary).not.toHaveBeenCalled()
    expect(recipient.onState.mock.calls.map(call => call[0])).toEqual(['recording', 'transcribing', 'idle'])
    expect(recipient.focusInput).toHaveBeenCalledOnce()
  })

  it('cancels a plugin take and discards a transcription already in flight', async () => {
    const deferred = Promise.withResolvers<string>()
    const recipient = { onTranscript: vi.fn(), onState: vi.fn(), focusInput: vi.fn() }
    const transcribe = vi.fn(() => deferred.promise)
    const hook = renderRecorder(transcribe)
    await act(async () => {
      await hook.result.current.start(recipient)
    })
    let stopping: Promise<void>
    await act(async () => {
      stopping = hook.result.current.stop()
    })
    await waitFor(() => expect(transcribe).toHaveBeenCalledOnce())
    act(() => hook.result.current.cancel())
    await act(async () => {
      deferred.resolve('Cancelled words')
      await stopping!
    })
    expect(micHandle.cancel).toHaveBeenCalled()
    expect(recipient.onTranscript).not.toHaveBeenCalled()
    expect(recipient.focusInput).not.toHaveBeenCalled()
    expect(recipient.onState).toHaveBeenLastCalledWith('idle')
  })

  it('never submits speech or a pre-existing draft when stopAndSend fires during a plugin-owned take', async () => {
    const ordinaryInsert = vi.fn()
    const submitDraft = vi.fn()
    const existingDraft = 'Unsent composer reply'
    // Mirrors composer/index.tsx:1481-1493: inserts spoken text + submits, or submits existing draft on empty speech.
    const onTranscriptAndSend = vi.fn((text: string) => {
      const spoken = text.trim()

      if (spoken) {
        ordinaryInsert(spoken)
        submitDraft(existingDraft + ' ' + spoken)

        return
      }

      if (existingDraft) {
        submitDraft(existingDraft)
      }
    })

    const recipient = { allowSend: false, onTranscript: vi.fn(), onState: vi.fn(), focusInput: vi.fn() }
    const transcribe = vi.fn(async () => 'Spoken annotation note')
    const hook = renderRecorder(transcribe, ordinaryInsert, onTranscriptAndSend)

    await act(async () => {
      await hook.result.current.start(recipient)
    })
    expect(hook.result.current.voiceStatus).toBe('recording')

    act(() => hook.result.current.stopAndSend())
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('idle'))

    expect(recipient.onTranscript).toHaveBeenCalledExactlyOnceWith('Spoken annotation note')
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    expect(ordinaryInsert).not.toHaveBeenCalled()
    expect(submitDraft).not.toHaveBeenCalled()
  })

  it('never submits a pre-existing draft when stopAndSend fires with empty speech or no audio on a plugin take', async () => {
    const ordinaryInsert = vi.fn()
    const onTranscriptAndSend = vi.fn()
    const recipient = { allowSend: false, onTranscript: vi.fn(), onState: vi.fn(), focusInput: vi.fn() }
    const transcribe = vi.fn(async () => '   ')
    const hook = renderRecorder(transcribe, ordinaryInsert, onTranscriptAndSend)

    // Case 1: transcribed empty / whitespace speech
    await act(async () => {
      await hook.result.current.start(recipient)
    })
    act(() => hook.result.current.stopAndSend())
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('idle'))

    expect(recipient.onTranscript).not.toHaveBeenCalled()
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    expect(ordinaryInsert).not.toHaveBeenCalled()

    // Case 2: recorder stopped with null clip (`!result` early settle(''))
    micHandle.stop.mockImplementationOnce(async () => {
      recording = false

      return null
    })
    await act(async () => {
      await hook.result.current.start(recipient)
    })
    act(() => hook.result.current.stopAndSend())
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('idle'))

    expect(recipient.onTranscript).not.toHaveBeenCalled()
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    expect(ordinaryInsert).not.toHaveBeenCalled()
  })

  it('keeps stopAndSend submitting for ordinary composer takes', async () => {
    const ordinaryInsert = vi.fn()
    const onTranscriptAndSend = vi.fn()
    const transcribe = vi.fn(async () => 'Send this now')
    const hook = renderRecorder(transcribe, ordinaryInsert, onTranscriptAndSend)

    await act(async () => {
      hook.result.current.dictate()
    })
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('recording'))

    act(() => hook.result.current.stopAndSend())
    await waitFor(() => expect(onTranscriptAndSend).toHaveBeenCalledExactlyOnceWith('Send this now'))
    expect(ordinaryInsert).not.toHaveBeenCalled()
  })

  it('refuses a plugin take while an ordinary take is still opening the microphone', async () => {
    const micReady = Promise.withResolvers<void>()
    micHandle.start.mockImplementationOnce(async () => {
      await micReady.promise
      recording = true
    })
    const ordinaryInsert = vi.fn()
    const recipient = { allowSend: false, onTranscript: vi.fn(), onState: vi.fn(), focusInput: vi.fn() }
    const transcribe = vi.fn(async () => 'Ordinary message')
    const hook = renderRecorder(transcribe, ordinaryInsert)

    act(() => hook.result.current.dictate())
    expect(hook.result.current.voiceStatus).toBe('idle')
    expect(hook.result.current.hasDictation()).toBe(true)

    await act(async () => {
      await hook.result.current.start(recipient)
    })
    expect(recipient.onState).toHaveBeenCalledExactlyOnceWith('idle')
    expect(micHandle.start).toHaveBeenCalledTimes(1)

    await act(async () => {
      micReady.resolve()
      await Promise.resolve()
    })
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('recording'))

    await act(async () => {
      await hook.result.current.stop()
    })
    expect(ordinaryInsert).toHaveBeenCalledExactlyOnceWith('Ordinary message')
    expect(recipient.onTranscript).not.toHaveBeenCalled()
  })

  it('uses the latest render callbacks when an ordinary take stops after a mid-recording rerender', async () => {
    const firstSend = vi.fn()
    const latestSend = vi.fn()
    const transcribe = vi.fn(async () => 'Updated turn')

    const hook = renderHook(
      ({ onTranscriptAndSend }) =>
        useVoiceRecorder({
          focusInput: () => undefined,
          onTranscript: () => undefined,
          onTranscriptAndSend,
          onTranscribeAudio: transcribe
        }),
      { initialProps: { onTranscriptAndSend: firstSend } }
    )

    await act(async () => {
      hook.result.current.dictate()
    })
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('recording'))

    hook.rerender({ onTranscriptAndSend: latestSend })
    act(() => hook.result.current.stopAndSend())

    await waitFor(() => expect(latestSend).toHaveBeenCalledExactlyOnceWith('Updated turn'))
    expect(firstSend).not.toHaveBeenCalled()
  })

  it('blocks ordinary dictate() while a plugin take is still acquiring the microphone', async () => {
    const micReady = Promise.withResolvers<void>()
    micHandle.start.mockImplementationOnce(async () => {
      await micReady.promise
      recording = true
    })
    const ordinaryInsert = vi.fn()
    const recipient = { allowSend: false, onTranscript: vi.fn(), onState: vi.fn(), focusInput: vi.fn() }
    const transcribe = vi.fn(async () => 'Plugin opening speech')
    const hook = renderRecorder(transcribe, ordinaryInsert)

    let starting!: Promise<void>
    act(() => {
      starting = hook.result.current.start(recipient)
    })
    expect(hook.result.current.voiceStatus).toBe('idle')
    expect(hook.result.current.hasDictation()).toBe(true)

    // Ordinary mic click during pending plugin mic acquisition must not clobber the plugin take.
    act(() => hook.result.current.dictate())
    expect(micHandle.start).toHaveBeenCalledTimes(1)

    await act(async () => {
      micReady.resolve()
      await starting
    })
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('recording'))

    await act(async () => {
      await hook.result.current.stop()
    })
    expect(recipient.onTranscript).toHaveBeenCalledExactlyOnceWith('Plugin opening speech')
    expect(ordinaryInsert).not.toHaveBeenCalled()
  })

  it('notifies a plugin destination idle if the recorder unmounts mid-take', async () => {
    const recipient = { allowSend: false, onTranscript: vi.fn(), onState: vi.fn(), focusInput: vi.fn() }
    const transcribe = vi.fn(async () => 'Never transcribed')
    const hook = renderRecorder(transcribe)

    await act(async () => {
      await hook.result.current.start(recipient)
    })
    expect(recipient.onState).toHaveBeenLastCalledWith('recording')

    hook.unmount()
    expect(recipient.onState).toHaveBeenLastCalledWith('idle')
    expect(transcribe).not.toHaveBeenCalled()
  })
})
