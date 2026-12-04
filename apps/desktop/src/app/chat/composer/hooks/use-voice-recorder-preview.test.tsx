import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useVoiceRecorder } from './use-voice-recorder'

// The preview is per TAKE. A finished take's words move into the composer, so the
// preview must go blank with them; a late partial from that take must never paint
// over the next take that has already claimed the preview.

interface FakeSession {
  cancel: () => void
  emit: (text: string) => void
  pushAudio: () => void
  stop: () => Promise<string>
}

const sessions: FakeSession[] = []
let micOpen = false

const micHandle = {
  cancel: vi.fn(),
  start: vi.fn(async (options?: { onPcmRate?: (rate: number) => void }) => {
    micOpen = true
    options?.onPcmRate?.(48000)
  }),
  stop: vi.fn(async () => {
    if (!micOpen) {
      return null
    }

    micOpen = false

    return { audio: new Blob(), durationMs: 500, heardSpeech: true }
  })
}

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: micHandle,
    levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
    get recording() {
      return micOpen
    }
  })
}))

vi.mock('@/lib/voice-stream', () => ({
  openDictationStream: async (
    _owner: unknown,
    _rate: number,
    onPartial?: (text: string) => void
  ): Promise<FakeSession> => {
    let settled = false
    let text = ''

    const session: FakeSession = {
      cancel: () => {
        settled = true
      },
      emit: value => {
        if (!settled) {
          text = value
          onPartial?.(value)
        }
      },
      pushAudio: () => undefined,
      stop: async () => {
        settled = true

        return text
      }
    }

    sessions.push(session)

    return session
  }
}))

const syncSttLeaseSpy = vi.fn(async (..._args: unknown[]): Promise<void> => undefined)

vi.mock('@/lib/stt-lease', () => ({
  syncSttLease: (...args: unknown[]) => syncSttLeaseSpy(...args),
  VOICE_INPUT_LEASE: 'desktop:voice-input:test'
}))

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/desktop-metrics', () => ({ recordFeatureUse: vi.fn() }))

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

vi.mock('../scope', () => ({ useComposerScope: () => ({ connectionId: undefined, profile: undefined }) }))
vi.mock('@/hermes', () => ({ resolveOwnerNow: () => ({ connectionId: undefined, profile: undefined }) }))

// Live STT is available, so the hook opens a real (mocked) stream per take.
vi.mock('@/lib/voice-client-direct', () => ({
  fetchVoiceClientConfigFor: async () => ({ stt: { streaming: true } })
}))

describe('dictation preview ownership', () => {
  beforeEach(() => {
    cleanup()
    sessions.length = 0
    micOpen = false
    micHandle.start.mockClear()
    micHandle.stop.mockClear()
    syncSttLeaseSpy.mockClear()
  })

  afterEach(cleanup)

  it('paints a take partial, blanks it when the words are committed, and ignores a late partial', async () => {
    const onTranscript = vi.fn()

    const hook = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        maxRecordingSeconds: 60,
        onTranscribeAudio: async () => 'blob transcript',
        onTranscript
      })
    )

    // Take 1: the live session paints the preview as chunks land.
    await act(async () => {
      hook.result.current.dictate()
    })
    await waitFor(() => expect(sessions).toHaveLength(1))
    await act(async () => {
      sessions[0].emit('first take partial')
    })
    expect(hook.result.current.voiceActivityState.partial).toBe('first take partial')

    // Stop: the final text moves into the composer, so the preview goes blank in
    // the same breath rather than lingering with the text that was just committed.
    await act(async () => {
      hook.result.current.dictate()
    })
    await waitFor(() => expect(onTranscript).toHaveBeenCalledWith('first take partial'))
    expect(hook.result.current.voiceActivityState.partial).toBe('')

    // Take 2 claims the preview immediately, before the microphone is open.
    await act(async () => {
      hook.result.current.dictate()
    })
    await waitFor(() => expect(sessions).toHaveLength(2))
    expect(hook.result.current.voiceActivityState.partial).toBe('')

    // The finished take's socket cannot repaint the preview under take 2.
    sessions[0].emit('late partial from take one')
    expect(hook.result.current.voiceActivityState.partial).toBe('')

    // Take 2's own partial still lands.
    await act(async () => {
      sessions[1].emit('second take partial')
    })
    expect(hook.result.current.voiceActivityState.partial).toBe('second take partial')
  })

  it('blanks the preview the moment a take starts, not when the microphone finishes opening', async () => {
    const gate = Promise.withResolvers<void>()
    micHandle.start.mockImplementationOnce(async () => {
      await gate.promise
      micOpen = true
    })

    const hook = renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        maxRecordingSeconds: 60,
        onTranscribeAudio: async () => 'text',
        onTranscript: () => undefined
      })
    )

    act(() => hook.result.current.dictate())
    // The microphone is still opening and the preview is already clear.
    expect(hook.result.current.voiceActivityState.partial).toBe('')

    await act(async () => {
      gate.resolve()
      await Promise.resolve()
    })
  })
})
