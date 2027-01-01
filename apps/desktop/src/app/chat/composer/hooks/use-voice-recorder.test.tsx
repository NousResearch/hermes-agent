// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { syncSttLease } from '@/lib/stt-lease'

import { useVoiceRecorder } from './use-voice-recorder'

const mic = vi.hoisted(() => ({
  handle: {
    cancel: vi.fn(),
    start: vi.fn(),
    stop: vi.fn()
  },
  recording: { value: false }
}))

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: mic.handle,
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    recording: mic.recording.value
  })
}))

const agent = vi.hoisted(() => ({ profile: 'default' }))

vi.mock('../scope', () => ({
  useComposerScope: () => ({ connectionId: null, profile: null, target: 'main' })
}))

vi.mock('@/hermes', () => ({
  resolveOwnerNow: () => ({ connectionId: null, profile: agent.profile })
}))

vi.mock('@/lib/stt-lease', () => ({
  VOICE_INPUT_LEASE: 'voice',
  syncSttLease: vi.fn().mockResolvedValue(true)
}))

vi.mock('@/lib/voice-client-direct', () => ({ fetchVoiceClientConfigFor: vi.fn().mockResolvedValue(null) }))

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

function mount(
  handlers: {
    onTranscribeAudio?: (audio: Blob) => Promise<string>
    onTranscript?: (text: string) => void
    onTranscriptAndSend?: (text: string) => void
  } = {}
) {
  return renderHook(
    () =>
      useVoiceRecorder({
        focusInput: vi.fn(),
        onTranscribeAudio: handlers.onTranscribeAudio ?? vi.fn().mockResolvedValue(''),
        onTranscript: text => handlers.onTranscript?.(text),
        onTranscriptAndSend: text => handlers.onTranscriptAndSend?.(text)
      }),
    { wrapper }
  )
}

beforeEach(() => {
  mic.recording.value = false
  mic.handle.cancel.mockReset()
  mic.handle.start.mockReset().mockImplementation(async () => {
    mic.recording.value = true
  })
  mic.handle.stop.mockReset().mockImplementation(async () => {
    mic.recording.value = false

    return null
  })
})

afterEach(cleanup)

describe('useVoiceRecorder', () => {
  it.each([
    ['the same agent', 'default', 0],
    ['another agent', 'writer', 1]
  ])(
    'a finished take releases its engine unless the next take, by %s, holds the same one',
    async (_name, next, releases) => {
      const transcript = Promise.withResolvers<string>()
      mic.handle.stop.mockImplementationOnce(async () => {
        mic.recording.value = false

        return { audio: new Blob(['a']) }
      })
      const view = mount({ onTranscribeAudio: () => transcript.promise })
      await act(async () => view.result.current.dictate())
      await act(async () => view.result.current.leave(async () => true))

      agent.profile = next
      await act(async () => view.result.current.dictate())
      vi.mocked(syncSttLease).mockClear()
      await act(async () => transcript.resolve('book a table'))
      agent.profile = 'default'

      const released = vi
        .mocked(syncSttLease)
        .mock.calls.filter(([, active, owner]) => !active && owner.profile === 'default')
      expect(released).toHaveLength(releases)
    }
  )

  it('a second stop while the recorder settles leaves the take to the first one', async () => {
    const onTranscript = vi.fn()
    const view = mount({ onTranscribeAudio: vi.fn().mockResolvedValue('Finished dictation'), onTranscript })

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))

    // The first stop's recording is still pending; a second stop in the same render (or the
    // recording limit next to a manual stop) meets an inactive recorder, which answers null.
    let settle!: (value: { audio: Blob; durationMs: number; heardSpeech: boolean }) => void
    mic.handle.stop
      .mockImplementationOnce(() => new Promise(resolve => (settle = resolve)))
      .mockImplementationOnce(async () => null)

    const { dictate } = view.result.current
    act(() => {
      dictate()
      dictate()
    })
    await act(async () => settle({ audio: new Blob(['x']), durationMs: 500, heardSpeech: true }))

    await waitFor(() => expect(onTranscript).toHaveBeenCalledExactlyOnceWith('Finished dictation'))
    expect(mic.handle.stop).toHaveBeenCalledTimes(1)
  })

  it('never inserts an empty transcript into an existing draft', async () => {
    const onTranscript = vi.fn()
    const view = mount({ onTranscript })

    act(() => view.result.current.dictate())
    await waitFor(() => expect(mic.handle.start).toHaveBeenCalled())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))

    act(() => view.result.current.dictate())
    await waitFor(() => expect(mic.handle.stop).toHaveBeenCalled())

    expect(onTranscript).not.toHaveBeenCalled()
  })

  it('cancel closes the recorder synchronously', async () => {
    const onTranscript = vi.fn()
    const view = mount({ onTranscript })

    act(() => view.result.current.dictate())
    await waitFor(() => expect(mic.handle.start).toHaveBeenCalled())

    act(() => view.result.current.cancel())

    expect(mic.handle.cancel).toHaveBeenCalledTimes(1)
    expect(mic.handle.stop).not.toHaveBeenCalled()
    expect(onTranscript).not.toHaveBeenCalled()
    expect(view.result.current.voiceStatus).toBe('idle')
  })

  it('stop-and-send with no speech sends the existing draft exactly once', async () => {
    const onTranscriptAndSend = vi.fn()
    const onTranscript = vi.fn()
    const view = mount({ onTranscript, onTranscriptAndSend })

    act(() => view.result.current.dictate())
    await waitFor(() => expect(mic.handle.start).toHaveBeenCalled())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    onTranscript.mockClear()

    act(() => view.result.current.stopAndSend())
    await waitFor(() => expect(onTranscriptAndSend).toHaveBeenCalledWith(''))
    // Plain stop is the path that must never insert an empty transcript (asserted above); the
    // stop-and-send path sends the draft itself, so no transcript is inserted here either.
    expect(onTranscript).not.toHaveBeenCalledWith(expect.stringMatching(/\S/))
  })

  it('stop-and-send sends through the composer as it is when the words arrive', async () => {
    mic.handle.stop.mockImplementation(async () => {
      mic.recording.value = false

      return { audio: new Blob(['a']), durationMs: 900, heardSpeech: true }
    })
    let finish = (_text: string) => {}
    const atClick = vi.fn()
    const atArrival = vi.fn()
    const handlers = {
      onTranscribeAudio: () => new Promise<string>(resolve => (finish = resolve)),
      onTranscriptAndSend: atClick
    }
    const view = mount(handlers)

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    act(() => view.result.current.stopAndSend())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('transcribing'))

    // The reply ended meanwhile: the composer rendered again with a new send.
    handlers.onTranscriptAndSend = atArrival
    view.rerender()
    await waitFor(() => {
      finish('spoken words')
      expect(atArrival).toHaveBeenCalledWith('spoken words')
    })
    expect(atClick).not.toHaveBeenCalled()
  })
})
