// @vitest-environment jsdom
// Dictation is one on/off switch: on, the words stream into the composer as they are spoken; off,
// the final transcript stays in the draft (never sent). A call taking the mic turns it off the
// same way, and only resolves once those words are in the draft.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { openDictationStream } from '@/lib/voice-stream'

import { useVoiceRecorder } from './use-voice-recorder'

const rig = vi.hoisted(() => ({
  gate: 'on' as 'off' | 'on' | 'unchecked',
  handle: { cancel: vi.fn(), start: vi.fn(), stop: vi.fn() },
  notify: vi.fn(),
  partial: null as ((text: string) => void) | null,
  recording: { value: false }
}))

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: rig.handle,
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    recording: rig.recording.value
  })
}))

vi.mock('../scope', () => ({
  useComposerScope: () => ({ connectionId: null, profile: null, target: 'main' })
}))

vi.mock('@/hermes', () => ({
  resolveOwnerNow: () => ({ connectionId: null, profile: 'default' })
}))

vi.mock('@/lib/stt-lease', () => ({
  VOICE_INPUT_LEASE: 'voice',
  syncSttLease: vi.fn().mockResolvedValue(true)
}))

// A provider with no live wire: the host's re-transcribe preview streams the words.
vi.mock('@/lib/voice-client-direct', () => ({
  fetchVoiceClientConfigFor: vi.fn().mockResolvedValue({ stt: { preview: true, streaming: false } })
}))

// The agent's speech-to-text switch, read fresh per take.
vi.mock('@/lib/stt-gate', () => ({ readOwnerSttGate: vi.fn(async () => rig.gate) }))

vi.mock('@/lib/voice-stream', () => ({
  openDictationStream: vi.fn(async (_owner: unknown, _rate: number, onPartial: (text: string) => void) => {
    rig.partial = onPartial

    return { cancel: vi.fn(), preview: true, pushAudio: vi.fn(), stop: vi.fn(async () => '') }
  })
}))

vi.mock('@/store/notifications', () => ({ notify: rig.notify, notifyError: vi.fn() }))

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

function mount(onTranscribeAudio: (audio: Blob) => Promise<string>) {
  const onTranscript = vi.fn()
  const onTranscriptAndSend = vi.fn()

  const view = renderHook(
    () =>
      useVoiceRecorder({
        focusInput: vi.fn(),
        onTranscribeAudio,
        onTranscript: text => onTranscript(text),
        onTranscriptAndSend: text => onTranscriptAndSend(text)
      }),
    { wrapper }
  )

  return { onTranscript, onTranscriptAndSend, view }
}

const take = { audio: new Blob(['pcm']), durationMs: 2_000, heardSpeech: true }

beforeEach(() => {
  rig.gate = 'on'
  rig.partial = null
  rig.recording.value = false
  rig.notify.mockReset()
  rig.handle.cancel.mockReset()
  rig.handle.start.mockReset().mockImplementation(async (options: { onPcmRate?: (rate: number) => void }) => {
    rig.recording.value = true
    options.onPcmRate?.(16_000)
  })
  rig.handle.stop.mockReset().mockImplementation(async () => {
    rig.recording.value = false

    return take
  })
})

afterEach(cleanup)

describe('dictation on/off', () => {
  it('on streams the words live; off leaves the final transcript in the draft and sends nothing', async () => {
    const { onTranscript, onTranscriptAndSend, view } = mount(vi.fn().mockResolvedValue('book a table for two'))

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    await waitFor(() => expect(rig.partial).not.toBeNull())

    act(() => rig.partial!('book a table'))
    expect(view.result.current.voiceActivityState.partial).toBe('book a table')

    act(() => view.result.current.dictate())

    await waitFor(() => expect(onTranscript).toHaveBeenCalledExactlyOnceWith('book a table for two'))
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('idle'))
    expect(view.result.current.voiceActivityState.partial).toBe('')
  })

  it('a failed transcription leaves the words that were on screen in the draft, and never sends them', async () => {
    const { onTranscript, onTranscriptAndSend, view } = mount(vi.fn().mockRejectedValue(new Error('no answer')))

    act(() => view.result.current.dictate())
    await waitFor(() => expect(rig.partial).not.toBeNull())
    act(() => rig.partial!('book a table'))
    act(() => view.result.current.stopAndSend())

    await waitFor(() => expect(view.result.current.voiceStatus).toBe('idle'))
    expect(onTranscript).toHaveBeenCalledExactlyOnceWith('book a table')
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
  })

  it('Enter while the words are recorded or written down sends one message, words included', async () => {
    let settle!: (text: string) => void
    const { onTranscript, onTranscriptAndSend, view } = mount(() => new Promise(resolve => (settle = resolve)))

    // Nothing dictated: the caller sends as usual.
    expect(view.result.current.sendWithTake()).toBe(false)

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    act(() => expect(view.result.current.sendWithTake()).toBe(true))
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('transcribing'))
    expect(rig.handle.stop).toHaveBeenCalledTimes(1)
    await act(async () => settle('book a table'))
    expect(onTranscriptAndSend).toHaveBeenCalledExactlyOnceWith('book a table')

    // Turned off first, Enter while the words are still being written down.
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('idle'))
    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('transcribing'))
    act(() => expect(view.result.current.sendWithTake()).toBe(true))
    await act(async () => settle('for two'))
    expect(onTranscriptAndSend).toHaveBeenLastCalledWith('for two')
    expect(onTranscript).not.toHaveBeenCalled()
  })

  it('a transcription that fails after Enter sends nothing', async () => {
    const { onTranscriptAndSend, view } = mount(vi.fn().mockRejectedValue(new Error('offline')))

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    act(() => void view.result.current.sendWithTake())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('idle'))
    expect(rig.handle.stop).toHaveBeenCalledTimes(1)
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
  })

  it("streams nothing to the provider when the agent's speech-to-text is off or cannot be checked", async () => {
    for (const gate of ['off', 'unchecked'] as const) {
      rig.gate = gate
      vi.mocked(openDictationStream).mockClear()
      const onTranscribeAudio = vi.fn().mockRejectedValue(new Error('Speech-to-text is disabled in settings.'))
      const { onTranscript, view } = mount(onTranscribeAudio)

      act(() => view.result.current.dictate())
      await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
      act(() => view.result.current.dictate())

      // The clip goes to the gated transcription, which refuses; no live wire was opened.
      await waitFor(() => expect(onTranscribeAudio).toHaveBeenCalledOnce())
      await waitFor(() => expect(view.result.current.voiceStatus).toBe('idle'))
      expect(openDictationStream).not.toHaveBeenCalled()
      expect(onTranscript).not.toHaveBeenCalled()
      view.unmount()
    }
  })

  it('a live session that opened after its buffer overflowed: the recorded clip is the text', async () => {
    vi.mocked(openDictationStream)
      .mockClear()
      .mockImplementationOnce(async () => ({
        cancel: vi.fn(),
        pushAudio: vi.fn(),
        stop: vi.fn(async () => 'for two')
      }))
    rig.handle.start.mockImplementation(
      async (options: { onPcm?: (chunk: ArrayBuffer) => void; onPcmRate?: (rate: number) => void }) => {
        rig.recording.value = true
        options.onPcmRate?.(16_000)

        // More audio than the buffer holds arrives before the gate and socket answer.
        for (let i = 0; i < 80; i++) {
          options.onPcm?.(new ArrayBuffer(8))
        }
      }
    )
    const { onTranscript, view } = mount(vi.fn().mockResolvedValue('book a table for two'))

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    await waitFor(() => expect(openDictationStream).toHaveBeenCalled())
    act(() => view.result.current.dictate())

    await waitFor(() => expect(onTranscript).toHaveBeenCalledExactlyOnceWith('book a table for two'))
  })

  it('a call taking the mic: resolves once the mic is released and the words are in the draft', async () => {
    let transcribe!: (text: string) => void
    const { onTranscript, onTranscriptAndSend, view } = mount(
      () => new Promise<string>(resolve => (transcribe = resolve))
    )

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))

    let handedOff = false
    act(() => void view.result.current.finishDictation().then(() => (handedOff = true)))

    await waitFor(() => expect(rig.handle.stop).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('transcribing'))
    expect(handedOff).toBe(false)

    // Asking again while the words land is the same hand-off, not a second stop.
    let second = false
    act(() => void view.result.current.finishDictation().then(() => (second = true)))

    await act(async () => transcribe('remind me at five'))

    await waitFor(() => expect(handedOff && second).toBe(true))
    expect(onTranscript).toHaveBeenCalledExactlyOnceWith('remind me at five')
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    expect(rig.handle.stop).toHaveBeenCalledTimes(1)
  })

  it('a hand-off with nothing said shows no "no speech" warning; nothing dictating resolves at once', async () => {
    const { onTranscript, view } = mount(vi.fn().mockResolvedValue(''))

    await act(async () => view.result.current.finishDictation())
    expect(rig.handle.stop).not.toHaveBeenCalled()

    act(() => view.result.current.dictate())
    await waitFor(() => expect(view.result.current.voiceStatus).toBe('recording'))
    await act(async () => view.result.current.finishDictation())

    expect(onTranscript).not.toHaveBeenCalled()
    expect(rig.notify).not.toHaveBeenCalled()
  })
})
