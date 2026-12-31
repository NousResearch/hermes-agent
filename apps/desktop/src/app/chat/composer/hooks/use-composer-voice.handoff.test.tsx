// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { useComposerVoice } from './use-composer-voice'

const handle = vi.hoisted(() => ({ cancel: vi.fn(), recording: false, start: vi.fn(), stop: vi.fn() }))

vi.mock('./use-mic-recorder', () => ({ useMicRecorder: () => ({ handle, recording: handle.recording }) }))
vi.mock('./use-voice-conversation', () => ({ useVoiceConversation: () => ({ end: vi.fn(), status: 'idle' }) }))
vi.mock('./use-voice-live-conversation', () => ({ useVoiceLiveConversation: () => ({ end: vi.fn(), status: 'idle' }) }))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: vi.fn(async () => undefined) }))

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  handle.recording = false
  vi.resetAllMocks()
})

it.each(['opening', 'double off'])('Talk waits for the dictation mic and draft during %s', async phase => {
  const opening = Promise.withResolvers<void>()
  const stopping = Promise.withResolvers<{ audio: Blob }>()
  const transcript = Promise.withResolvers<string>()
  handle.start.mockImplementationOnce(async () => {
    await opening.promise
    handle.recording = true
  })
  handle.stop.mockReturnValueOnce(stopping.promise)
  const insertText = vi.fn()
  const { result } = renderHook(
    () =>
      useComposerVoice({
        busy: false,
        clearDraft: vi.fn(),
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        onSubmit: vi.fn(async () => true),
        onTranscribeAudio: () => transcript.promise,
        sessionId: 'a',
        sessionKey: 'a',
        target: 'main'
      }),
    { wrapper }
  )

  act(() => result.current.dictate())
  if (phase === 'double off') {
    await act(async () => opening.resolve())
    expect(result.current.voiceStatus).toBe('recording')
    await act(async () => result.current.dictate())
    await act(async () => result.current.dictate())
  }

  await act(async () => result.current.startConversation())
  expect(result.current.voiceConversationActive).toBe(false)
  if (phase === 'opening') {
    expect(handle.stop).not.toHaveBeenCalled()
    await act(async () => opening.resolve())
  }

  expect(handle.stop).toHaveBeenCalledTimes(1)
  await act(async () => stopping.resolve({ audio: new Blob(['a']) }))
  expect(result.current.voiceConversationActive).toBe(false)
  await act(async () => transcript.resolve('keep this'))
  expect(insertText).toHaveBeenCalledExactlyOnceWith('keep this')
  expect(result.current.voiceConversationActive).toBe(true)
})
