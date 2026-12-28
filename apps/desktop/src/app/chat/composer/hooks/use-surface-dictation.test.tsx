// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { useSurfaceDictation } from './use-surface-dictation'

const mic = vi.hoisted(() => ({ recording: false }))

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: {
      cancel: () => {
        mic.recording = false
      },
      start: async () => {
        mic.recording = true
      },
      stop: async () => {
        mic.recording = false

        return { audio: new Blob(['x'], { type: 'audio/webm' }) }
      }
    },
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    recording: mic.recording
  })
}))
vi.mock('../transcribe-voice-clip', () => ({ transcribeVoiceClip: async () => 'spoken words' }))
vi.mock('@/lib/stt-gate', () => ({ readOwnerSttGate: async () => 'on' }))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: async () => true }))
vi.mock('@/lib/voice-client-direct', () => ({ fetchVoiceClientConfigFor: async () => null }))

afterEach(cleanup)

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

it('keeps the words when a surface without a send of its own stops with ↑', async () => {
  const onTranscript = vi.fn()

  const { result } = renderHook(
    () =>
      useSurfaceDictation({
        focusInput: () => undefined,
        onTranscript,
        owner: { connectionId: null, profile: 'team' }
      }),
    { wrapper }
  )

  act(() => result.current.dictate())
  await waitFor(() => expect(result.current.status).toBe('recording'))
  act(() => result.current.stopAndSend())

  await waitFor(() => expect(onTranscript).toHaveBeenCalledWith('spoken words'))
})
