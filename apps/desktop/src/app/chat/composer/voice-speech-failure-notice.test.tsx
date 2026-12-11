// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { TtsProviderError } from '@/lib/voice-client-direct'
import { clearVoiceSpeechFailure, reportVoiceSpeechFailure } from '@/lib/voice-speech-failure'

import { VoiceSpeechFailureNotice } from './voice-speech-failure-notice'

afterEach(() => {
  clearVoiceSpeechFailure()
  cleanup()
  vi.restoreAllMocks()
})

describe('voice speech failure notice', () => {
  it('says which provider rejected the key, and logs the failure once', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    render(<VoiceSpeechFailureNotice />)
    expect(screen.queryByRole('alert')).toBeNull()

    act(() => {
      reportVoiceSpeechFailure(new TtsProviderError('ElevenLabs', 401, 'invalid_api_key'))
      reportVoiceSpeechFailure(new TtsProviderError('ElevenLabs', 401, 'invalid_api_key'))
    })

    expect(screen.getByRole('alert').textContent).toBe(
      "Can't speak replies: ElevenLabs rejected the key. Fix it in Settings > Voice."
    )
    expect(warn.mock.calls.filter(([line]) => String(line).startsWith('[voice-tts] '))).toHaveLength(1)
  })

  it('names the provider of a relayed failure and clears once audio plays again', () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    render(<VoiceSpeechFailureNotice />)

    act(() => reportVoiceSpeechFailure(new Error('Speech synthesis failed: OpenAI TTS HTTP 500 upstream error')))
    expect(screen.getByRole('alert').textContent).toContain('OpenAI failed')

    act(() => clearVoiceSpeechFailure())
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
