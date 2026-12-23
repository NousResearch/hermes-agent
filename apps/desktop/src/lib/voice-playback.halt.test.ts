/**
 * The terminal USER stop primitive.
 *
 * `haltVoicePlayback()` is the ONE control's entry point (the read-aloud Stop button, the
 * per-message stop, and a typing send). It must be SEPARATE from `stopVoicePlayback()`:
 * `playSpeechText` / `startSpeechStream` call the latter on THEMSELVES as a pre-start reset
 * before every clip, so a halt bit living on the same state would abort the clip it just
 * started. Only the user-facing call may advance the token the delivery core samples.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { haltVoicePlayback, stopVoicePlayback, voicePlaybackHaltToken } from './voice-playback'

vi.mock('@/lib/voice-client-direct', () => ({
  cutSentences: (text: string) => [text],
  directTtsConfig: vi.fn(async () => null),
  synthesizeSpeechClientDirect: vi.fn()
}))

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn(async () => {
    throw new Error('no audio in test')
  })
}))

describe('haltVoicePlayback — the terminal USER stop', () => {
  afterEach(() => {
    stopVoicePlayback()
  })

  it('advances the halt token; the internal stopVoicePlayback does NOT', () => {
    const before = voicePlaybackHaltToken()

    // The pre-start reset every clip performs on itself must not arm a halt.
    stopVoicePlayback()
    stopVoicePlayback()
    expect(voicePlaybackHaltToken()).toBe(before)

    // The user Stop does.
    haltVoicePlayback()
    expect(voicePlaybackHaltToken()).toBe(before + 1)

    // ...and only the user Stop: internal resets stay inert.
    stopVoicePlayback()
    expect(voicePlaybackHaltToken()).toBe(before + 1)

    haltVoicePlayback()
    expect(voicePlaybackHaltToken()).toBe(before + 2)
  })
})
