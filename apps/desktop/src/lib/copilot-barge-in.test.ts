// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'
import { $bargeInEnabled } from '@/store/voice-prefs'

vi.mock('@/lib/voice-playback', () => ({
  stopVoicePlayback: vi.fn()
}))

import { stopVoicePlayback } from '@/lib/voice-playback'

import { haltPlaybackForBargeIn } from './copilot-barge-in'

afterEach(() => {
  $bargeInEnabled.set(true)
  $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
  vi.mocked(stopVoicePlayback).mockClear()
})

describe('haltPlaybackForBargeIn', () => {
  it('cuts playback when barge-in is enabled and TTS is speaking', () => {
    $voicePlayback.set({
      audioElement: null,
      messageId: 'm1',
      sequence: 1,
      source: 'voice-conversation',
      status: 'speaking'
    })

    expect(haltPlaybackForBargeIn(false)).toBe(true)
    expect(stopVoicePlayback).toHaveBeenCalledTimes(1)
  })

  it('cuts playback when barge-in is enabled during an active run', () => {
    expect(haltPlaybackForBargeIn(true)).toBe(true)
    expect(stopVoicePlayback).toHaveBeenCalledTimes(1)
  })

  it('leaves playback alone when barge-in is disabled', () => {
    $bargeInEnabled.set(false)
    $voicePlayback.set({
      audioElement: null,
      messageId: 'm1',
      sequence: 1,
      source: 'voice-conversation',
      status: 'speaking'
    })

    expect(haltPlaybackForBargeIn(true)).toBe(false)
    expect(stopVoicePlayback).not.toHaveBeenCalled()
  })
})
