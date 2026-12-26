// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'
import { $voicePlaybackLevel } from '@/store/voice-playback-level'

import { resetPlaybackLevelTapForTests, startPlaybackLevelFallback } from './voice-playback-level-tap'

afterEach(() => {
  resetPlaybackLevelTapForTests()
  $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
})

describe('playback level fallback', () => {
  it('raises a speaking envelope when no analyser graph is available', () => {
    const stop = startPlaybackLevelFallback()

    $voicePlayback.set({
      audioElement: null,
      messageId: 'm1',
      sequence: 1,
      source: 'voice-conversation',
      status: 'speaking'
    })

    expect($voicePlaybackLevel.get()).toBeGreaterThan(0)

    $voicePlayback.set({ audioElement: null, messageId: null, sequence: 2, source: null, status: 'idle' })
    expect($voicePlaybackLevel.get()).toBe(0)
    stop()
  })
})
