// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $wakeDetectedCount } from '@/lib/wake-indicator'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { $voicePlayback } from '@/store/voice-playback'
import { $wakeWord } from '@/store/wake-word'

import { usePortalVoiceMetrics } from './use-portal-voice-metrics'

vi.mock('@/store/desktop-metrics', () => ({ recordFeatureUse: vi.fn() }))

function playback(source: 'read-aloud' | 'voice-conversation', status: 'preparing' | 'speaking', sequence: number) {
  $voicePlayback.set({ audioElement: null, messageId: null, sequence, source, status })
}

beforeEach(() => {
  vi.clearAllMocks()
  $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
  $wakeDetectedCount.set(0)
  $wakeWord.set({
    available: true,
    enabled: false,
    engineFailing: false,
    listening: false,
    notice: '',
    pending: false,
    phrase: 'hey hermes',
    unheard: [],
    unsaved: '',
    unsavedIf: ''
  })
})

afterEach(cleanup)

describe('usePortalVoiceMetrics', () => {
  it('fires voice_read_aloud_played on preparing → speaking for Read Aloud', () => {
    renderHook(() => usePortalVoiceMetrics({ autoSpeak: false }))

    act(() => playback('read-aloud', 'preparing', 7))
    act(() => playback('read-aloud', 'speaking', 7))

    expect(recordFeatureUse).toHaveBeenCalledWith('voice_read_aloud_played')
  })

  it('does not count Talk-to-Hermes playback as Read Aloud', () => {
    renderHook(() => usePortalVoiceMetrics({ autoSpeak: false }))

    act(() => playback('voice-conversation', 'preparing', 8))
    act(() => playback('voice-conversation', 'speaking', 8))

    expect(recordFeatureUse).not.toHaveBeenCalledWith('voice_read_aloud_played')
  })

  it('counts each new Read Aloud playback once, not every speaking re-render', () => {
    renderHook(() => usePortalVoiceMetrics({ autoSpeak: false }))

    act(() => playback('read-aloud', 'preparing', 9))
    act(() => playback('read-aloud', 'speaking', 9))
    act(() => playback('read-aloud', 'speaking', 9))

    expect(vi.mocked(recordFeatureUse).mock.calls.filter(([area]) => area === 'voice_read_aloud_played')).toHaveLength(
      1
    )
  })

  it('records wake-word enable and detections, including one that landed while unmounted', () => {
    $wakeDetectedCount.set(3)
    renderHook(() => usePortalVoiceMetrics({ autoSpeak: false }))

    expect(recordFeatureUse).toHaveBeenCalledWith('voice_wake_word_fired')

    $wakeWord.set({
      available: true,
      enabled: true,
      engineFailing: false,
      listening: false,
      notice: '',
      pending: false,
      phrase: 'hey hermes',
      unheard: [],
      unsaved: '',
      unsavedIf: ''
    })

    renderHook(() => usePortalVoiceMetrics({ autoSpeak: false }))

    expect(recordFeatureUse).toHaveBeenCalledWith('voice_wake_word_on')
  })

  it('records read-aloud-on when the preference is already set', () => {
    renderHook(() => usePortalVoiceMetrics({ autoSpeak: true }))

    expect(recordFeatureUse).toHaveBeenCalledWith('voice_read_aloud_on')
  })
})
