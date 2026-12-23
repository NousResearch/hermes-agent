// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import { playSpeechText, stopVoicePlayback } from './voice-playback'

const speakText = vi.hoisted(() => vi.fn())

vi.mock('@/lib/voice-client-direct', () => ({
  cutSentences: (text: string) => [text],
  directTtsConfig: vi.fn(async () => null),
  synthesizeSpeechClientDirect: vi.fn(),
  TtsProviderError: class TtsProviderError extends Error {}
}))

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText
}))

const clips: FakeAudio[] = []

class FakeAudio extends EventTarget {
  muted = false
  paused = false
  ended = false

  constructor(public src: string) {
    super()
    clips.push(this)
  }

  play() {
    return Promise.resolve()
  }

  pause() {
    this.paused = true
  }

  load() {}

  finish() {
    this.ended = true
    this.dispatchEvent(new Event('ended'))
  }
}

const flush = async () => {
  for (let i = 0; i < 10; i++) {
    await Promise.resolve()
  }
}

const opts = (turnKey: string) => ({
  messageId: turnKey,
  source: 'read-aloud' as const,
  syncOnly: true,
  turnKey
})

describe('playSpeechText queue: segments of one reply play in order, never cut', () => {
  beforeEach(() => {
    clips.length = 0
    speakText.mockReset()
    speakText.mockImplementation(async (text: string) => ({ data_url: `data:audio/wav;base64,${text}` }))
    vi.stubGlobal('Audio', FakeAudio)
  })

  afterEach(() => {
    stopVoicePlayback()
    vi.unstubAllGlobals()
  })

  it('a queued segment waits for the playing one: one /speak at a time, no stop between', async () => {
    const first = playSpeechText('interim', { ...opts('t:a'), queue: true })
    await flush()

    const sequenceWhilePlaying = $voicePlayback.get().sequence
    const second = playSpeechText('final', { ...opts('t:b'), queue: true })
    await flush()

    expect(speakText).toHaveBeenCalledTimes(1)
    expect($voicePlayback.get().sequence).toBe(sequenceWhilePlaying)
    expect(clips).toHaveLength(1)
    expect(clips[0].paused).toBe(false)

    clips[0].finish()
    await first
    await flush()

    expect(speakText).toHaveBeenCalledTimes(2)
    expect(speakText.mock.calls.map(c => c[0])).toEqual(['interim', 'final'])
    expect(clips).toHaveLength(2)

    clips[1].finish()
    expect(await second).toBe(true)
  })

  it('three queued segments play strictly in order', async () => {
    const all = ['one', 'two', 'three'].map((t, i) => playSpeechText(t, { ...opts(`t:${i}`), queue: true }))

    for (let i = 0; i < 3; i++) {
      await flush()
      expect(clips).toHaveLength(i + 1)
      clips[i].finish()
    }

    await Promise.all(all)
    expect(speakText.mock.calls.map(c => c[0])).toEqual(['one', 'two', 'three'])
  })

  it('a stop (barge-in) drops queued segments instead of resurrecting them', async () => {
    const first = playSpeechText('one', { ...opts('t:a'), queue: true })
    await flush()
    const second = playSpeechText('two', { ...opts('t:b'), queue: true })
    await flush()

    stopVoicePlayback()
    await Promise.allSettled([first, second])
    await flush()

    expect(speakText).toHaveBeenCalledTimes(1)
    expect(await second).toBe(false)
  })

  it('without queue, a different turn still replaces playback', async () => {
    void playSpeechText('one', opts('t:a'))
    await flush()
    void playSpeechText('two', opts('t:b'))
    await flush()

    expect(clips[0].paused).toBe(true)
    expect(speakText).toHaveBeenCalledTimes(2)
  })
})
