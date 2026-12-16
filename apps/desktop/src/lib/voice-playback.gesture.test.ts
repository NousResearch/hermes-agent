// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import { playSpeechText, stopVoicePlayback } from './voice-playback'

vi.mock('@/hermes', () => ({
  getApiRequestProfile: () => null,
  getApiRequestConnection: () => null,
  speakText: vi.fn(async () => ({ data_url: 'data:audio/mpeg;base64,AAAA', mime_type: 'audio/mpeg', ok: true }))
}))

const blocked = () => Promise.reject(new DOMException('blocked', 'NotAllowedError'))
const elements: FakeAudio[] = []
let play = vi.fn<() => Promise<void>>()

class FakeAudio extends EventTarget {
  muted = false
  paused = true
  ended = false
  src = ''
  play = () => play()
  pause() {}
  load() {}
  constructor() {
    super()
    elements.push(this)
  }
}

const say = () => playSpeechText('hello there', { source: 'read-aloud', syncOnly: true })
const tap = () => window.dispatchEvent(new Event('pointerup'))

describe('autoplay blocked (#170924)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.stubGlobal('Audio', FakeAudio)
    vi.stubGlobal('AudioContext', undefined)
    elements.length = 0
    play = vi.fn<() => Promise<void>>(blocked)
  })

  afterEach(() => {
    stopVoicePlayback()
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('holds the reply past the stall limit and plays it on the next tap', async () => {
    const done = say()
    await vi.advanceTimersByTimeAsync(60_000)
    expect($voicePlayback.get().status).toBe('preparing')

    play.mockImplementation(() => Promise.resolve())
    tap()
    await vi.advanceTimersByTimeAsync(0)
    expect($voicePlayback.get().status).toBe('speaking')

    elements[0]!.dispatchEvent(new Event('ended'))
    await expect(done).resolves.toBe(true)
  })

  it('forgets the held reply when playback is stopped', async () => {
    const done = say()
    await vi.advanceTimersByTimeAsync(0)
    const attempts = play.mock.calls.length

    stopVoicePlayback()
    tap()

    await expect(done).resolves.toBe(false)
    expect(play).toHaveBeenCalledTimes(attempts)
  })

  it('still fails on errors that a tap cannot fix', async () => {
    play.mockImplementation(() => Promise.reject(new DOMException('bad', 'NotSupportedError')))
    const result = expect(say()).rejects.toThrow('Playback failed')
    await vi.advanceTimersByTimeAsync(0)
    await result
  })

  it('fails if the tapped retry is also refused', async () => {
    const result = expect(say()).rejects.toThrow('Playback failed')
    await vi.advanceTimersByTimeAsync(0)
    tap()
    await vi.advanceTimersByTimeAsync(0)
    await result
  })
})
