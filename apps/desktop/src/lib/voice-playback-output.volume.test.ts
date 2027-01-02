// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $readAloudVolume, setReadAloudVolume } from '@/store/read-aloud-volume'

import { fakeGainParam } from './pcm-player.fixture'
import { closePlaybackContext, openPlaybackContext, playElement, releaseElement } from './voice-playback-output'

class FakeContext {
  state = 'running'
  currentTime = 0
  destination = {}
  gain = { connect: vi.fn(), gain: fakeGainParam() }
  analyser = { connect: vi.fn(), fftSize: 0, smoothingTimeConstant: 0 }
  resume = vi.fn(async () => undefined)
  close = vi.fn(async () => undefined)
  createGain() {
    return this.gain
  }
  createAnalyser() {
    return this.analyser
  }
}

class FakeElement {
  volume = 1
  play = vi.fn(() => Promise.resolve())
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('read-aloud volume', () => {
  beforeEach(() => {
    vi.stubGlobal('AudioContext', FakeContext)
  })

  afterEach(() => {
    setReadAloudVolume(1)
  })

  it('a new clip starts at the set volume, and the waveform taps the signal before it', () => {
    setReadAloudVolume(0.4)
    const context = openPlaybackContext(24_000) as unknown as FakeContext

    expect(context.gain.gain.value).toBeCloseTo(0.4)
    expect(context.analyser.connect).toHaveBeenCalledWith(context.gain)
    expect(context.gain.connect).toHaveBeenCalledWith(context.destination)
    closePlaybackContext(context as unknown as AudioContext)
  })

  it('a change reaches the context and the element playing now', async () => {
    const context = openPlaybackContext(24_000) as unknown as FakeContext
    const element = new FakeElement()
    await playElement(element as unknown as HTMLAudioElement)

    setReadAloudVolume(0.25)

    expect(context.gain.gain.value).toBeCloseTo(0.25)
    expect(element.volume).toBeCloseTo(0.25)
    closePlaybackContext(context as unknown as AudioContext)
    releaseElement(element as unknown as HTMLAudioElement)
  })

  it('is clamped to 0..1', () => {
    setReadAloudVolume(3)
    expect($readAloudVolume.get()).toBe(1)
    setReadAloudVolume(-1)
    expect($readAloudVolume.get()).toBe(0)
  })
})
