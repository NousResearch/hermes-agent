// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlaybackPaused } from '@/store/voice-playback'

import {
  activePlaybackAnalyser,
  clearPlaybackPause,
  closePlaybackContext,
  createPcmScheduler,
  openPlaybackContext,
  pausableTimeout,
  pauseVoicePlayback,
  playbackInput,
  playElement,
  releaseElement,
  resumeVoicePlayback,
  whilePlaybackPaused
} from './voice-playback-output'

class FakeContext {
  state = 'running'
  currentTime = 0
  destination = {}
  started: number[] = []
  suspend = vi.fn(async () => {
    this.state = 'suspended'
  })
  resume = vi.fn(async () => {
    this.state = 'running'
  })
  close = vi.fn(async () => undefined)
  analyser = { connect: vi.fn(), fftSize: 0, smoothingTimeConstant: 0 }
  createAnalyser() {
    return this.analyser
  }
  createBuffer(_channels: number, length: number, rate: number) {
    const data = new Float32Array(length)

    return { duration: length / rate, getChannelData: () => data }
  }
  createBufferSource() {
    const ctx = this

    return {
      buffer: null as unknown,
      connect() {},
      onended: null,
      start(at: number) {
        ctx.started.push(at)
      },
      stop() {}
    }
  }
}

class FakeElement {
  paused = true
  play = vi.fn(() => {
    this.paused = false

    return Promise.resolve()
  })
  pause = vi.fn(() => {
    this.paused = true
  })
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('voice-playback output layer', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.stubGlobal('AudioContext', FakeContext)
  })

  afterEach(() => {
    clearPlaybackPause()
    vi.useRealTimers()
  })

  it('Pause suspends every live context and pauses every playing element; Resume restores both', async () => {
    const context = openPlaybackContext() as unknown as FakeContext
    const element = new FakeElement() as unknown as HTMLAudioElement
    await playElement(element)

    pauseVoicePlayback()

    expect($voicePlaybackPaused.get()).toBe(true)
    expect(context.suspend).toHaveBeenCalled()
    expect((element as unknown as FakeElement).pause).toHaveBeenCalled()

    resumeVoicePlayback()

    expect(context.resume).toHaveBeenCalled()
    expect((element as unknown as FakeElement).play).toHaveBeenCalledTimes(2)

    closePlaybackContext(context as unknown as AudioContext)
    releaseElement(element)
  })

  it('an element started while paused only plays on Resume', async () => {
    pauseVoicePlayback()
    const element = new FakeElement()
    await playElement(element as unknown as HTMLAudioElement)

    expect(element.play).not.toHaveBeenCalled()

    resumeVoicePlayback()

    expect(element.play).toHaveBeenCalledTimes(1)
    releaseElement(element as unknown as HTMLAudioElement)
  })

  it('a context opened while paused starts suspended', () => {
    pauseVoicePlayback()
    const context = openPlaybackContext() as unknown as FakeContext

    expect(context.suspend).toHaveBeenCalled()
    closePlaybackContext(context as unknown as AudioContext)
  })

  it('a stall guard that comes due while paused fires only after Resume, with its full delay', async () => {
    const fired = vi.fn()

    pausableTimeout(fired, 1_000)
    pauseVoicePlayback()
    await vi.advanceTimersByTimeAsync(5_000)

    expect(fired).not.toHaveBeenCalled()

    resumeVoicePlayback()
    await vi.advanceTimersByTimeAsync(999)
    expect(fired).not.toHaveBeenCalled()

    await vi.advanceTimersByTimeAsync(1)
    expect(fired).toHaveBeenCalledTimes(1)
  })

  it('a cancelled guard never fires', async () => {
    const fired = vi.fn()

    pausableTimeout(fired, 100)()
    await vi.advanceTimersByTimeAsync(500)

    expect(fired).not.toHaveBeenCalled()
  })

  it('whilePlaybackPaused holds until Resume, and gives up on a Stop', async () => {
    pauseVoicePlayback()
    let stopped = false

    const held = whilePlaybackPaused(() => stopped)
    resumeVoicePlayback()
    await vi.advanceTimersByTimeAsync(250)
    await expect(held).resolves.toBe(true)

    pauseVoicePlayback()
    const cut = whilePlaybackPaused(() => stopped)
    stopped = true
    await vi.advanceTimersByTimeAsync(250)
    await expect(cut).resolves.toBe(false)
  })

  it('routes a Web Audio clip through an analyser the waveform can read', () => {
    const first = openPlaybackContext() as unknown as FakeContext
    const second = openPlaybackContext() as unknown as FakeContext

    expect(playbackInput(second as unknown as AudioContext)).toBe(second.analyser)
    expect(activePlaybackAnalyser()).toBe(second.analyser)

    closePlaybackContext(second as unknown as AudioContext)
    expect(activePlaybackAnalyser()).toBe(first.analyser)

    closePlaybackContext(first as unknown as AudioContext)
    expect(activePlaybackAnalyser()).toBeNull()
  })

  it('the PCM scheduler carries an odd byte and plays chunks back to back', () => {
    const context = new FakeContext()
    const scheduler = createPcmScheduler(context as unknown as AudioContext, 4)

    // 3 bytes: one whole sample, one carried byte.
    expect(scheduler.push(new Uint8Array([1, 0, 2]))).not.toBeNull()
    // The carried byte joins this one: one whole sample.
    expect(scheduler.push(new Uint8Array([0]))).not.toBeNull()
    // A lone byte with nothing carried: nothing to play yet.
    expect(scheduler.push(new Uint8Array([9]))).toBeNull()

    // Back to back: the second starts where the first (1 sample at rate 4 = 0.25 s) ends.
    expect(context.started).toEqual([0, 0.25])
  })
})
