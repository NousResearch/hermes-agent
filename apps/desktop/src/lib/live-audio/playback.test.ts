import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PcmStreamPlayer, type PcmStreamPlayerOptions } from './playback'

class FakeSource {
  buffer: FakeBuffer | null = null
  onended: (() => void) | null = null
  startedAt: null | number = null
  stopped = false
  connect = vi.fn()

  start(when: number): void {
    this.startedAt = when
  }

  stop(): void {
    this.stopped = true
  }

  end(): void {
    this.onended?.()
  }
}

class FakeBuffer {
  readonly duration: number
  readonly data: Float32Array

  constructor(
    readonly length: number,
    sampleRate: number
  ) {
    this.duration = length / sampleRate
    this.data = new Float32Array(length)
  }

  getChannelData(): Float32Array {
    return this.data
  }
}

class FakeContext {
  currentTime = 0
  destination = { name: 'destination' }
  buffers: FakeBuffer[] = []
  sources: FakeSource[] = []
  bufferCalls: Array<[number, number, number]> = []

  createBuffer(channels: number, length: number, rate: number): FakeBuffer {
    const buffer = new FakeBuffer(length, rate)

    this.bufferCalls.push([channels, length, rate])
    this.buffers.push(buffer)

    return buffer
  }

  createBufferSource(): FakeSource {
    const source = new FakeSource()

    this.sources.push(source)

    return source
  }
}

// Every sample of the chunk holds `value`, so tests can follow chunks through coalescing.
function chunk(ms: number, rate = 24_000, value = 1_000): Uint8Array {
  const samples = new Int16Array((rate * ms) / 1000).fill(value)

  return new Uint8Array(samples.buffer)
}

// Inverse of pcm16leToFloat (asymmetric: negatives / 32768, positives / 32767).
function toInt16(value: number): number {
  return Math.round(value < 0 ? value * 0x8000 : value * 0x7fff)
}

function advanceClock(context: FakeContext, steps: number, stepSec = 0.1): void {
  for (let step = 0; step < steps; step += 1) {
    context.currentTime += stepSec
    vi.advanceTimersByTime(stepSec * 1000)
  }
}

function setup(options?: PcmStreamPlayerOptions) {
  const context = new FakeContext()
  const player = new PcmStreamPlayer(context as unknown as AudioContext, options)

  return { context, player }
}

describe('PcmStreamPlayer', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  describe('scheduling', () => {
    it('delays the first start by the prime so jittery arrival does not starve it', () => {
      const { context, player } = setup()

      context.currentTime = 1
      player.enqueue(chunk(100), 24_000, player.generation)

      expect(context.sources).toHaveLength(1)
      expect(context.sources[0]!.startedAt).toBeCloseTo(1.06, 6)
      expect(context.sources[0]!.connect).toHaveBeenCalledWith(context.destination)
      expect(player.underruns).toBe(0)
    })

    it('clamps the prime to 40..80 ms', () => {
      const long = setup({ primeMs: 500 })
      const short = setup({ primeMs: 1 })

      long.player.enqueue(chunk(100), 24_000, 0)
      short.player.enqueue(chunk(100), 24_000, 0)

      expect(long.context.sources[0]!.startedAt).toBeCloseTo(0.08, 6)
      expect(short.context.sources[0]!.startedAt).toBeCloseTo(0.04, 6)
    })

    it('schedules consecutive chunks back to back', () => {
      const { context, player } = setup()

      for (let index = 0; index < 3; index += 1) {
        player.enqueue(chunk(100), 24_000, 0)
      }

      const starts = context.sources.map(source => source.startedAt!)

      expect(starts[0]).toBeCloseTo(0.06, 6)
      expect(starts[1]).toBeCloseTo(0.16, 6)
      expect(starts[2]).toBeCloseTo(0.26, 6)
      expect(player.scheduledEnd).toBeCloseTo(0.36, 6)
    })

    it('plays chunks of different rates natively and contiguously without a flush', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100, 24_000), 24_000, 0)
      player.enqueue(chunk(100, 16_000), 16_000, 0)

      expect(context.bufferCalls).toEqual([
        [1, 2_400, 24_000],
        [1, 1_600, 16_000]
      ])
      expect(context.sources[1]!.startedAt).toBeCloseTo(context.sources[0]!.startedAt! + 0.1, 6)
      expect(player.generation).toBe(0)
    })

    it('counts an underrun and re-primes from now when the queue ran dry', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      context.currentTime = 1
      player.enqueue(chunk(100), 24_000, 0)

      expect(player.underruns).toBe(1)
      expect(context.sources[1]!.startedAt).toBeCloseTo(1.06, 6)
      expect(context.sources[1]!.startedAt!).toBeGreaterThanOrEqual(context.currentTime)
    })

    it('does not count an underrun while the schedule still has audio ahead', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      context.currentTime = 0.1
      player.enqueue(chunk(100), 24_000, 0)

      expect(player.underruns).toBe(0)
    })
  })

  describe('held audio beyond maxAheadMs', () => {
    it('holds it, then schedules every sample once time advances', () => {
      const { context, player } = setup({ maxAheadMs: 500 })

      for (let index = 0; index < 6; index += 1) {
        player.enqueue(chunk(200), 24_000, 0)
      }

      const scheduledNow = context.sources.length

      expect(scheduledNow).toBeLessThan(6)

      for (let step = 1; step <= 8; step += 1) {
        context.currentTime = step * 0.25
        vi.advanceTimersByTime(250)
      }

      const total = context.buffers.reduce((sum, buffer) => sum + buffer.duration, 0)

      expect(total).toBeCloseTo(1.2, 6)
      expect(context.sources.length).toBeGreaterThan(scheduledNow)

      for (const source of context.sources) {
        expect(source.startedAt!).toBeGreaterThanOrEqual(0)
      }
    })

    it('never schedules held audio into the past', () => {
      const { context, player } = setup({ maxAheadMs: 300 })

      for (let index = 0; index < 4; index += 1) {
        player.enqueue(chunk(200), 24_000, 0)
      }

      context.currentTime = 5
      advanceClock(context, 20)

      expect(context.buffers.reduce((sum, buffer) => sum + buffer.duration, 0)).toBeCloseTo(0.8, 6)

      for (const source of context.sources.slice(2)) {
        expect(source.startedAt!).toBeGreaterThanOrEqual(5)
      }
    })
  })

  describe('hard maxAheadMs cap', () => {
    it('never schedules a buffer ending beyond currentTime + maxAhead, even for one huge chunk', () => {
      const { context, player } = setup({ maxAheadMs: 500 })

      player.enqueue(chunk(3_000), 24_000, 0)

      const ends = () => context.sources.map((source, i) => source.startedAt! + context.buffers[i]!.duration)

      expect(Math.max(...ends())).toBeLessThanOrEqual(0.5 + 1e-9)

      for (let step = 1; step <= 40; step += 1) {
        context.currentTime = step * 0.1
        vi.advanceTimersByTime(100)
        expect(Math.max(...ends())).toBeLessThanOrEqual(context.currentTime + 0.5 + 1e-9)
      }
    })

    it('re-validates against the cap when an underrun re-prime shifts the start', () => {
      const { context, player } = setup({ maxAheadMs: 300 })

      player.enqueue(chunk(100), 24_000, 0)
      context.currentTime = 10
      player.enqueue(chunk(1_000), 24_000, 0)

      const ends = () => context.sources.map((source, i) => source.startedAt! + context.buffers[i]!.duration)

      expect(player.underruns).toBe(1)
      expect(context.sources[1]!.startedAt).toBeCloseTo(10.06, 6)
      expect(Math.max(...ends())).toBeLessThanOrEqual(10.3 + 1e-9)

      for (let step = 0; step < 20; step += 1) {
        advanceClock(context, 1)
        expect(Math.max(...ends())).toBeLessThanOrEqual(context.currentTime + 0.3 + 1e-9)
      }

      expect(context.buffers.reduce((sum, buffer) => sum + buffer.length, 0)).toBe(Math.round(24_000 * 1.1))
    })

    it('never overshoots the cap when the clock advances between reads', () => {
      const { context, player } = setup({ maxAheadMs: 300 })
      let time = 0

      Object.defineProperty(context, 'currentTime', {
        get: () => {
          time += 0.01

          return time
        },
        set: (value: number) => {
          time = value
        }
      })

      player.enqueue(chunk(100), 24_000, 0)
      time = 10
      player.enqueue(chunk(1_000), 24_000, 0)

      const ends = context.sources.map((source, i) => source.startedAt! + context.buffers[i]!.duration)

      // Every read inside the pump saw a later clock than the first one; only a single reading may bound the cap (at most one 10 ms step above 10.3).
      expect(Math.max(...ends)).toBeLessThanOrEqual(10.3 + 0.011)
    })

    it('keeps every sample, in order, and the schedule contiguous across splits and mixed rates', () => {
      const { context, player } = setup({ maxAheadMs: 400 })
      const rates = [24_000, 16_000, 24_000, 16_000]
      let enqueued = 0

      rates.forEach((rate, index) => {
        player.enqueue(chunk(300, rate, (index + 1) * 1_000), rate, 0)
        enqueued += (rate * 300) / 1000
      })

      for (let step = 1; step <= 40; step += 1) {
        context.currentTime = step * 0.1
        vi.advanceTimersByTime(100)
      }

      expect(context.buffers.reduce((sum, buffer) => sum + buffer.length, 0)).toBe(enqueued)

      const values = context.buffers.map(buffer => toInt16(buffer.data[0]!))
      const sorted = [...values].sort((a, b) => a - b)

      expect(values).toEqual(sorted)

      let cursor = context.sources[0]!.startedAt!

      context.sources.forEach((source, index) => {
        expect(source.startedAt!).toBeGreaterThanOrEqual(cursor - 1e-9)
        cursor = source.startedAt! + context.buffers[index]!.duration
      })
    })

    it('splits at a whole-sample boundary and the remainder is exact', () => {
      const { context, player } = setup({ maxAheadMs: 300 })
      const samples = new Int16Array(24_000).map((_, index) => index)

      player.enqueue(new Uint8Array(samples.buffer), 24_000, 0)

      for (let step = 1; step <= 20; step += 1) {
        context.currentTime = step * 0.1
        vi.advanceTimersByTime(100)
      }

      const joined = context.buffers.flatMap(buffer => [...buffer.data].map(value => toInt16(value)))

      expect(context.buffers.length).toBeGreaterThan(1)
      expect(joined).toEqual([...samples])
    })
  })

  describe('coalescing', () => {
    it('merges tiny same-rate chunks into fewer buffers without reordering samples', () => {
      const { context, player } = setup()

      for (let index = 1; index <= 10; index += 1) {
        player.enqueue(chunk(5, 24_000, index * 1_000), 24_000, 0)
      }

      vi.advanceTimersByTime(50)

      expect(context.buffers.length).toBeLessThan(10)
      expect(context.buffers.reduce((sum, buffer) => sum + buffer.length, 0)).toBe(1_200)

      const firstSamplePerChunk = context.buffers.flatMap(buffer => {
        const values: number[] = []

        for (let offset = 0; offset < buffer.length; offset += 120) {
          values.push(buffer.data[offset]!)
        }

        return values
      })

      expect(firstSamplePerChunk).toHaveLength(10)
      expect([...firstSamplePerChunk].sort((a, b) => a - b)).toEqual(firstSamplePerChunk)
    })

    it('does not coalesce across a rate change', () => {
      const { context, player } = setup()

      player.enqueue(chunk(10, 24_000), 24_000, 0)
      player.enqueue(chunk(10, 16_000), 16_000, 0)
      vi.advanceTimersByTime(50)

      expect(context.bufferCalls).toEqual([
        [1, 240, 24_000],
        [1, 160, 16_000]
      ])
    })
  })

  describe('flush', () => {
    it('stops every source, bumps the generation and drops chunks of the old one', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      player.enqueue(chunk(100), 24_000, 0)

      expect(player.flush()).toBe(1)
      expect(player.generation).toBe(1)
      expect(context.sources.every(source => source.stopped)).toBe(true)
      expect(player.isPlaying).toBe(false)
      expect(player.scheduledEnd).toBe(0)

      player.enqueue(chunk(100), 24_000, 0)

      expect(context.sources).toHaveLength(2)

      context.currentTime = 2
      player.enqueue(chunk(100), 24_000, 1)

      expect(context.sources).toHaveLength(3)
      expect(context.sources[2]!.startedAt).toBeCloseTo(2.06, 6)
      expect(player.underruns).toBe(0)
    })

    it('pins audibleEnd to the actual stop time while scheduledEnd resets', () => {
      const { context, player } = setup()

      player.enqueue(chunk(500), 24_000, 0)

      expect(player.audibleEnd).toBeCloseTo(0.56, 6)

      context.currentTime = 0.2
      player.flush()

      expect(player.scheduledEnd).toBe(0)
      expect(player.audibleEnd).toBeCloseTo(0.2, 6)
    })

    it('keeps audibleEnd at the real end when the audio already finished', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      context.sources[0]!.end()
      context.currentTime = 3
      player.flush()

      expect(player.audibleEnd).toBeCloseTo(0.16, 6)
    })

    it('keeps the first audibleEnd when a second flush finds nothing scheduled', () => {
      const { context, player } = setup()

      player.enqueue(chunk(500), 24_000, 0)
      context.currentTime = 0.2
      player.flush()
      context.currentTime = 0.4
      player.flush()

      expect(player.audibleEnd).toBeCloseTo(0.2, 6)

      player.enqueue(chunk(100), 24_000, player.generation)
      context.currentTime = 0.5
      player.flush()

      expect(player.audibleEnd).toBeCloseTo(0.5, 6)
    })

    it('discards audio still held back by maxAheadMs', () => {
      const { context, player } = setup({ maxAheadMs: 300 })

      for (let index = 0; index < 4; index += 1) {
        player.enqueue(chunk(200), 24_000, 0)
      }

      const scheduled = context.sources.length

      player.flush()
      context.currentTime = 5
      vi.advanceTimersByTime(5_000)

      expect(context.sources).toHaveLength(scheduled)
    })

    it('ignores a stale onended from before the flush', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)

      const stale = context.sources[0]!.onended

      player.flush()
      player.enqueue(chunk(100), 24_000, 1)
      stale?.()

      expect(player.isPlaying).toBe(true)

      context.sources[1]!.end()

      expect(player.isPlaying).toBe(false)
    })
  })

  describe('dispose', () => {
    it('stops playback and drops later chunks', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      player.dispose()
      player.enqueue(chunk(100), 24_000, player.generation)

      expect(context.sources).toHaveLength(1)
      expect(context.sources[0]!.stopped).toBe(true)
      expect(player.isPlaying).toBe(false)
    })
  })

  describe('isPlaying and playing edges', () => {
    it('is true while a source is live and false once its onended fires', () => {
      const onPlayingChange = vi.fn()
      const { context, player } = setup({ onPlayingChange })

      expect(player.isPlaying).toBe(false)

      player.enqueue(chunk(100), 24_000, 0)
      player.enqueue(chunk(100), 24_000, 0)

      expect(player.isPlaying).toBe(true)
      expect(onPlayingChange.mock.calls).toEqual([[true]])

      context.sources[0]!.end()

      expect(player.isPlaying).toBe(true)

      context.sources[1]!.end()

      expect(player.isPlaying).toBe(false)
      expect(onPlayingChange.mock.calls).toEqual([[true], [false]])
    })

    it('announces the falling edge on flush and a fresh rising edge for the next turn', () => {
      const onPlayingChange = vi.fn()
      const { player } = setup({ onPlayingChange })

      player.enqueue(chunk(100), 24_000, 0)
      player.flush()
      player.enqueue(chunk(100), 24_000, 1)

      expect(onPlayingChange.mock.calls).toEqual([[true], [false], [true]])
    })

    it('keeps scheduledEnd after the sources drain so the echo tail can be measured from it', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      context.sources[0]!.end()

      expect(player.isPlaying).toBe(false)
      expect(player.scheduledEnd).toBeCloseTo(0.16, 6)
    })
  })

  describe('drain watchdog', () => {
    it('clears isPlaying when onended never fires after the audio is due', () => {
      const onPlayingChange = vi.fn()
      const { context, player } = setup({ onPlayingChange })

      player.enqueue(chunk(100), 24_000, 0)
      context.currentTime = 0.5
      vi.advanceTimersByTime(5_000)

      expect(player.isPlaying).toBe(true)

      vi.advanceTimersByTime(5_200)

      expect(player.isPlaying).toBe(false)
      expect(onPlayingChange.mock.calls).toEqual([[true], [false]])
    })

    it('cancels the watchdog once the last source ends on its own', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      player.enqueue(chunk(100), 24_000, 0)

      expect(vi.getTimerCount()).toBe(1)

      context.sources[0]!.end()

      expect(vi.getTimerCount()).toBe(1)

      context.sources[1]!.end()

      expect(player.isPlaying).toBe(false)
      expect(vi.getTimerCount()).toBe(0)
    })

    it('does not clear a context that has not advanced to the end of the audio', () => {
      const { context, player } = setup()

      player.enqueue(chunk(100), 24_000, 0)
      vi.advanceTimersByTime(30_000)

      expect(player.isPlaying).toBe(true)

      context.currentTime = 0.5
      vi.advanceTimersByTime(11_000)

      expect(player.isPlaying).toBe(false)
    })
  })
})
