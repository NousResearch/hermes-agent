import { describe, expect, it } from 'vitest'

import { downmixToMono, LIVE_CAPTURE_RATE, StreamingDownsampler } from './resampler'

const INPUT_RATES = [48_000, 44_100] as const

/** Deterministic PRNG so failures reproduce; Math.random would make the invariance test flaky. */
function mulberry32(seed: number): () => number {
  let state = seed

  return () => {
    state = (state + 0x6d2b79f5) | 0

    let t = Math.imul(state ^ (state >>> 15), 1 | state)

    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296
  }
}

function sine(rate: number, hz: number, seconds: number): Float32Array {
  const samples = new Float32Array(Math.round(rate * seconds))

  for (let i = 0; i < samples.length; i += 1) {
    samples[i] = Math.sin((2 * Math.PI * hz * i) / rate)
  }

  return samples
}

function noise(length: number, seed: number): Float32Array {
  const next = mulberry32(seed)
  const samples = new Float32Array(length)

  for (let i = 0; i < samples.length; i += 1) {
    samples[i] = next() * 2 - 1
  }

  return samples
}

function rms(samples: Float32Array, skip: number): number {
  let sum = 0

  for (let i = skip; i < samples.length; i += 1) {
    sum += samples[i]! * samples[i]!
  }

  return Math.sqrt(sum / (samples.length - skip))
}

function decibels(ratio: number): number {
  return 20 * Math.log10(ratio)
}

function concat(parts: Float32Array[]): Float32Array {
  const joined = new Float32Array(parts.reduce((total, part) => total + part.length, 0))
  let offset = 0

  for (const part of parts) {
    joined.set(part, offset)
    offset += part.length
  }

  return joined
}

/** Samples to drop before measuring levels: the filter needs a kernel's worth of history to settle. */
function warmup(downsampler: StreamingDownsampler): number {
  return Math.ceil((downsampler.taps * downsampler.outputRate) / downsampler.inputRate) + 8
}

describe.each(INPUT_RATES)('StreamingDownsampler %i Hz -> 16 kHz', inputRate => {
  it('passes a 1 kHz tone within 0.5 dB', () => {
    const downsampler = new StreamingDownsampler(inputRate)
    const input = sine(inputRate, 1_000, 1)
    const output = downsampler.process(input)
    const gain = decibels(rms(output, warmup(downsampler)) / rms(input, 0))

    expect(Math.abs(gain)).toBeLessThan(0.5)
  })

  it.each([9_500, 12_000])('attenuates a %i Hz tone by at least 50 dB', hz => {
    const downsampler = new StreamingDownsampler(inputRate)
    const input = sine(inputRate, hz, 1)
    const output = downsampler.process(input)
    const gain = decibels(rms(output, warmup(downsampler)) / rms(input, 0))

    expect(gain).toBeLessThan(-50)
  })

  it('keeps DC at its level', () => {
    const downsampler = new StreamingDownsampler(inputRate)
    const output = downsampler.process(new Float32Array(inputRate / 4).fill(0.5))

    for (let i = warmup(downsampler); i < output.length; i += 1) {
      expect(output[i]).toBeCloseTo(0.5, 3)
    }
  })

  it('produces the same output however the input is split into chunks', () => {
    const input = noise(inputRate * 2, 7)
    const whole = Array.from(new StreamingDownsampler(inputRate).process(input))
    const next = mulberry32(99)
    const downsampler = new StreamingDownsampler(inputRate)
    const parts: Float32Array[] = []

    let offset = 0

    while (offset < input.length) {
      const size = 1 + Math.floor(next() * 700)

      parts.push(downsampler.process(input.subarray(offset, offset + size)))
      offset += size
    }

    expect(Array.from(concat(parts))).toEqual(whole)
  })

  it('emits exactly ceil((N - taps / 2) * out / in) samples after N input samples, at every N', () => {
    const downsampler = new StreamingDownsampler(inputRate)
    const half = downsampler.taps / 2
    let produced = 0

    for (let total = 1; total <= 3_000; total += 1) {
      produced += downsampler.process(new Float32Array(1)).length

      const expected = total > half ? Math.ceil(((total - half) * LIVE_CAPTURE_RATE) / inputRate) : 0

      expect(produced).toBe(expected)
    }

    // Long run in big blocks: the lag behind the ideal floor(N * out / in) stays at the kernel latency.
    const long = new StreamingDownsampler(inputRate)
    let longProduced = 0
    let longTotal = 0

    for (const block of [4_800, 128, 100_003, 1, 47_999]) {
      longProduced += long.process(new Float32Array(block)).length
      longTotal += block

      const ideal = Math.floor((longTotal * LIVE_CAPTURE_RATE) / inputRate)
      const latency = (half * LIVE_CAPTURE_RATE) / inputRate

      expect(longProduced).toBe(Math.ceil(((longTotal - half) * LIVE_CAPTURE_RATE) / inputRate))
      expect(Math.abs(ideal - longProduced - latency)).toBeLessThan(2)
    }
  })

  it('starts a fresh stream after reset', () => {
    const input = noise(inputRate / 2, 3)
    const downsampler = new StreamingDownsampler(inputRate)
    const first = Array.from(downsampler.process(input))

    downsampler.process(noise(1_234, 5))
    downsampler.reset()

    expect(Array.from(downsampler.process(input))).toEqual(first)
  })
})

describe('StreamingDownsampler', () => {
  it('documents its kernel', () => {
    const at48k = new StreamingDownsampler(48_000)

    expect(at48k.outputRate).toBe(LIVE_CAPTURE_RATE)
    expect(at48k.cutoffHz).toBeCloseTo(7_600, 6)
    expect(at48k.taps).toBe(220)
    expect(new StreamingDownsampler(44_100).taps).toBe(204)
  })

  it('copies the input unchanged when the rates match', () => {
    const input = noise(500, 11)
    const output = new StreamingDownsampler(LIVE_CAPTURE_RATE).process(input)

    expect(output).not.toBe(input)
    expect(Array.from(output)).toEqual(Array.from(input))
  })

  it('rejects rates that are not positive integers', () => {
    expect(() => new StreamingDownsampler(0)).toThrow(RangeError)
    expect(() => new StreamingDownsampler(48_000, 15_999.5)).toThrow(RangeError)
  })
})

describe('downmixToMono', () => {
  it('averages the channels sample by sample', () => {
    const mono = downmixToMono([new Float32Array([1, 0.5, -1]), new Float32Array([0, 0.5, -0.5])])

    expect(Array.from(mono)).toEqual([0.5, 0.5, -0.75])
  })

  it('copies a single channel rather than aliasing it', () => {
    const channel = new Float32Array([0.25, -0.25])
    const mono = downmixToMono([channel])

    expect(mono).not.toBe(channel)
    expect(Array.from(mono)).toEqual([0.25, -0.25])
  })

  it('writes into a reusable buffer of the right length', () => {
    const out = new Float32Array(2)
    const mono = downmixToMono([new Float32Array([1, 1]), new Float32Array([0, -1])], out)

    expect(mono).toBe(out)
    expect(Array.from(out)).toEqual([0.5, 0])
  })
})
