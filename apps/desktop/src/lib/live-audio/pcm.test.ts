import { describe, expect, it } from 'vitest'

import {
  base64ToBytes,
  bytesToBase64,
  floatToPcm16le,
  LIVE_FRAME_SAMPLES,
  Pcm16ByteAligner,
  Pcm16Framer,
  pcm16leToFloat,
  pcmRateFromMime
} from './pcm'

function ramp(length: number, start = 0): Float32Array {
  return Float32Array.from({ length }, (_, index) => Math.sin((start + index) / 7) * 0.9)
}

describe('float <-> PCM16LE', () => {
  it('round-trips within one 16-bit step', () => {
    const input = Float32Array.from([-1, -0.5, -0.001, 0, 0.001, 0.25, 0.9999, 1])
    const output = pcm16leToFloat(floatToPcm16le(input))

    expect(output).toHaveLength(input.length)
    input.forEach((value, index) => expect(Math.abs(output[index]! - value)).toBeLessThanOrEqual(1 / 32768))
  })

  it('clamps out-of-range samples to full scale', () => {
    const bytes = new Int16Array(floatToPcm16le(Float32Array.from([1.5, -1.5])))

    expect([...bytes]).toEqual([32767, -32768])
  })

  it('writes little-endian regardless of host order', () => {
    expect([...new Uint8Array(floatToPcm16le(Float32Array.from([256 / 32767])))]).toEqual([0x00, 0x01])
    expect(pcm16leToFloat(Uint8Array.from([0x00, 0x01]))[0]).toBeCloseTo(256 / 32767, 8)
  })

  it('ignores an odd trailing byte and honours a Uint8Array view offset', () => {
    const backing = Uint8Array.from([0xff, 0x00, 0x40, 0x7f])
    const view = backing.subarray(1, 4)

    expect(pcm16leToFloat(view)).toHaveLength(1)
    expect(pcm16leToFloat(view)[0]).toBeCloseTo(0x4000 / 32767, 8)
  })

  it('maps NaN to silence', () => {
    expect([...new Int16Array(floatToPcm16le(Float32Array.from([Number.NaN])))]).toEqual([0])
  })
})

describe('base64', () => {
  it('round-trips and matches Buffer for a 200k-byte buffer', () => {
    const bytes = Uint8Array.from({ length: 200_000 }, (_, index) => (index * 31) % 256)
    const encoded = bytesToBase64(bytes)

    expect(encoded).toBe(Buffer.from(bytes).toString('base64'))
    expect(base64ToBytes(encoded)).toEqual(bytes)
  })

  it('handles the empty buffer', () => {
    expect(bytesToBase64(new Uint8Array())).toBe('')
    expect(base64ToBytes('')).toHaveLength(0)
  })
})

describe('Pcm16Framer', () => {
  it('emits exact 640-byte frames and carries the remainder across pushes', () => {
    const framer = new Pcm16Framer()
    const sizes = [1, 127, 128, 333, 1000]
    const total = sizes.reduce((sum, size) => sum + size, 0)
    const source = ramp(total)
    const frames: ArrayBuffer[] = []
    let offset = 0

    for (const size of sizes) {
      frames.push(...framer.push(source.subarray(offset, offset + size)))
      offset += size
    }

    expect(frames).toHaveLength(Math.floor(total / LIVE_FRAME_SAMPLES))
    expect(frames.every(frame => frame.byteLength === 640)).toBe(true)

    const joined = new Uint8Array(frames.length * 640)
    frames.forEach((frame, index) => joined.set(new Uint8Array(frame), index * 640))

    expect(new Uint8Array(floatToPcm16le(source.subarray(0, frames.length * LIVE_FRAME_SAMPLES)))).toEqual(joined)
  })

  it('does not alias frames it already handed out', () => {
    const framer = new Pcm16Framer()
    const [first] = framer.push(new Float32Array(LIVE_FRAME_SAMPLES).fill(0.5))
    const snapshot = new Uint8Array(first!.slice(0))

    framer.push(new Float32Array(LIVE_FRAME_SAMPLES).fill(-0.5))

    expect(new Uint8Array(first!)).toEqual(snapshot)
  })

  it('drops the partial frame on reset', () => {
    const framer = new Pcm16Framer()

    framer.push(new Float32Array(100))
    framer.reset()

    expect(framer.push(new Float32Array(LIVE_FRAME_SAMPLES - 100))).toHaveLength(0)
  })
})

describe('Pcm16ByteAligner', () => {
  it('carries one odd byte into the next chunk', () => {
    const aligner = new Pcm16ByteAligner()

    expect([...aligner.push(Uint8Array.from([1, 2, 3]))]).toEqual([1, 2])
    expect([...aligner.push(Uint8Array.from([4]))]).toEqual([3, 4])
    expect([...aligner.push(Uint8Array.from([5, 6]))]).toEqual([5, 6])
  })

  it('drops the carried byte on reset', () => {
    const aligner = new Pcm16ByteAligner()

    aligner.push(Uint8Array.from([1, 2, 3]))
    aligner.reset()

    expect([...aligner.push(Uint8Array.from([4, 5]))]).toEqual([4, 5])
  })

  it('keeps the carry through an empty chunk', () => {
    const aligner = new Pcm16ByteAligner()

    aligner.push(Uint8Array.from([9]))

    expect(aligner.push(new Uint8Array())).toHaveLength(0)
    expect([...aligner.push(Uint8Array.from([8]))]).toEqual([9, 8])
  })
})

describe('pcmRateFromMime', () => {
  it('reads the rate parameter case-insensitively', () => {
    expect(pcmRateFromMime('audio/pcm;rate=24000')).toBe(24000)
    expect(pcmRateFromMime('Audio/PCM; Rate = 16000 ')).toBe(16000)
    expect(pcmRateFromMime('AUDIO/PCM;RATE=16000')).toBe(16000)
    expect(pcmRateFromMime('  audio/pcm ; rate=48000')).toBe(48000)
  })

  it('falls back when PCM carries no rate', () => {
    expect(pcmRateFromMime('audio/pcm')).toBe(24000)
    expect(pcmRateFromMime('audio/pcm', 16000)).toBe(16000)
  })

  it('returns null for non-PCM types', () => {
    expect(pcmRateFromMime('audio/wav')).toBeNull()
    expect(pcmRateFromMime('audio/pcmu;rate=8000')).toBeNull()
  })
})
