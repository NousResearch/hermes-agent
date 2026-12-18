import { describe, expect, it, vi } from 'vitest'

import {
  attachVoiceReferenceAec,
  clearEchoReference,
  downmixAndResampleTo16k,
  type EchoReferenceEvent,
  publishEchoReferenceBuffer,
  subscribeEchoReference
} from './voice-reference-aec'
import { AEC_BLOCK_SIZE, AEC_SAMPLE_RATE, createPartitionedAec } from './voice-reference-aec-core'

function rmsWindow(buf: Float32Array, startSec: number, endSec: number): number {
  const a = Math.floor(startSec * AEC_SAMPLE_RATE)
  const b = Math.floor(endSec * AEC_SAMPLE_RATE)
  let sum = 0

  for (let i = a; i < b; i += 1) {
    sum += buf[i] * buf[i]
  }

  return Math.sqrt(sum / Math.max(1, b - a))
}

function synthesizeSpeech(length: number, baseFreq: number, syllHz: number, seedInit: number): Float32Array {
  const out = new Float32Array(length)
  let seed = seedInit
  const rand = () => {
    seed = (seed * 1_664_525 + 1_013_904_223) >>> 0

    return (seed / 0xffffffff) * 2 - 1
  }

  for (let i = 0; i < length; i += 1) {
    const t = i / AEC_SAMPLE_RATE
    const syll = 0.55 + 0.45 * Math.sin(2 * Math.PI * syllHz * t)
    const f0 = baseFreq + 28 * Math.sin(2 * Math.PI * 1.4 * t)
    out[i] =
      0.42 *
      syll *
      (0.45 * Math.sin(2 * Math.PI * f0 * t) +
        0.3 * Math.sin(2 * Math.PI * (f0 * 2.7) * t) +
        0.18 * Math.sin(2 * Math.PI * (f0 * 5.1) * t) +
        0.1 * rand())
  }

  return out
}

describe('createPartitionedAec', () => {
  it('crushes delayed reverberant speaker echo while preserving double-talk barge-in and post-barge-in voice', () => {
    const aec = createPartitionedAec()
    const totalSamples = AEC_SAMPLE_RATE * 7 // 7 s at 16 kHz
    const farEnd = synthesizeSpeech(totalSamples, 190, 3.6, 1337)
    // Stop far-end playback at 5.2 s to test post-barge-in near-end recovery.
    farEnd.fill(0, Math.floor(5.2 * AEC_SAMPLE_RATE))

    // Near-end user voice: double-talk at 3.4..4.8 s, then solo speech at 5.8..6.8 s.
    const nearEnd = new Float32Array(totalSamples)
    const userDoubleTalk = synthesizeSpeech(Math.floor(1.4 * AEC_SAMPLE_RATE), 125, 4.4, 777)
    nearEnd.set(userDoubleTalk, Math.floor(3.4 * AEC_SAMPLE_RATE))
    const userAfterBarge = synthesizeSpeech(Math.floor(1.0 * AEC_SAMPLE_RATE), 132, 4.0, 999)
    nearEnd.set(userAfterBarge, Math.floor(5.8 * AEC_SAMPLE_RATE))

    // Realistic room impulse response: 75 ms acoustic delay (1200 samples) + reflections + speaker nonlinearity
    const taps: ReadonlyArray<readonly [number, number]> = [
      [1_200, 0.55],
      [1_230, -0.28],
      [1_310, 0.22],
      [1_440, -0.16],
      [1_660, 0.11],
      [1_940, -0.07]
    ]
    const mic = new Float32Array(totalSamples)

    for (let i = 0; i < totalSamples; i += 1) {
      let echo = 0

      for (const [d, g] of taps) {
        if (i >= d) {
          echo += g * farEnd[i - d]
        }
      }

      echo = Math.tanh(echo * 1.35) / 1.35
      mic[i] = echo + nearEnd[i]
    }

    const out = new Float32Array(totalSamples)
    const micB = new Float32Array(AEC_BLOCK_SIZE)
    const refB = new Float32Array(AEC_BLOCK_SIZE)
    const outB = new Float32Array(AEC_BLOCK_SIZE)

    for (let pos = 0; pos + AEC_BLOCK_SIZE <= totalSamples; pos += AEC_BLOCK_SIZE) {
      micB.set(mic.subarray(pos, pos + AEC_BLOCK_SIZE))
      refB.set(farEnd.subarray(pos, pos + AEC_BLOCK_SIZE))
      aec.processBlock(micB, refB, outB)
      out.set(outB, pos)
    }

    // 0. Cold-start window (first 500 ms before filter weights converge) must already
    // clamp speaker echo by >= 15 dB (~18 dB typical) so a fresh session never self-interrupts.
    const coldIn = rmsWindow(mic, 0.1, 0.5)
    const coldOut = rmsWindow(out, 0.1, 0.5)
    const coldReductionDb = 20 * Math.log10((coldIn + 1e-9) / (coldOut + 1e-9))
    expect(coldReductionDb).toBeGreaterThanOrEqual(15)

    // 1. Far-end speaker echo alone is suppressed by >= 25 dB.
    const echoIn = rmsWindow(mic, 1.2, 3.2)
    const echoOut = rmsWindow(out, 1.2, 3.2)
    const echoReductionDb = 20 * Math.log10((echoIn + 1e-9) / (echoOut + 1e-9))
    expect(echoReductionDb).toBeGreaterThanOrEqual(25)

    // 2. Double-talk user speech punches through >= 15 dB above the echo residual.
    const dtOut = rmsWindow(out, 3.6, 4.7)
    const dtOverEchoDb = 20 * Math.log10((dtOut + 1e-9) / (echoOut + 1e-9))
    expect(dtOverEchoDb).toBeGreaterThanOrEqual(15)

    // 3. Post-barge-in solo speech returns to exact unity pass-through once ref drains.
    const afterIn = rmsWindow(mic, 5.9, 6.7)
    const afterOut = rmsWindow(out, 5.9, 6.7)
    expect(afterOut).toBeCloseTo(afterIn, 4)
  })

  it('bypasses transparently with zero distortion when no far-end playback is active', () => {
    const aec = createPartitionedAec()
    const voice = synthesizeSpeech(AEC_BLOCK_SIZE * 4, 140, 4.0, 55)
    const silence = new Float32Array(AEC_BLOCK_SIZE)
    const out = new Float32Array(AEC_BLOCK_SIZE)

    for (let b = 0; b < 4; b += 1) {
      const slice = voice.subarray(b * AEC_BLOCK_SIZE, (b + 1) * AEC_BLOCK_SIZE)
      const stats = aec.processBlock(slice, silence, out)
      expect(stats.refActive).toBe(false)

      for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
        expect(out[i]).toBe(slice[i])
      }
    }
  })
})

describe('voice reference bus and attachment', () => {
  it('downmixes stereo AudioBuffer to 16 kHz mono and publishes chunked reference + clear events', () => {
    const ch0 = new Float32Array(48_000).fill(0.4)
    const ch1 = new Float32Array(48_000).fill(0.2)
    const fakeBuffer = {
      numberOfChannels: 2,
      length: 48_000,
      sampleRate: 48_000,
      getChannelData: (c: number) => (c === 0 ? ch0 : ch1)
    } as unknown as AudioBuffer

    const mono16k = downmixAndResampleTo16k(fakeBuffer)
    expect(mono16k).not.toBeNull()
    expect(mono16k?.length).toBe(16_000)
    expect(mono16k?.[100]).toBeCloseTo(0.3, 5)

    const events: EchoReferenceEvent[] = []
    const unsub = subscribeEchoReference(e => events.push(e))

    try {
      publishEchoReferenceBuffer(fakeBuffer, 0.05)
      clearEchoReference()
    } finally {
      unsub()
    }

    expect(events).toHaveLength(3)
    expect(events[0]).toMatchObject({ type: 'refChunk', delaySamples: 800, append: false })
    expect(events[1]).toMatchObject({ type: 'refChunk', delaySamples: 8_800, append: true })
    expect(events[2]).toEqual({ type: 'clearRef' })
  })

  it('replays unread tail of in-flight playback to late-attaching subscribers', () => {
    clearEchoReference()
    const samples = new Float32Array(48_000).fill(0.5) // 1.0 s @ 48 kHz -> 16 000 @ 16 kHz
    const fakeBuffer = {
      numberOfChannels: 1,
      length: 48_000,
      sampleRate: 48_000,
      getChannelData: () => samples
    } as unknown as AudioBuffer

    // Publish BEFORE any worklet subscriber attaches.
    publishEchoReferenceBuffer(fakeBuffer, 0.2)

    const lateEvents: EchoReferenceEvent[] = []
    const unsub = subscribeEchoReference(e => lateEvents.push(e))

    try {
      expect(lateEvents.length).toBeGreaterThanOrEqual(2)
      const replayedSamples = lateEvents.reduce((sum, e) => sum + (e.type === 'refChunk' ? e.samples.length : 0), 0)
      expect(replayedSamples).toBe(16_000)
    } finally {
      unsub()
      clearEchoReference()
    }
  })

  it('gracefully falls back to raw source when AudioWorklet is unavailable', async () => {
    const fakeSource = { connect: vi.fn(), disconnect: vi.fn() } as unknown as MediaStreamAudioSourceNode
    const fakeContext = { state: 'running' } as unknown as AudioContext

    const attached = await attachVoiceReferenceAec(fakeContext, fakeSource)
    expect(attached.active).toBe(false)
    expect(attached.output).toBe(fakeSource)
    expect(() => attached.stop()).not.toThrow()
  })
})
