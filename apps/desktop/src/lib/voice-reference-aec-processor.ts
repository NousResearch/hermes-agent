// Bundled as a separate AudioWorklet asset; these globals belong to AudioWorkletGlobalScope.
import { AEC_BLOCK_SIZE, AEC_SAMPLE_RATE, createPartitionedAec } from './voice-reference-aec-core'

declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort
}
declare const sampleRate: number
declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void

// Power-of-two ring (~65.5 s at 16 kHz) so pre-buffered streaming TTS chunks
// scheduled many seconds ahead never overwrite or truncate the far-end reference.
const REF_RING_SIZE = 1_048_576
const REF_RING_MASK = REF_RING_SIZE - 1

type WorkletMessage =
  | { type: 'refChunk'; samples: Float32Array; delaySamples?: number; append?: boolean }
  | { type: 'clearRef' }
  | { type: 'dispose' }

function resampleToLength(input: Float32Array, outLength: number): Float32Array {
  if (input.length === outLength) {
    return input
  }

  const out = new Float32Array(outLength)

  if (outLength === 0 || input.length === 0) {
    return out
  }

  // Exact 3:1 anti-aliased decimation (48 kHz -> 16 kHz) with zero phase drift.
  if (input.length === outLength * 3) {
    const third = 1 / 3

    for (let i = 0; i < outLength; i += 1) {
      const j = i * 3
      out[i] = (input[j] + input[j + 1] + input[j + 2]) * third
    }

    return out
  }

  // Exact 1:3 linear interpolation (16 kHz -> 48 kHz) with continuous phase stride.
  if (outLength === input.length * 3) {
    const last = input.length - 1

    for (let i = 0; i < input.length; i += 1) {
      const a = input[i]
      const b = i < last ? input[i + 1] : a
      const j = i * 3
      out[j] = a
      out[j + 1] = a + (b - a) * (1 / 3)
      out[j + 2] = a + (b - a) * (2 / 3)
    }

    return out
  }

  const ratio = input.length / outLength
  const maxIdx = input.length - 1

  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio
    const idx = Math.min(maxIdx, Math.floor(pos))
    const next = Math.min(maxIdx, idx + 1)
    const frac = pos - Math.floor(pos)
    out[i] = input[idx] + (input[next] - input[idx]) * frac
  }

  return out
}

class VoiceReferenceAecProcessor extends AudioWorkletProcessor {
  private readonly aec = createPartitionedAec()
  private readonly refRing = new Float32Array(REF_RING_SIZE)
  private refReadPos = 0
  private refWriteHorizon = 0
  private readonly hostStep: number
  private inQueue: Float32Array
  private inCount = 0
  private outQueue: Float32Array
  private outRead = 0
  private outWrite = 0
  private readonly refBlock = new Float32Array(AEC_BLOCK_SIZE)
  private readonly outBlock = new Float32Array(AEC_BLOCK_SIZE)
  private disposed = false

  constructor() {
    super()
    const rate = typeof sampleRate === 'number' && sampleRate > 0 ? sampleRate : 48_000
    this.hostStep = Math.max(1, Math.round((AEC_BLOCK_SIZE * rate) / AEC_SAMPLE_RATE))
    this.inQueue = new Float32Array(this.hostStep * 4)
    this.outQueue = new Float32Array(this.hostStep * 4)

    this.port.onmessage = ({ data }: MessageEvent<WorkletMessage>) => {
      if (!data || typeof data !== 'object') {
        return
      }

      if (data.type === 'refChunk') {
        this.enqueueRef(data.samples, data.delaySamples ?? 0, Boolean(data.append))
      } else if (data.type === 'clearRef') {
        this.clearFutureRef()
      } else if (data.type === 'dispose') {
        this.disposed = true
      }
    }
  }

  private enqueueRef(samples: Float32Array, delaySamples: number, append: boolean): void {
    if (!samples || samples.length === 0) {
      return
    }

    const clampedDelay = Math.max(0, Math.min(REF_RING_SIZE - AEC_BLOCK_SIZE - 1, delaySamples | 0))
    let start = this.refReadPos + clampedDelay

    // Snap contiguous streaming chunks onto refWriteHorizon when within one AEC block
    // so quantized 128-sample read steps never cause seam overlap or clock drift.
    if (
      (append || Math.abs(start - this.refWriteHorizon) <= AEC_BLOCK_SIZE) &&
      this.refWriteHorizon >= this.refReadPos &&
      this.refWriteHorizon - this.refReadPos < REF_RING_SIZE - AEC_BLOCK_SIZE
    ) {
      start = this.refWriteHorizon
    }

    const maxLen = Math.min(samples.length, REF_RING_SIZE - (start - this.refReadPos) - 1)

    for (let i = 0; i < maxLen; i += 1) {
      this.refRing[(start + i) & REF_RING_MASK] += samples[i]
    }

    const endPos = start + maxLen

    if (endPos > this.refWriteHorizon) {
      this.refWriteHorizon = endPos
    }
  }

  private clearFutureRef(): void {
    const clearLen = Math.min(REF_RING_SIZE, Math.max(0, this.refWriteHorizon - this.refReadPos))

    for (let i = 0; i < clearLen; i += 1) {
      this.refRing[(this.refReadPos + i) & REF_RING_MASK] = 0
    }

    this.refWriteHorizon = this.refReadPos
  }

  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    if (this.disposed) {
      return false
    }

    const input = inputs[0]?.[0]
    const output = outputs[0]?.[0]

    if (!input || !output) {
      return true
    }

    const n = input.length

    if (this.inCount + n > this.inQueue.length) {
      const next = new Float32Array((this.inCount + n) * 2)
      next.set(this.inQueue.subarray(0, this.inCount))
      this.inQueue = next
    }

    this.inQueue.set(input, this.inCount)
    this.inCount += n

    while (this.inCount >= this.hostStep) {
      const hostChunk = this.inQueue.subarray(0, this.hostStep)
      const mic16k = resampleToLength(hostChunk, AEC_BLOCK_SIZE)

      for (let i = 0; i < AEC_BLOCK_SIZE; i += 1) {
        const idx = (this.refReadPos + i) & REF_RING_MASK
        this.refBlock[i] = this.refRing[idx]
        this.refRing[idx] = 0
      }

      this.refReadPos += AEC_BLOCK_SIZE

      if (this.refReadPos > this.refWriteHorizon) {
        this.refWriteHorizon = this.refReadPos
      }

      const stats = this.aec.processBlock(mic16k, this.refBlock, this.outBlock)
      const cleaned = stats.refActive ? resampleToLength(this.outBlock, this.hostStep) : hostChunk

      const avail = this.outWrite - this.outRead

      if (this.outWrite + this.hostStep > this.outQueue.length) {
        if (avail > 0) {
          this.outQueue.copyWithin(0, this.outRead, this.outWrite)
        }

        this.outRead = 0
        this.outWrite = avail
      }

      if (this.outWrite + this.hostStep > this.outQueue.length) {
        const next = new Float32Array((this.outWrite + this.hostStep) * 2)
        next.set(this.outQueue.subarray(0, this.outWrite))
        this.outQueue = next
      }

      this.outQueue.set(cleaned, this.outWrite)
      this.outWrite += this.hostStep

      const rem = this.inCount - this.hostStep

      if (rem > 0) {
        this.inQueue.copyWithin(0, this.hostStep, this.inCount)
      }

      this.inCount = rem
    }

    const availOut = this.outWrite - this.outRead

    if (availOut >= n) {
      output.set(this.outQueue.subarray(this.outRead, this.outRead + n))
      this.outRead += n

      if (this.outRead === this.outWrite) {
        this.outRead = 0
        this.outWrite = 0
      }
    } else {
      output.fill(0)
    }

    return true
  }
}

registerProcessor('hermes-voice-reference-aec', VoiceReferenceAecProcessor)

export {}
