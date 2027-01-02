// Bundled as a separate worklet asset; these globals belong to AudioWorkletGlobalScope.
import { AEC_BLOCK_SIZE, AEC_SAMPLE_RATE, createPartitionedAec } from './voice-reference-aec-core'

declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort
}
declare const sampleRate: number
declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void

/** Each output sample is the mean of the input it spans. */
function shrink(input: Float32Array, output: Float32Array): void {
  const step = input.length / output.length

  for (let index = 0; index < output.length; index += 1) {
    const from = index * step
    const to = Math.min(input.length, from + step)
    let sum = 0

    for (let at = Math.floor(from); at < to; at += 1) {
      sum += input[at] * (Math.min(at + 1, to) - Math.max(at, from))
    }

    output[index] = sum / step
  }
}

/** Linear, and continuous with the block before, which ended on `previous`. */
function stretch(input: Float32Array, output: Float32Array, previous: number): void {
  const step = input.length / output.length

  for (let index = 0; index < output.length; index += 1) {
    const position = (index + 1) * step - 1
    const left = Math.floor(position)
    const from = left < 0 ? previous : input[left]
    output[index] = from + ((input[left + 1] ?? from) - from) * (position - left)
  }
}

/** Blocks with the voice playing between two reports of the coupling: ~100 ms. */
const REPORT_BLOCKS = 12

/**
 * Input 0 is the microphone, input 1 what the speakers play. Both are cut into the same blocks at the
 * context's rate, so they cannot drift apart, whatever that rate is. The output runs one block (8 ms) late.
 */
class VoiceReferenceAecProcessor extends AudioWorkletProcessor {
  private readonly aec = createPartitionedAec()
  private readonly mic = new Float32Array(Math.round((AEC_BLOCK_SIZE * sampleRate) / AEC_SAMPLE_RATE))
  private readonly reference = new Float32Array(this.mic.length)
  private readonly cleaned = new Float32Array(this.mic.length)
  private readonly mic16k = new Float32Array(AEC_BLOCK_SIZE)
  private readonly reference16k = new Float32Array(AEC_BLOCK_SIZE)
  private readonly cleaned16k = new Float32Array(AEC_BLOCK_SIZE)
  private cursor = 0
  private filtered = 0
  private stopped = false

  constructor() {
    super()
    this.port.onmessage = ({ data }: MessageEvent<'stop' | number>) =>
      data === 'stop' ? (this.stopped = true) : this.aec.hearRoom(data)
  }

  private cancel(): void {
    const previous = this.cleaned16k[AEC_BLOCK_SIZE - 1]
    shrink(this.mic, this.mic16k)
    shrink(this.reference, this.reference16k)

    if (this.aec.processBlock(this.mic16k, this.reference16k, this.cleaned16k)) {
      stretch(this.cleaned16k, this.cleaned, previous)
      this.filtered += 1

      if (this.filtered % REPORT_BLOCKS === 0) {
        this.port.postMessage(this.aec.coupling())
      }
    } else {
      this.cleaned.set(this.mic)
    }
  }

  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const mic = inputs[0]?.[0]
    const reference = inputs[1]?.[0]
    const output = outputs[0][0]

    for (let index = 0; index < output.length; index += 1) {
      output[index] = this.cleaned[this.cursor]
      this.mic[this.cursor] = mic?.[index] ?? 0
      this.reference[this.cursor] = reference?.[index] ?? 0
      this.cursor += 1

      if (this.cursor === this.mic.length) {
        this.cursor = 0
        this.cancel()
      }
    }

    return !this.stopped
  }
}

registerProcessor('hermes-voice-reference-aec', VoiceReferenceAecProcessor)

export {}
