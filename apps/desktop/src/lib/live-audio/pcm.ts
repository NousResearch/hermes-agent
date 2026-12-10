// PCM16 little-endian helpers for Gemini Live. Dependency-free on purpose: the capture
// worklet bundles this module, and AudioWorkletGlobalScope has no '@/' alias to lean on.

/** 20 ms at the 16 kHz capture rate; Gemini Live accepts any chunking, but 20 ms keeps uplink latency flat. */
export const LIVE_FRAME_SAMPLES = 320

const BYTES_PER_SAMPLE = 2
const BASE64_CHUNK_SIZE = 0x8000
const DEFAULT_PCM_RATE = 24_000
const PCM_MIME = /^audio\/pcm\s*(?:;|$)/i
const PCM_RATE_PARAM = /;\s*rate\s*=\s*(\d+)/i

// Asymmetric scale so +1.0 maps to 32767 and -1.0 to -32768 without wrapping.
function sampleToInt16(sample: number): number {
  if (Number.isNaN(sample)) {
    return 0
  }

  const clamped = Math.max(-1, Math.min(1, sample))

  return Math.round(clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff)
}

function writeInt16le(view: DataView, index: number, sample: number): void {
  view.setInt16(index * BYTES_PER_SAMPLE, sampleToInt16(sample), true)
}

export function floatToPcm16le(samples: Float32Array): ArrayBuffer {
  const buffer = new ArrayBuffer(samples.length * BYTES_PER_SAMPLE)
  const view = new DataView(buffer)

  for (let index = 0; index < samples.length; index += 1) {
    writeInt16le(view, index, samples[index]!)
  }

  return buffer
}

/** Whole samples only; a trailing odd byte is ignored (see Pcm16ByteAligner for streams). */
export function pcm16leToFloat(bytes: ArrayBuffer | Uint8Array): Float32Array {
  const view =
    bytes instanceof Uint8Array ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength) : new DataView(bytes)

  const count = Math.floor(view.byteLength / BYTES_PER_SAMPLE)
  const out = new Float32Array(count)

  for (let index = 0; index < count; index += 1) {
    const value = view.getInt16(index * BYTES_PER_SAMPLE, true)

    out[index] = value < 0 ? value / 0x8000 : value / 0x7fff
  }

  return out
}

// Chunked because String.fromCharCode(...bytes) overflows the call stack on a few hundred KB.
export function bytesToBase64(bytes: Uint8Array): string {
  let binary = ''

  for (let offset = 0; offset < bytes.length; offset += BASE64_CHUNK_SIZE) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + BASE64_CHUNK_SIZE))
  }

  return btoa(binary)
}

export function base64ToBytes(base64: string): Uint8Array {
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index)
  }

  return bytes
}

/** Re-chunks arbitrary float input into exact 320-sample (640-byte) PCM16LE frames, carrying the remainder. */
export class Pcm16Framer {
  private readonly frame = new DataView(new ArrayBuffer(LIVE_FRAME_SAMPLES * BYTES_PER_SAMPLE))
  private filled = 0

  push(samples: Float32Array): ArrayBuffer[] {
    const frames: ArrayBuffer[] = []

    for (let index = 0; index < samples.length; index += 1) {
      writeInt16le(this.frame, this.filled, samples[index]!)
      this.filled += 1

      if (this.filled === LIVE_FRAME_SAMPLES) {
        frames.push(this.frame.buffer.slice(0))
        this.filled = 0
      }
    }

    return frames
  }

  reset(): void {
    this.filled = 0
  }
}

/**
 * Network chunks may split a 16-bit sample. Holds the odd trailing byte until the next chunk of the
 * same turn so the PCM stays sample-aligned; the owner resets it wherever the stream discontinues
 * (turnComplete, replyPaused, interrupted, rate change, close).
 */
export class Pcm16ByteAligner {
  private carry: null | number = null

  push(bytes: Uint8Array): Uint8Array {
    let input = bytes

    if (this.carry !== null && bytes.length > 0) {
      input = new Uint8Array(bytes.length + 1)
      input[0] = this.carry
      input.set(bytes, 1)
      this.carry = null
    }

    if (input.length % BYTES_PER_SAMPLE === 0) {
      return input
    }

    this.carry = input[input.length - 1]!

    return input.subarray(0, input.length - 1)
  }

  reset(): void {
    this.carry = null
  }
}

/** Sample rate of an `audio/pcm` MIME type; `null` for any other type. A missing rate falls back to Gemini's 24 kHz output. */
export function pcmRateFromMime(mimeType: string, fallback: number = DEFAULT_PCM_RATE): null | number {
  const mime = mimeType.trim()

  if (!PCM_MIME.test(mime)) {
    return null
  }

  const rate = Number(PCM_RATE_PARAM.exec(mime)?.[1])

  return rate > 0 ? rate : fallback
}
