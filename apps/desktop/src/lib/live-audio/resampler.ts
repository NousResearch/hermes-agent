/**
 * Streaming band-limited resampler for the live-voice capture path (any AudioContext rate -> 16 kHz).
 *
 * Why not decimate or linearly interpolate: Gemini Live's recogniser is fed 16 kHz PCM, and context rates
 * are 44.1 / 48 kHz (sometimes 96 kHz). Dropping samples or lerping folds everything above 8 kHz back into
 * the speech band as aliasing distortion (worst on sibilants).
 *
 * Design
 * - Each output sample m sits at absolute input position m * in / out. The position is tracked as an integer
 *   input index plus an integer remainder over `out` (no float accumulation), so output m depends only on
 *   the input samples around it and never on how the input was split into chunks (bit-identical).
 * - Kernel: windowed sinc, Blackman window, cutoff 0.475 * min(in, out) (7.6 kHz for 16 kHz out) and a
 *   transition band of about 1.2 kHz (Blackman: width ~ 5.5 / taps in cycles per sample), stopband ~ -74 dB.
 *   That gives 220 taps at 48 kHz and 204 taps at 44.1 kHz (440 at 96 kHz). Measured: flat to 0.01 dB up
 *   through 7 kHz, -6 dB at the 7.6 kHz cutoff, below -73 dB from 8.2 kHz and below -94 dB at 9.5 kHz.
 * - The sinc is sampled into a polyphase table of 256 fractional phases (plus a closing row so the last
 *   phase can interpolate), linearly interpolated per output. Every row is normalised to unit DC gain
 *   (taps sum to 1), and a convex mix of unit-sum rows is also unit-sum, so DC passes unchanged for any phase.
 * - The filter is symmetric around the output position (zero phase): it needs taps / 2 input samples of
 *   look-ahead. After N input samples in total, exactly ceil((N - taps / 2) * out / in) output samples
 *   have been produced (0 while N <= taps / 2): a fixed latency of taps / 2 input samples (2.3 ms at 48 kHz)
 *   behind the ideal floor(N * out / in).
 *   The first outputs see zeros before the stream start, so skip about one kernel when measuring levels.
 * - `inputRate === outputRate` is a plain copy (taps = 1, no filtering).
 */

export const LIVE_CAPTURE_RATE = 16_000

/** Cutoff as a fraction of the lower sample rate (95% of its Nyquist); 0.475 * 16 kHz = 7.6 kHz. */
const CUTOFF_RATIO = 0.475

/** Width of the transition band, which sets the kernel length. */
const TRANSITION_HZ = 1_200

/** Blackman window main-lobe width in cycles per sample is ~ BLACKMAN_TRANSITION / taps. */
const BLACKMAN_TRANSITION = 5.5

/** Fractional phases in the polyphase table; linear interpolation between them keeps the stopband below -90 dB. */
const PHASES = 256

/** Averages channels sample by sample; a single channel is copied. Reuses `out` when its length matches. */
export function downmixToMono(channels: readonly Float32Array[], out?: Float32Array): Float32Array {
  let length = channels.length > 0 ? channels[0]!.length : 0

  for (const channel of channels) {
    length = Math.min(length, channel.length)
  }

  const mono = out && out.length === length ? out : new Float32Array(length)
  const scale = channels.length > 0 ? 1 / channels.length : 0

  for (let i = 0; i < length; i += 1) {
    let sum = 0

    for (const channel of channels) {
      sum += channel[i]!
    }

    mono[i] = sum * scale
  }

  return mono
}

function blackman(x: number): number {
  return 0.42 + 0.5 * Math.cos(Math.PI * x) + 0.08 * Math.cos(2 * Math.PI * x)
}

function normalizedSinc(x: number): number {
  return x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)
}

/**
 * Row p holds the kernel for an output at fractional position p / PHASES after the input sample `n0`;
 * column k weights input sample n0 - (half - 1) + k. Rows are normalised to unit sum.
 */
function buildPolyphaseTable(inputRate: number, cutoffHz: number, taps: number): Float32Array {
  const half = taps / 2
  const cutoff = cutoffHz / inputRate
  const table = new Float32Array((PHASES + 1) * taps)
  const row = new Float64Array(taps)

  for (let p = 0; p <= PHASES; p += 1) {
    const frac = p / PHASES
    let sum = 0

    for (let k = 0; k < taps; k += 1) {
      const distance = frac + (half - 1) - k
      const value = 2 * cutoff * normalizedSinc(2 * cutoff * distance) * blackman(distance / half)

      row[k] = value
      sum += value
    }

    for (let k = 0; k < taps; k += 1) {
      table[p * taps + k] = row[k]! / sum
    }
  }

  return table
}

function assertRate(name: string, rate: number): void {
  if (!Number.isInteger(rate) || rate <= 0) {
    throw new RangeError(`${name} must be a positive integer sample rate, got ${rate}`)
  }
}

export class StreamingDownsampler {
  readonly inputRate: number
  readonly outputRate: number
  readonly taps: number
  readonly cutoffHz: number

  private readonly half: number
  private readonly table: Float32Array
  /** Unconsumed input; index 0 is the input sample `half - 1` before the next output's integer position. */
  private buffer: Float32Array
  private buffered: number
  /** Integer input position (buffer index) of the next output and its remainder over `outputRate`. */
  private position: number
  private remainder = 0

  constructor(inputRate: number, outputRate: number = LIVE_CAPTURE_RATE) {
    assertRate('inputRate', inputRate)
    assertRate('outputRate', outputRate)

    this.inputRate = inputRate
    this.outputRate = outputRate

    if (inputRate === outputRate) {
      this.taps = 1
      this.cutoffHz = inputRate / 2
      this.half = 0
      this.table = new Float32Array(0)
      this.buffer = new Float32Array(0)
      this.buffered = 0
      this.position = 0

      return
    }

    this.cutoffHz = CUTOFF_RATIO * Math.min(inputRate, outputRate)
    this.half = Math.ceil((BLACKMAN_TRANSITION * inputRate) / TRANSITION_HZ / 2)
    this.taps = this.half * 2
    this.table = buildPolyphaseTable(inputRate, this.cutoffHz, this.taps)
    this.buffer = new Float32Array(this.taps * 4)
    this.buffered = this.half - 1
    this.position = this.half - 1
  }

  /** Resamples one chunk; the result is a fresh array (safe to transfer) that may be empty. */
  process(input: Float32Array): Float32Array {
    if (this.inputRate === this.outputRate) {
      return input.slice()
    }

    const { half, taps, table, inputRate, outputRate } = this
    const end = this.buffered + input.length

    if (end > this.buffer.length) {
      const grown = new Float32Array(Math.max(end, this.buffer.length * 2))

      grown.set(this.buffer.subarray(0, this.buffered))
      this.buffer = grown
    }

    this.buffer.set(input, this.buffered)
    this.buffered = end

    const buffer = this.buffer
    // An output at integer position q needs input up to q + half, so look-ahead L positions remain.
    const lookahead = end - this.position - half
    const count = lookahead > 0 ? Math.ceil((lookahead * outputRate - this.remainder) / inputRate) : 0
    const output = new Float32Array(count)
    let position = this.position
    let remainder = this.remainder

    for (let m = 0; m < count; m += 1) {
      const scaled = remainder * PHASES
      const phase = Math.floor(scaled / outputRate)
      const mix = (scaled - phase * outputRate) / outputRate
      const near = phase * taps
      const far = near + taps
      const start = position - (half - 1)
      let sum = 0

      for (let k = 0; k < taps; k += 1) {
        const a = table[near + k]!

        sum += buffer[start + k]! * (a + mix * (table[far + k]! - a))
      }

      output[m] = sum

      const advanced = remainder + inputRate
      const step = Math.floor(advanced / outputRate)

      position += step
      remainder = advanced - step * outputRate
    }

    // Keep only what the next output can still read: from (half - 1) before its position onward.
    const keepFrom = position - (half - 1)

    buffer.copyWithin(0, keepFrom, end)
    this.buffered = end - keepFrom
    this.position = half - 1
    this.remainder = remainder

    return output
  }

  /** Forgets all history; the next chunk starts a new stream (leading zeros, phase 0). */
  reset(): void {
    this.buffer.fill(0)
    this.buffered = Math.max(0, this.half - 1)
    this.position = this.buffered
    this.remainder = 0
  }
}
