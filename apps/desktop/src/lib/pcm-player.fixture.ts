/** A GainNode's `gain` for fake AudioContexts: a fade lands at once. */
export const fakeGainParam = (value = 1) => ({
  value,
  cancelScheduledValues() {},
  setTargetAtTime(next: number) {
    this.value = next
  }
})

interface RenderedSource {
  buffer: AudioBuffer | null
  from: number
  until: number
}

/**
 * An AudioContext whose clock the test moves and whose sound it reads back. A buffer at another rate than the
 * context is interpolated on its own and holds its last sample, as browsers do. Gains are not rendered.
 */
export class RenderingAudioContext {
  static latest: RenderingAudioContext
  readonly sampleRate: number
  readonly destination = {}
  readonly state = 'running'
  currentTime = 0
  private readonly sources: RenderedSource[] = []

  constructor(options?: { sampleRate?: number }) {
    this.sampleRate = options?.sampleRate ?? 48_000
    RenderingAudioContext.latest = this
  }

  createGain = () => ({ connect() {}, disconnect() {}, gain: fakeGainParam() })
  close = async () => undefined
  resume = async () => undefined

  createBuffer(_channels: number, length: number, sampleRate: number) {
    const samples = new Float32Array(length)

    return { duration: length / sampleRate, getChannelData: () => samples, length, sampleRate }
  }

  createBufferSource() {
    const sources = this.sources

    return {
      buffer: null as AudioBuffer | null,
      from: Infinity,
      until: Infinity,
      onended: null,
      connect() {},
      start(at: number) {
        this.from = at
        sources.push(this)
      },
      stop(at = 0) {
        this.until = at
      }
    }
  }

  render(seconds: number): Float32Array {
    const output = new Float32Array(Math.ceil(seconds * this.sampleRate))

    for (const { buffer, from, until } of this.sources) {
      const input = buffer!.getChannelData(0)
      const first = from * this.sampleRate

      for (let frame = Math.ceil(first - 1e-6); frame < Math.min(output.length, until * this.sampleRate); frame += 1) {
        const position = Math.max(0, ((frame - first) * buffer!.sampleRate) / this.sampleRate)
        const left = Math.floor(position + 1e-6)

        if (left >= input.length) {
          break
        }

        output[frame] += input[left] + ((input[left + 1] ?? input[left]) - input[left]) * (position - left)
      }
    }

    return output
  }
}
