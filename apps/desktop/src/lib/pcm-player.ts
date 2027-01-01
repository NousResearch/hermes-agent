import { publishEchoReference } from './voice-reference-aec'

/**
 * Plays a voice's PCM chunks as one continuous sound. Every streamed voice path schedules through this.
 *
 * - The context runs at the stream's own rate (`openPcmContext`), so the browser resamples the whole output
 *   once. A buffer at another rate than its context is resampled on its own, which clicks at every join, so in
 *   such a context (the Webapp's shared one) the samples are resampled here, continuous across chunks.
 * - Chunks start on whole frames, end to end.
 * - A short chunk starts START_LEAD late, so the ones behind it may arrive late without a hole.
 * - A chunk too late to join plays after RESTART_LEAD: a second START_LEAD would only widen the hole.
 * - In a pause of the speech the player waits, once, until PAUSE_LEAD is in hand again: a stream barely faster
 *   than real time never builds that up by itself, and a longer pause is not heard as a hole. A chunk of
 *   LONG_CHUNK or more is itself the reserve and just joins.
 * - Where the sound does stop or restart, it fades over EDGE seconds instead of cutting the waveform.
 */

const EDGE = 0.005
const START_LEAD = 0.15
const PAUSE_LEAD = 0.3
/** A pause between phrases: quiet for this long. The silence inside a word (the closure of a p, t or k) is shorter. */
const PAUSE = 0.2
/** Quiet: under -50 dBFS, below the softest consonants. */
const QUIET_PEAK = 0.003
/** Nothing played for this long: what comes next is a new reply, not the rest of a word. */
const NEW_REPLY_AFTER = 0.5
/** A chunk this long is itself the buffer (a whole sentence): it only needs time to be scheduled. */
const LONG_CHUNK = 0.5
const LONG_CHUNK_LEAD = 0.05
/** The least notice the audio thread needs to start a source on time. */
const JOIN_MARGIN = 0.005
/** Wait after a chunk came too late to join. */
const RESTART_LEAD = 0.04
/** Time constant of a mute: 40 dB down after 7 ms, with no step in the waveform. */
const MUTE_FADE = 0.0015
/** Stopped sources and closed contexts end this much after their fade began. */
const STOP_AFTER = 0.02

export interface PlayedChunk {
  /** Context seconds. */
  at: number
  end: number
}

/** A context at the stream's own rate; the device's rate where the browser refuses that one. */
export function openPcmContext(sampleRate: number): AudioContext {
  try {
    return new AudioContext({ sampleRate })
  } catch {
    return new AudioContext()
  }
}

/** Mute or unmute without a click. An unmute waits for sound stopped in the same breath to be gone. */
export function fadeGain(context: AudioContext, { gain }: GainNode, to: 0 | 1): void {
  const now = context.currentTime
  gain.cancelScheduledValues(now)
  gain.setTargetAtTime(to, to ? now + STOP_AFTER : now, MUTE_FADE)
}

/** Int16 little-endian mono PCM as floats; an odd last byte is ignored. */
export function pcm16ToFloat32(bytes: Uint8Array): Float32Array {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const samples = new Float32Array(Math.floor(bytes.byteLength / 2))

  for (let index = 0; index < samples.length; index += 1) {
    samples[index] = view.getInt16(index * 2, true) / 32_768
  }

  return samples
}

const isSound = (sample: number) => Math.abs(sample) >= QUIET_PEAK

export class PcmPlayer {
  private readonly context: AudioContext
  private readonly output: AudioNode
  private readonly onDrained: () => void
  /** What the scheduled chunks play through, so `stop` can fade them and leave the next ones alone. */
  private bus: GainNode | null = null
  private readonly playing = new Set<AudioBufferSourceNode>()
  /** Fades out the last scheduled chunk, unless another one joins it first. */
  private tail: AudioBufferSourceNode | null = null
  /** End of what is scheduled, in context frames. */
  private head = 0
  private fadingUntil = 0
  /** Frames of the fade-in already played since the last (re)start: it may span several chunks. */
  private risen = 0
  /** Resampling carried across chunks: the last input sample, and the next position relative to the next chunk. */
  private previous = 0
  private position = 0
  /** Seconds of quiet at the end of what is scheduled. Counts from the first sound on, once per refill. */
  private quiet = -Infinity
  /** The next chunk begins a reply: late or not, it gets the start lead. */
  private startsReply = true

  constructor(context: AudioContext, output: AudioNode, onDrained: () => void = () => undefined) {
    this.context = context
    this.output = output
    this.onDrained = onDrained
    publishEchoReference(context, output)
  }

  /** Something is playing, or scheduled to. */
  get active(): boolean {
    return this.playing.size > 0
  }

  /** Context time at which everything scheduled has played. */
  get end(): number {
    return this.head / this.context.sampleRate
  }

  /** What comes next is a new reply. It still joins this one if that is playing. */
  endReply(): void {
    this.startsReply = true
  }

  /** Schedule samples after whatever is already scheduled; null when they are too few to play. */
  play(input: Float32Array, rate: number): null | PlayedChunk {
    const inPause = this.quietBefore(input, rate) >= PAUSE
    const isShort = input.length / rate < LONG_CHUNK
    const refill = inPause && isShort && this.end - this.context.currentTime < PAUSE_LEAD
    const joins = this.joins() && !refill

    if (!joins) {
      this.position = 0
      this.risen = 0
    }

    this.quiet = refill ? -Infinity : this.quietAfter(input, rate)
    const samples = rate === this.context.sampleRate ? input : this.resample(input, rate)

    if (!samples.length) {
      return null
    }

    const buffer = this.context.createBuffer(1, samples.length, this.context.sampleRate)
    const channel = buffer.getChannelData(0)
    const edge = Math.round(EDGE * this.context.sampleRate)
    channel.set(samples)

    for (let index = 0; this.risen < edge && index < channel.length; index += 1, this.risen += 1) {
      channel[index] *= this.risen / edge
    }

    const played = this.place(buffer, joins, inPause)
    const last = samples[samples.length - 1]

    if (last === 0) {
      return played
    }

    const fade = this.context.createBuffer(1, edge, this.context.sampleRate)
    fade.getChannelData(0).forEach((_, index, data) => (data[index] = last * (1 - (index + 1) / edge)))
    this.tail = this.start(fade, this.head)

    return played
  }

  /** Schedule an already decoded clip the same way. Its own edges are left as they are. */
  playBuffer(buffer: AudioBuffer): PlayedChunk {
    return this.place(buffer, this.joins())
  }

  private place(buffer: AudioBuffer, joins: boolean, inPause = false): PlayedChunk {
    const { currentTime, sampleRate } = this.context

    if (joins) {
      this.tail?.stop()
    } else {
      const lead = this.lead(buffer.duration, inPause)
      const faded = this.tail ? this.head + Math.round(EDGE * sampleRate) : this.head
      this.head = Math.max(faded, Math.ceil((currentTime + lead) * sampleRate))
    }

    this.tail = null
    this.startsReply = false
    const at = this.end
    const source = this.start(buffer, this.head)
    this.head += Math.round(buffer.duration * sampleRate)
    this.playing.add(source)

    source.onended = () => {
      this.playing.delete(source)

      if (!this.playing.size) {
        this.onDrained()
      }
    }

    return { at, end: this.end }
  }

  /** Silence and forget everything scheduled. The next chunk starts afresh. */
  stop(): void {
    const stopAt = this.context.currentTime + STOP_AFTER

    if (this.bus && this.active) {
      fadeGain(this.context, this.bus, 0)
      this.fadingUntil = stopAt
    }

    for (const source of [...this.playing, ...(this.tail ? [this.tail] : [])]) {
      source.onended = null
      source.stop(stopAt)
    }

    this.playing.clear()
    this.bus = null
    this.tail = null
    this.head = 0
    this.quiet = -Infinity
    this.startsReply = true
  }

  /** Stop, then close the context once the fade is out. */
  close(): void {
    this.stop()
    const close = () => void this.context.close().catch(() => undefined)

    if (this.fadingUntil > this.context.currentTime) {
      globalThis.setTimeout(close, STOP_AFTER * 1_000)
    } else {
      close()
    }
  }

  /** Stop for good in a context that lives on: once the fade is out, nothing of this player stays in it. */
  release(): void {
    const { bus } = this
    this.stop()

    if (bus) {
      globalThis.setTimeout(() => bus.disconnect(), STOP_AFTER * 1_000)
    }
  }

  private joins(): boolean {
    return this.end - this.context.currentTime > JOIN_MARGIN
  }

  /** How long a chunk that joins nothing waits. */
  private lead(duration: number, inPause: boolean): number {
    if (inPause && this.joins()) {
      return PAUSE_LEAD
    }

    if (inPause || this.startsReply || this.context.currentTime - this.end > NEW_REPLY_AFTER) {
      return duration < LONG_CHUNK ? START_LEAD : LONG_CHUNK_LEAD
    }

    return RESTART_LEAD
  }

  /** Seconds of quiet around the start of `input`. */
  private quietBefore(input: Float32Array, rate: number): number {
    const sound = input.findIndex(isSound)

    return this.quiet + (sound < 0 ? input.length : sound) / rate
  }

  private quietAfter(input: Float32Array, rate: number): number {
    const sound = input.findLastIndex(isSound)

    return sound < 0 ? this.quiet + input.length / rate : (input.length - 1 - sound) / rate
  }

  private start(buffer: AudioBuffer, frame: number): AudioBufferSourceNode {
    if (!this.bus) {
      this.bus = this.context.createGain()
      this.bus.connect(this.output)
    }

    const source = this.context.createBufferSource()
    source.buffer = buffer
    source.connect(this.bus)
    source.start(frame / this.context.sampleRate)

    return source
  }

  /** Linear, and continuous across chunks: only for a context at another rate than the stream's. */
  private resample(input: Float32Array, rate: number): Float32Array {
    const step = rate / this.context.sampleRate
    const length = Math.max(0, Math.floor((input.length - 1 - this.position) / step) + 1)
    const output = new Float32Array(length)

    for (let index = 0; index < length; index += 1) {
      const position = this.position + index * step
      const left = Math.floor(position)
      const from = left < 0 ? this.previous : input[left]
      output[index] = from + ((input[left + 1] ?? from) - from) * (position - left)
    }

    this.position += length * step - input.length
    this.previous = input[input.length - 1]

    return output
  }
}
