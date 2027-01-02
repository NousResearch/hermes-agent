import { vi } from 'vitest'

import { fakeGainParam } from './pcm-player.fixture'

const QUANTUM = 128
/** Speaker to microphone: the direct sound after 75 ms, then the room (seconds, gain). */
const ROOM = [
  [0.075, 0.55],
  [0.077, -0.28],
  [0.082, 0.22],
  [0.09, -0.16],
  [0.104, 0.11],
  [0.121, -0.07]
] as const

type Ctor = new () => { process: (inputs: Float32Array[][], outputs: Float32Array[][]) => boolean }

const processors = new Map<string, Ctor>()
/** The port the next processor is born with. */
let port: object = {}

/** A voice-like sound: harmonics that come and go in syllables. */
export function speech(seconds: number, rate: number, pitch: number, syllablesPerSecond: number, gain = 0.42) {
  let seed = Math.round(pitch * 1_337)

  return Float32Array.from({ length: Math.round(seconds * rate) }, (_, i) => {
    const t = i / rate
    const phase = 2 * Math.PI * pitch * t + 20 * Math.sin(2 * Math.PI * 1.4 * t)
    seed = (seed * 1_664_525 + 1_013_904_223) >>> 0
    const tones = 0.45 * Math.sin(phase) + 0.3 * Math.sin(2.7 * phase) + 0.18 * Math.sin(5.1 * phase)

    return gain * (0.55 + 0.45 * Math.sin(2 * Math.PI * syllablesPerSecond * t)) * (tones + 0.1 * (seed / 2 ** 31 - 1))
  })
}

/** Loudness in dBFS. */
export function loudness(samples: ArrayLike<number>): number {
  return 10 * Math.log10(Array.from(samples).reduce((sum, sample) => sum + sample * sample, 1e-12) / samples.length)
}

/** What a capture delivers for one quantum. */
interface Sound {
  read: (frame: number) => Float32Array
}

class Node {
  readonly feeds = new Set<Node>()
  sources: Array<{ from: Node; input: number }> = []
  private renderedAt = -1
  private channels: Float32Array[] = []

  constructor(
    readonly context: Context,
    private readonly compute: (node: Node, frame: number) => Float32Array[]
  ) {}

  connect(to: Node, _output = 0, input = 0) {
    this.feeds.add(to)
    to.sources.push({ from: this, input })

    return to
  }

  disconnect(to?: Node) {
    for (const fed of to ? [to] : this.feeds) {
      fed.sources = fed.sources.filter(({ from }) => from !== this)
      this.feeds.delete(fed)
    }
  }

  pull(frame: number): Float32Array[] {
    if (this.renderedAt !== frame) {
      this.renderedAt = frame
      this.channels = this.compute(this, frame)
    }

    return this.channels
  }

  /** What is connected to one input, mixed down to mono. */
  mix(frame: number, input = 0): Float32Array {
    const mixed = new Float32Array(QUANTUM)

    for (const source of this.sources) {
      const [samples] = source.input === input ? source.from.pull(frame) : []
      samples?.forEach((sample, i) => (mixed[i] += sample))
    }

    return mixed
  }
}

class Context extends EventTarget {
  state = 'running'
  readonly roots: Node[] = []
  readonly destination = new Node(this, (node, frame) => [node.mix(frame)])
  readonly audioWorklet = { addModule: async () => undefined }

  constructor(readonly world: World) {
    super()
    this.roots.push(this.destination)
    world.contexts.push(this)
  }

  get sampleRate() {
    return this.world.rate
  }

  get currentTime() {
    return (this.world.frame * QUANTUM) / this.world.rate
  }

  resume = async () => undefined
  close = async () => void (this.state = 'closed')

  createGain() {
    const gain = fakeGainParam()

    return Object.assign(new Node(this, (node, frame) => [node.mix(frame).map(sample => sample * gain.value)]), {
      gain
    })
  }

  createBuffer(_channels: number, length: number, sampleRate: number) {
    const samples = new Float32Array(length)

    return { duration: length / sampleRate, getChannelData: () => samples, length, sampleRate }
  }

  createBufferSource() {
    let from = Infinity
    let until = Infinity

    const started = {
      buffer: null as AudioBuffer | null,
      onended: null as (() => void) | null,
      start: (at = 0) => void (from = Math.max(this.world.frame * QUANTUM, Math.round(at * this.sampleRate))),
      stop: (at = 0) => void (until = Math.round(at * this.sampleRate))
    }

    const source: Node & typeof started = Object.assign(
      new Node(this, (_node, frame) => {
        const samples = source.buffer!.getChannelData(0)
        const at = frame * QUANTUM - from

        if (at >= samples.length) {
          source.onended?.()
          source.onended = null
        }

        return [Float32Array.from({ length: QUANTUM }, (_, i) => (from + at + i < until ? (samples[at + i] ?? 0) : 0))]
      }),
      started
    )

    return source
  }

  createMediaStreamSource(stream: Sound) {
    return new Node(this, (_node, frame) => [stream.read(frame)])
  }

  createMediaStreamDestination() {
    // A stream hands over what was rendered a moment ago, whichever context runs first.
    let now: Float32Array = new Float32Array(QUANTUM)
    let before = now
    let at = -1

    const node = new Node(this, (self, frame) => {
      before = now
      now = self.mix(frame)
      at = frame

      return []
    })

    this.roots.push(node)

    // A world that no longer runs is silent.
    const read = (frame: number) => (at === frame ? before : at === frame - 1 ? now : new Float32Array(QUANTUM))

    return Object.assign(node, { stream: { read } })
  }

  createChannelMerger(channels: number) {
    return new Node(this, (node, frame) => Array.from({ length: channels }, (_, input) => node.mix(frame, input)))
  }

  createScriptProcessor(size: number, channels: number) {
    const held = Array.from({ length: channels }, () => new Float32Array(size))
    let filled = 0

    const node = Object.assign(
      new Node(this, (self, frame) => {
        const input = self.sources[0]?.from.pull(frame) ?? []
        held.forEach((buffer, channel) => buffer.set(input[channel] ?? new Float32Array(QUANTUM), filled))
        filled = (filled + QUANTUM) % size

        if (filled === 0) {
          node.onaudioprocess?.({ inputBuffer: { getChannelData: channel => held[channel].slice() } })
        }

        return [new Float32Array(QUANTUM)]
      }),
      {
        onaudioprocess: null as
          | ((event: { inputBuffer: { getChannelData: (channel: number) => Float32Array } }) => void)
          | null
      }
    )

    return node
  }
}

/**
 * Web Audio without a device: the real capture, playback and worklet code runs on one clock that `advance`
 * moves. Every context runs at the device's rate, and what they play reaches the microphones through a room.
 */
export class World {
  frame = 0
  readonly contexts: Context[] = []
  private readonly played: Float32Array
  private readonly user: Float32Array
  /** Worklets whose next block throws. */
  private readonly broken = new Set<string>()

  private constructor(
    readonly rate: number,
    seconds: number
  ) {
    this.played = new Float32Array(seconds * rate)
    this.user = new Float32Array(seconds * rate)
  }

  /** Call under fake timers: they move with the sound. */
  static async open({ rate = 48_000, seconds = 20 } = {}): Promise<World> {
    const world = new World(rate, seconds)

    vi.stubGlobal('sampleRate', rate)
    vi.stubGlobal('currentFrame', 0)
    vi.stubGlobal('registerProcessor', (name: string, processor: Ctor) => processors.set(name, processor))
    vi.stubGlobal(
      'AudioWorkletProcessor',
      class {
        port = port
      }
    )
    await import('./voice-level-processor')
    await import('./voice-reference-aec-processor')
    vi.stubGlobal(
      'AudioContext',
      class extends Context {
        constructor() {
          super(world)
        }
      }
    )
    vi.stubGlobal(
      'AudioWorkletNode',
      class extends Node {
        onprocessorerror: (() => void) | null = null
        port: { onmessage: ((event: { data: unknown }) => void) | null } & object

        constructor(context: Context, name: string, options: AudioWorkletNodeOptions) {
          const inside = {
            onmessage: null as ((event: { data: unknown }) => void) | null,
            postMessage: (data: unknown) => outside.onmessage?.({ data })
          }
          const outside = {
            close: () => undefined,
            onmessage: null as ((event: { data: unknown }) => void) | null,
            postMessage: (data: unknown) => inside.onmessage?.({ data })
          }
          port = inside
          const processor = new (processors.get(name)!)()
          let alive = true

          super(context, (node, frame) => {
            const output = new Float32Array(QUANTUM)

            const inputs = Array.from({ length: options.numberOfInputs ?? 1 }, (_, input) =>
              node.sources.some(source => source.input === input) ? [node.mix(frame, input)] : []
            )

            try {
              if (world.broken.has(name)) {
                throw new Error('worklet crashed')
              }

              alive &&= processor.process(inputs, [[output]])
            } catch {
              alive = false
              this.onprocessorerror?.()
            }

            return [alive ? output : new Float32Array(QUANTUM)]
          })
          this.port = outside
        }
      }
    )

    return world
  }

  /** The user says `sound` from now on. */
  say(sound: Float32Array) {
    this.user.set(sound, this.frame * QUANTUM)
  }

  crash(worklet: string) {
    this.broken.add(worklet)
  }

  /** What a microphone hears: the user, and as much of the speakers as `echo` lets through (0: headphones). */
  hear(at: number, echo: number): number {
    return ROOM.reduce(
      (sum, [delay, gain]) => sum + echo * gain * (this.played[at - Math.round(delay * this.rate)] ?? 0),
      this.user[at]
    )
  }

  /** A capture the browser's own echo canceller does nothing for, or (`slip`) one it keeps free of the
   *  voice except from one second to another, when a garbled rest of it comes through. */
  microphone({ echo = 1, echoCancellation = true, slip = null as [number, number] | null } = {}) {
    const track = Object.assign(new EventTarget(), {
      enabled: true,
      getSettings: () => ({ echoCancellation }),
      readyState: 'live',
      stop: () => void (track.readyState = 'ended')
    })

    const read = (frame: number) => {
      const second = (frame * QUANTUM) / this.rate
      const heard = slip && (second < slip[0] || second >= slip[1]) ? 0 : echo

      return Float32Array.from({ length: QUANTUM }, (_, i) =>
        track.readyState === 'live'
          ? this.hear(frame * QUANTUM + i, heard) * (slip && Math.sin((frame * QUANTUM + i) ** 2) < 0 ? -1 : 1)
          : 0
      )
    }

    return { getAudioTracks: () => [track], getTracks: () => [track], read } as unknown as MediaStream
  }

  async advance(seconds: number) {
    const until = this.frame + Math.round((seconds * this.rate) / QUANTUM)

    while (this.frame < until) {
      vi.stubGlobal('currentFrame', this.frame * QUANTUM)

      for (const context of this.contexts.filter(({ state }) => state === 'running')) {
        context.roots.forEach(root => root.pull(this.frame))
        const [heard] = context.destination.pull(this.frame)
        heard.forEach((sample, i) => (this.played[this.frame * QUANTUM + i] += sample))
      }

      this.frame += 1

      if (this.frame % 4 === 0) {
        await vi.advanceTimersByTimeAsync((4 * QUANTUM * 1_000) / this.rate)
      }
    }
  }
}
