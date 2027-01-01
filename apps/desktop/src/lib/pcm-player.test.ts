// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { GeminiLiveSession } from './gemini-live'
import { base64FromBytes } from './live-pcm'
import { openPcmContext, pcm16ToFloat32, PcmPlayer } from './pcm-player'
import { RenderingAudioContext } from './pcm-player.fixture'
import { RealtimePlayback } from './realtime-socket-playback'
import { openClientDirectSpeechSession } from './voice-direct-speech'

const RATE = 24_000
const TONE = 442.5
const wire = vi.hoisted(() => ({ chunks: [] as Uint8Array[] }))

vi.mock('./voice-client-direct', async importOriginal => ({
  ...(await importOriginal<object>()),
  directPcmSampleRate: () => 24_000,
  directTtsStreamsPcm: () => true,
  streamSpeechClientDirect: async function* () {
    yield* wire.chunks
  }
}))

/** A tone as a provider's int16 PCM, cut into chunks. */
function tone(seconds: number, chunkBytes: number): Uint8Array[] {
  const pcm = Int16Array.from({ length: seconds * RATE }, (_, i) => 16_000 * Math.sin((2 * Math.PI * TONE * i) / RATE))
  const bytes = new Uint8Array(pcm.buffer)

  return Array.from({ length: Math.ceil(bytes.length / chunkBytes) }, (_, i) =>
    bytes.slice(i * chunkBytes, (i + 1) * chunkBytes)
  )
}

/** How far the sound is from a clean tone at its worst sample: a click, a step or a hole's edge. */
function worstStep(sound: Float32Array, rate: number): number {
  const turn = 2 * Math.cos((2 * Math.PI * TONE) / rate)
  let worst = 0

  for (let i = 2; i < sound.length; i += 1) {
    worst = Math.max(worst, Math.abs(sound[i] - turn * sound[i - 1] + sound[i - 2]))
  }

  return worst
}

/** The same, without the fade-out at the very end. */
function worstJoin(sound: Float32Array, rate: number): number {
  return worstStep(sound.slice(0, sound.findLastIndex(sample => sample !== 0) - rate / 100), rate)
}

/** Silence inside the sound, in ms. */
function longestHole(sound: Float32Array, rate: number): number {
  const heard = [...sound.keys()].filter(i => Math.abs(sound[i]) > 1e-3)

  return Math.max(...heard.slice(1).map((at, i) => at - heard[i])) * (1_000 / rate)
}

beforeEach(() => void vi.stubGlobal('AudioContext', RenderingAudioContext))
afterEach(() => void vi.unstubAllGlobals())

describe('streamed speech on a 48 kHz device', () => {
  // 64 samples a chunk is 375 joins a second: their clicks were a 375 Hz beep (#175521).
  it.each([1_297, 128])('has no click where chunks of %i bytes meet', async chunkBytes => {
    wire.chunks = tone(0.4, chunkBytes)

    const session = openClientDirectSpeechSession({ provider: 'openai' } as never, {
      onFailure: vi.fn(),
      onFirstAudio: vi.fn(),
      output: context => context.destination,
      sounding: vi.fn(),
      track: () => () => undefined
    })

    session.append('One sentence to speak.')
    session.finish()
    await vi.waitFor(() => expect(longestHole(RenderingAudioContext.latest.render(1), 1)).toBeGreaterThan(0))
    await new Promise(resolve => setTimeout(resolve, 20))

    const { sampleRate } = RenderingAudioContext.latest
    expect(worstJoin(RenderingAudioContext.latest.render(1), sampleRate)).toBeLessThan(0.004)
  })
})

describe('live voice on a jittery network', () => {
  const players: Array<[string, () => (chunk: Uint8Array) => void]> = [
    [
      'Gemini Live',
      () => {
        const session = new GeminiLiveSession({ onClosed: vi.fn(), onDelegation: vi.fn(), onError: vi.fn() }, null)

        return chunk => session['playPcm'](base64FromBytes(chunk))
      }
    ],
    [
      'the WebSocket engines',
      () => {
        const playback = new RealtimePlayback(() => undefined)

        return chunk => playback.play(base64FromBytes(chunk), 'item', 0)
      }
    ]
  ]

  /** Real-time 100 ms chunks, the sixth arriving `lateMs` late. */
  const hear = (play: (chunk: Uint8Array) => void, lateMs: number) => {
    tone(1, 4_800).forEach((chunk, i) => {
      if (i > 0) {
        // The ones behind the late chunk cannot overtake it.
        RenderingAudioContext.latest.currentTime = Math.max(i / 10, i < 5 ? 0 : 0.5 + lateMs / 1_000)
      }

      play(chunk)
    })

    return RenderingAudioContext.latest.render(2)
  }

  it.each(players)('%s plays through a chunk that is 100 ms late', (_name, open) => {
    const sound = hear(open(), 100)
    expect(longestHole(sound, RATE)).toBeLessThan(1)
    expect(worstJoin(sound, RATE)).toBeLessThan(0.004)
  })

  // Packets of 250 ms arriving up to 390 ms apart, as measured in #173515.
  it.each([
    [121, 0],
    [140, 0],
    [200, 90]
  ])('a 250 ms packet that is %i ms late leaves a hole of at most %i ms', (lateMs, holeMs) => {
    for (const [, open] of players) {
      const play = open()
      play(tone(0.25, 12_000)[0])
      RenderingAudioContext.latest.currentTime = 0.25 + lateMs / 1_000
      play(tone(0.25, 12_000)[0])
      expect(longestHole(RenderingAudioContext.latest.render(1), RATE)).toBeLessThan(holeMs + 1)
    }
  })

  it.each(players)('%s fades around a hole it cannot avoid', (_name, open) => {
    const sound = hear(open(), 400)
    expect(longestHole(sound, RATE)).toBeGreaterThan(100)
    expect(worstStep(sound, RATE)).toBeLessThan(0.06)
  })
})

describe('quiet parts of the speech', () => {
  const quiet = (seconds: number) => new Float32Array(seconds * RATE)
  const loud = (seconds: number) => new Float32Array(seconds * RATE).fill(0.2)

  /** Chunks of `size` samples, all at once or `paced` in real time: when it starts, and the silence added after that. */
  const added = (parts: Float32Array[], size: number, paced = false) => {
    const context = new RenderingAudioContext({ sampleRate: RATE })
    const player = new PcmPlayer(context as unknown as AudioContext, context.destination as AudioNode)
    const input = Float32Array.from(parts.flatMap(part => [...part]))
    let first = Infinity

    for (let from = 0; from < input.length; from += size) {
      context.currentTime = paced ? from / RATE : 0
      first = Math.min(first, player.play(input.subarray(from, from + size), RATE)!.at)
    }

    return { first, pauses: player.end - first - input.length / RATE }
  }

  it.each([64, 240, 648, 2_400, 6_000])(
    'delay neither the first word nor the middle of one (%i samples a chunk)',
    size => {
      const word = [quiet(0.054), loud(0.027), quiet(0.08), loud(0.1), quiet(0.12), loud(0.1)]

      for (const paced of [false, true]) {
        const { first, pauses } = added(word, size, paced)
        expect(first).toBeCloseTo(0.15, 3)
        expect(pauses).toBeCloseTo(0, 3)
      }
    }
  )

  it('refill the reserve once, in a pause between phrases', () => {
    const { pauses } = added([loud(0.5), quiet(0.6), loud(0.5)], 240, true)
    expect(pauses).toBeCloseTo(0.15, 2)
  })

  // Edge and other voices that do not stream send a sentence as one message, with the pause inside it.
  it.each([
    ['a whole sentence is its own reserve and joins', 0.51, 0],
    ['a shorter chunk refills it', 0.49, 0.25]
  ])('with 50 ms left in a pause, %s', (_name, seconds, waits) => {
    const context = new RenderingAudioContext({ sampleRate: RATE })
    const player = new PcmPlayer(context as unknown as AudioContext, context.destination as AudioNode)
    const { end } = player.play(Float32Array.from([...loud(0.6), ...quiet(0.35)]), RATE)!
    context.currentTime = end - 0.05
    expect(player.play(Float32Array.from([...quiet(0.05), ...loud(seconds - 0.05)]), RATE)!.at - end).toBeCloseTo(
      waits,
      3
    )
  })
})

describe('a live reply after the previous one', () => {
  const chunk = tone(0.1, 4_800)[0]
  const audio = { inlineData: { data: base64FromBytes(chunk), mimeType: 'audio/pcm;rate=24000' } }

  const engines: Array<[string, () => { finish: () => void; play: () => void }]> = [
    [
      'Gemini Live',
      () => {
        const session = new GeminiLiveSession({ onClosed: vi.fn(), onDelegation: vi.fn(), onError: vi.fn() }, null)

        return {
          finish: () => session['handleServerContent']({ turnComplete: true }),
          play: () => session['handleServerContent']({ modelTurn: { parts: [audio] } })
        }
      }
    ],
    [
      'the WebSocket engines',
      () => {
        const playback = new RealtimePlayback(() => undefined)
        let item = 0

        return { finish: () => (item += 1), play: () => playback.play(audio.inlineData.data, `item_${item}`, 0) }
      }
    ],
    [
      'the WebSocket engines without item ids',
      () => {
        const playback = new RealtimePlayback(() => undefined)

        return { finish: () => playback.endReply(), play: () => playback.play(audio.inlineData.data, '', 0) }
      }
    ]
  ]

  // The first reply plays from 150 to 250 ms.
  it.each(engines)('%s: has the full start reserve once that one has drained, and joins it before', (_name, open) => {
    for (const [arrives, hole] of [
      [0.3, 200],
      [0.2, 0]
    ]) {
      const { finish, play } = open()
      play()
      finish()
      RenderingAudioContext.latest.currentTime = arrives
      play()
      expect(Math.abs(longestHole(RenderingAudioContext.latest.render(1), RATE) - hole)).toBeLessThan(6)
    }
  })
})

it('stays continuous in a context that cannot run at the stream rate', () => {
  const context = new RenderingAudioContext({ sampleRate: 44_100 }) as unknown as AudioContext
  const player = new PcmPlayer(context, context.destination)
  tone(0.4, 1_296).forEach(chunk => player.play(pcm16ToFloat32(chunk), RATE))
  expect(worstJoin(RenderingAudioContext.latest.render(1), 44_100)).toBeLessThan(0.004)
  expect(player.end).toBeCloseTo(0.55, 2)
  expect(openPcmContext(RATE).sampleRate).toBe(RATE)
})
