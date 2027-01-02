// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { GeminiLiveSession } from './gemini-live'
import { base64FromBytes, float32ToPcm16 } from './live-pcm'
import { PcmPlayer } from './pcm-player'
import { openRealtimeMic } from './realtime-socket-mic'
import { RealtimePlayback } from './realtime-socket-playback'
import { monitorSpeechDuringPlayback } from './voice-barge-in'
import { isVoiceReplyAudible, silenceVoicePlayback, startSpeechStream, stopVoicePlayback } from './voice-playback'
import { openEchoFilter } from './voice-reference-aec'
import { AEC_BLOCK_SIZE, AEC_SAMPLE_RATE, createPartitionedAec } from './voice-reference-aec-core'
import { loudness, speech, World } from './voice-reference-aec.fixture'
import { createSharedMic } from './voice-shared-mic'

const VOICE_RATE = 24_000
const wireBytes = (samples: Float32Array) => new Uint8Array(float32ToPcm16(samples).buffer)

class Socket {
  static latest: Socket
  static readonly OPEN = 1
  readyState = Socket.OPEN
  sent: string[] = []
  onmessage: ((event: { data: ArrayBuffer | string }) => void) | null = null
  constructor() {
    Socket.latest = this
  }
  close = () => undefined
  send = (data: string) => void this.sent.push(data)
}

/** 16-bit PCM as dBFS. */
const pcmLoudness = (chunks: ArrayBuffer[]) =>
  loudness(chunks.flatMap(chunk => Array.from(new Int16Array(chunk), sample => sample / 32_768)))

/** The microphone a capture opened from now on gets. */
function plugIn(world: World, echo: number) {
  const getUserMedia = async ({ audio }: { audio: MediaTrackConstraints }) =>
    world.microphone({ echo, echoCancellation: audio.echoCancellation !== false })

  const media = Object.assign(new EventTarget(), { enumerateDevices: async () => [], getUserMedia })
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: media })
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  vi.stubGlobal('WebSocket', Socket)
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { getAudioWsUrl: async () => 'ws://gateway.test/api/audio/speak-stream', getConnection: async () => ({}) }
  })
})

afterEach(() => {
  stopVoicePlayback()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(navigator, 'mediaDevices')
})

describe('Voice Chat over open speakers', () => {
  /** A conversation whose reply has begun, on microphones that hear the speakers. */
  async function replying(capture: Parameters<World['microphone']>[0] = {}) {
    const world = await World.open()
    const microphone = world.microphone(capture)
    plugIn(world, 0.5)
    const uncancelled = Promise.resolve(world.microphone({ echoCancellation: false }))
    const mic = await createSharedMic(microphone, { uncancelled, voiceAudible: isVoiceReplyAudible })
    let pcm: ArrayBuffer[] = []
    mic.onPcm(chunk => pcm.push(chunk))

    await world.advance(0.5)
    await startSpeechStream({ source: 'voice-conversation' })
    Socket.latest.onmessage?.({ data: JSON.stringify({ sample_rate: VOICE_RATE, type: 'start' }) })
    Socket.latest.onmessage?.({ data: wireBytes(speech(12, VOICE_RATE, 190, 3.6)).buffer as ArrayBuffer })

    /** How loud live speech-to-text hears the next `seconds`. */
    const transcribed = async (seconds: number) => {
      pcm = []
      await world.advance(seconds)

      return pcmLoudness(pcm)
    }

    return { mic, microphone, transcribed, world }
  }

  it('the reply never silences itself, and the user still interrupts it', async () => {
    const { mic, world } = await replying()
    const onSpeech = vi.fn()
    const silencePlayback = vi.fn(silenceVoicePlayback)
    const callbacks = { isPlaying: isVoiceReplyAudible, mic, onDoubt: vi.fn(), onSpeech, silencePlayback }
    const stop = monitorSpeechDuringPlayback(callbacks)

    await world.advance(6)
    expect(silencePlayback).not.toHaveBeenCalled()
    expect(onSpeech).not.toHaveBeenCalled()

    world.say(speech(2, world.rate, 125, 4.4))
    await world.advance(1.5)
    expect(onSpeech).toHaveBeenCalledOnce()
    stop()
    mic.release()
  })

  it('a reply silenced for a moment hides nothing the user says, and is filtered again when it goes on', async () => {
    const { mic, transcribed, world } = await replying()
    await world.advance(3)

    silenceVoicePlayback(true)
    await world.advance(0.5)
    const quietly = speech(1, world.rate, 125, 4.4, 0.05)
    world.say(quietly)
    expect(await transcribed(1)).toBeGreaterThan(loudness(quietly) - 2)

    silenceVoicePlayback(false)
    expect(await transcribed(3)).toBeLessThan(-45)
    mic.release()
  })

  // Cancelled, the microphone is as quiet as over headphones: only the uncancelled one tells them apart.
  it('filters what the browser lets slip after seconds without an echo', async () => {
    const { mic, transcribed, world } = await replying({ echo: 0.05, slip: [5, 5.3] })
    await world.advance(4.4)

    expect(await transcribed(0.6)).toBeLessThan(-75)
    mic.release()
  })

  it('speech-to-text stays free of the reply when the level meter dies', async () => {
    const { mic, transcribed, world } = await replying()
    await world.advance(2)
    world.crash('hermes-voice-level')

    expect(await transcribed(2)).toBeLessThan(-45)
    expect(mic.failed).toBe(true)
    mic.release()
  })

  it('a filter that dies hands the microphone back as it is, levels included', async () => {
    const { mic, transcribed, world } = await replying()
    const levels: number[] = []
    await world.advance(2)
    world.crash('hermes-voice-reference-aec')
    mic.onLevel(level => levels.push(level))

    expect(await transcribed(1)).toBeGreaterThan(-30)
    expect(Math.max(...levels)).toBeGreaterThan(0.1)
    expect(mic.failed).toBe(false)
    mic.release()
  })

  it('goes on filtering the microphone the conversation moves to', async () => {
    const { mic, microphone, transcribed, world } = await replying()
    await world.advance(3)
    microphone.getTracks().forEach(track => {
      track.stop()
      track.dispatchEvent(new Event('ended'))
    })
    await world.advance(1)

    expect(mic.stream).not.toBe(microphone)
    expect(await transcribed(3)).toBeLessThan(-45)
    mic.release()
  })
})

describe('live calls over open speakers', () => {
  const engines = {
    'Gemini Live': async () => {
      const session = new GeminiLiveSession({ onClosed: vi.fn(), onDelegation: vi.fn(), onError: vi.fn() }, null)
      session['ws'] = new Socket() as unknown as WebSocket
      session['phase'] = 'live'
      await session['startMic']()

      return {
        close: () => session.close(),
        play: (audio: string) => session['playPcm'](audio),
        sent: () =>
          Socket.latest.sent.splice(0).map(frame => {
            const bytes = atob(JSON.parse(frame).realtimeInput.audio.data)

            return Uint8Array.from(bytes, char => char.charCodeAt(0)).buffer as ArrayBuffer
          }),
        silenced: () => session['talkOver'].silenced
      }
    },
    'Grok Voice and ElevenLabs': async () => {
      const playback = new RealtimePlayback(() => undefined)
      let silenced = false
      let frames: ArrayBuffer[] = []
      const mic = await openRealtimeMic(16_000, {
        onFrame: frame => frames.push(float32ToPcm16(frame).buffer as ArrayBuffer),
        onTalkOver: () => (silenced = playback.silence()),
        voicePlaying: () => playback.active
      })

      return {
        close: () => {
          mic.close()
          playback.close()
        },
        play: (audio: string) => playback.play(audio, 'item', 0),
        sent: () => frames.splice(0),
        silenced: () => silenced
      }
    }
  }

  it.each(Object.entries(engines))(
    '%s is sent the user and not its own voice, and goes quiet for them',
    async (_name, open) => {
      const world = await World.open()
      plugIn(world, 1)
      const call = await open()
      await world.advance(1.5)
      call.play(base64FromBytes(wireBytes(speech(12, VOICE_RATE, 190, 3.6))))
      await world.advance(3)
      call.sent()
      await world.advance(4)
      expect(pcmLoudness(call.sent())).toBeLessThan(-45)
      expect(call.silenced()).toBe(false)

      world.say(speech(1, world.rate, 125, 4.4))
      await world.advance(1)
      expect(pcmLoudness(call.sent())).toBeGreaterThan(-30)
      expect(call.silenced()).toBe(true)
      call.close()
    }
  )
})

describe('openEchoFilter', () => {
  // 128 samples at 16 kHz are 352.8 at 44.1 kHz: rounded on one side only, a long reply would drift away.
  it.each([44_100, 48_000])('keeps the reply and its echo aligned through 30 s at %i Hz', async rate => {
    const world = await World.open({ rate, seconds: 32 })
    const voice = new AudioContext()
    const capture = new AudioContext()
    const filter = openEchoFilter(capture)
    const tap = capture.createScriptProcessor(4096, 1, 1)
    let heard: number[] = []
    capture.createMediaStreamSource(world.microphone()).connect(filter.input)
    filter.output.connect(tap).connect(capture.destination)
    tap.onaudioprocess = event => void heard.push(...event.inputBuffer.getChannelData(0))

    const output = voice.createGain()
    output.connect(voice.destination)
    new PcmPlayer(voice, output).play(speech(31, rate, 190, 3.6), rate)
    await world.advance(28)
    heard = []
    await world.advance(2)

    expect(loudness(heard)).toBeLessThan(-50)
  })
})

describe('createPartitionedAec', () => {
  // 75 ms to the microphone, then reflections, from a speaker that distorts.
  const TAPS = [
    [1_200, 0.55],
    [1_230, -0.28],
    [1_310, 0.22],
    [1_440, -0.16],
    [1_660, 0.11],
    [1_940, -0.07]
  ] as const

  /** What `near` sounds like behind the filter while `far` plays; `echo` 0 is headphones. */
  function filtered(far: Float32Array, near: Float32Array, echo: number) {
    const aec = createPartitionedAec()
    const out = new Float32Array(far.length)
    const mic = near.map(
      (sample, i) =>
        sample + (echo * Math.tanh(1.35 * TAPS.reduce((sum, [at, gain]) => sum + gain * (far[i - at] ?? 0), 0))) / 1.35
    )

    for (let at = 0; at + AEC_BLOCK_SIZE <= far.length; at += AEC_BLOCK_SIZE) {
      const block = [at, at + AEC_BLOCK_SIZE] as const
      aec.processBlock(mic.subarray(...block), far.subarray(...block), out.subarray(...block))
    }

    const window = (samples: Float32Array, from: number, to: number) =>
      loudness(samples.subarray(from * AEC_SAMPLE_RATE, to * AEC_SAMPLE_RATE))

    return {
      mic: (from: number, to: number) => window(mic, from, to),
      out: (from: number, to: number) => window(out, from, to)
    }
  }

  const silence = () => new Float32Array(7 * AEC_SAMPLE_RATE)

  it('crushes a reverberant echo from the first syllable while the user still gets through', () => {
    const far = speech(7, AEC_SAMPLE_RATE, 190, 3.6).fill(0, 5.2 * AEC_SAMPLE_RATE)
    const near = silence()
    near.set(speech(1.4, AEC_SAMPLE_RATE, 125, 4.4), 3.4 * AEC_SAMPLE_RATE)
    near.set(speech(1, AEC_SAMPLE_RATE, 132, 4), 5.8 * AEC_SAMPLE_RATE)
    const { mic, out } = filtered(far, near, 1)

    // Before the filter has learned the room, and after.
    expect(mic(0.1, 0.5) - out(0.1, 0.5)).toBeGreaterThanOrEqual(15)
    expect(mic(1.2, 3.2) - out(1.2, 3.2)).toBeGreaterThanOrEqual(25)
    expect(out(3.6, 4.7) - out(1.2, 3.2)).toBeGreaterThanOrEqual(15)
    // Nothing plays any more: untouched.
    expect(out(5.9, 6.7)).toBeCloseTo(mic(5.9, 6.7), 4)
  })

  it('over headphones leaves a softly spoken interruption as it is', () => {
    const near = silence().map(() => 1e-3 * (Math.random() * 2 - 1))
    speech(2, AEC_SAMPLE_RATE, 125, 4.4, 0.08).forEach((sample, i) => (near[3 * AEC_SAMPLE_RATE + i] += sample))
    const { mic, out } = filtered(speech(7, AEC_SAMPLE_RATE, 190, 3.6), near, 0)

    expect(out(3.1, 4.9)).toBeGreaterThan(mic(3.1, 4.9) - 4)
  })
})
