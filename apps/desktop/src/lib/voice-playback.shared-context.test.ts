// @vitest-environment jsdom
// In a browser every reply plays through the one context a tap unlocked. It runs at the device's rate and
// outlives each reply, so the player resamples, and ends only its own sound.
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { fakeGainParam, RenderingAudioContext } from './pcm-player.fixture'
import { playSpeechText, stopVoicePlayback } from './voice-playback'
import { forgetUnlockedSoundForTests } from './voice-sound-gate'

const TONE = 442.5
const wire = vi.hoisted(() => ({ rate: 24_000, seconds: 0.4 }))

vi.mock('@/lib/platform', async original => ({ ...(await original<object>()), isBrowserHostedDesktop: () => true }))
vi.mock('./voice-client-direct', async original => ({
  ...(await original<object>()),
  directPcmSampleRate: () => wire.rate,
  directTtsConfig: async () => ({ mode: 'direct', provider: 'openai', wire: 'openai-speech' }),
  directTtsStreamsPcm: () => true,
  streamSpeechClientDirect: async function* () {
    const { rate, seconds } = wire
    const pcm = Int16Array.from(
      { length: seconds * rate },
      (_, i) => 16_000 * Math.sin((2 * Math.PI * TONE * i) / rate)
    )
    const bytes = new Uint8Array(pcm.buffer)

    for (let from = 0; from < bytes.length; from += 1_297) {
      yield bytes.slice(from, from + 1_297)
    }
  }
}))

const contexts: DeviceContext[] = []

/** The device's context, counting what replies leave connected in it. */
class DeviceContext extends RenderingAudioContext {
  connected = 0
  close = vi.fn(async () => undefined)
  createGain = () => ({
    connect: () => void (this.connected += 1),
    disconnect: () => void (this.connected -= 1),
    gain: fakeGainParam()
  })

  constructor(options?: { sampleRate?: number }) {
    super(options)
    contexts.push(this)
  }
}

beforeEach(() => {
  forgetUnlockedSoundForTests()
  contexts.length = 0
  vi.stubGlobal('AudioContext', DeviceContext)
  vi.stubGlobal(
    'Audio',
    class {
      src = ''
      play = async () => undefined
    }
  )
})
afterEach(() => {
  stopVoicePlayback()
  vi.unstubAllGlobals()
})

const isHeard = (sample: number) => Math.abs(sample) > 1e-3

/** Start a reply and wait until all of it is scheduled; what the device then plays, in samples. */
async function speak(): Promise<Float32Array> {
  void playSpeechText('One sentence to speak.', { source: 'read-aloud' })
  const from = contexts[0]?.currentTime ?? 0
  let sound: Float32Array = new Float32Array()

  await vi.waitFor(() => {
    sound = contexts[0].render(from + 1)
    expect(sound.findLastIndex(isHeard) / 48_000 - from).toBeGreaterThan(0.15 + wire.seconds - 0.01)
  })

  return sound
}

it.each([16_000, 24_000, 48_000])('speech at %i Hz keeps its pitch and has no click where chunks meet', async rate => {
  wire.rate = rate
  const sound = await speak()
  const [first, last] = [sound.findIndex(isHeard), sound.findLastIndex(isHeard)]
  const steady = sound.slice(first + 480, last - 480)
  const turn = 2 * Math.cos((2 * Math.PI * TONE) / 48_000)

  expect(contexts.map(context => context.sampleRate)).toEqual([48_000])
  expect((last - first) / 48_000).toBeCloseTo(wire.seconds, 1)
  // A wrong pitch, a step or a hole each break the recurrence a clean tone at TONE obeys.
  expect(Math.max(...steady.slice(2).map((x, i) => Math.abs(x - turn * steady[i + 1] + steady[i])))).toBeLessThan(0.004)
})

it('a stop ends that reply only: the context lives on, and the next replies play alone in it', async () => {
  wire.rate = 24_000

  for (let round = 0; round < 5; round += 1) {
    const from = round * 2
    await speak()
    const [context] = contexts
    context.currentTime = from + 0.3
    stopVoicePlayback()

    const sound = context.render(from + 2)
    expect(sound.findLastIndex(isHeard) / 48_000).toBeGreaterThan(from + 0.3)
    expect(sound.findLastIndex(isHeard) / 48_000).toBeLessThan(from + 0.33)
    context.currentTime = from + 2
  }

  const [context] = contexts
  expect(contexts).toHaveLength(1)
  expect(context.close).not.toHaveBeenCalled()
  // Only the speech output itself stays.
  await vi.waitFor(() => expect(context.connected).toBe(1))
})
