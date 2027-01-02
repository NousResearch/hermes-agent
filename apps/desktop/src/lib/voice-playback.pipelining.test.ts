// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

// A client-direct reply synthesizes the next sentences while the first is still playing
// (no synthesis gap between sentences), through the public live-speech entry point.
import { fakeGainParam } from './pcm-player.fixture'
import { startSpeechStream, stopVoicePlayback } from './voice-playback'

const synthesized = vi.hoisted(() => [] as string[])

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn()
}))

vi.mock('@/lib/voice-client-direct', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  directTtsConfig: vi.fn(async () => ({
    api_key: 'fixture',
    base_url: 'https://tts.invalid/v1',
    min_len: 20,
    mode: 'direct',
    model: 'kokoro',
    provider: 'deepinfra',
    speed: null,
    voice: 'af_bella',
    wire: 'openai-speech'
  })),
  synthesizeSpeechClientDirect: vi.fn(async (_tts: unknown, text: string) => {
    synthesized.push(text)

    return new ArrayBuffer(8)
  })
}))

class SilentAudio extends EventTarget {
  src: string
  constructor(src: string) {
    super()
    this.src = src
  }
  // Plays forever: the first sentence never reaches `ended` during the test.
  play = vi.fn(async () => undefined)
  pause = vi.fn()
  load = vi.fn()
}

class SilentAudioContext {
  currentTime = 0
  sampleRate = 48_000
  destination = {}
  state = 'running'
  close = vi.fn(async () => undefined)
  resume = vi.fn(async () => undefined)
  decodeAudioData = vi.fn(async () => ({ duration: 30 }))
  createGain = vi.fn(() => ({ connect: vi.fn(), gain: fakeGainParam() }))
  createBufferSource = vi.fn(() => ({ buffer: null, connect: vi.fn(), start: vi.fn(), stop: vi.fn() }))
}

afterEach(() => {
  stopVoicePlayback()
  vi.unstubAllGlobals()
})

it('requests sentence N+1 before sentence N has finished playing', async () => {
  vi.stubGlobal('Audio', SilentAudio)
  vi.stubGlobal('AudioContext', SilentAudioContext)
  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL = vi.fn(() => 'blob:fixture')
      static revokeObjectURL = vi.fn()
    }
  )

  const session = await startSpeechStream({ source: 'voice-conversation' })
  session?.append('The first sentence is long enough. The second sentence is long enough. ')

  await vi.waitFor(() =>
    expect(synthesized).toEqual(['The first sentence is long enough.', 'The second sentence is long enough.'])
  )
})
