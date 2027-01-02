// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import { fakeGainParam } from './pcm-player.fixture'
import { cachedVoiceAck, warmVoiceAcks } from './voice-ack-cache'
import type * as ClientDirect from './voice-client-direct'
import { playSpeechText, stopVoicePlayback } from './voice-playback'

const tts = vi.hoisted(() => ({
  config: { voice: 'alloy' },
  synthesize: vi.fn(async (_tts: unknown, text: string) => new TextEncoder().encode(text).buffer)
}))

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn(async () => {
    throw new Error('the relay is not used when the provider is client-direct')
  })
}))

vi.mock('./voice-client-direct', async importOriginal => ({
  ...(await importOriginal<typeof ClientDirect>()),
  directTtsConfig: async () => ({
    api_key: 'sk-test',
    base_url: 'https://api.openai.test/v1',
    mode: 'direct',
    model: 'gpt-4o-mini-tts',
    provider: 'openai',
    speed: null,
    voice: tts.config.voice,
    wire: 'openai-speech'
  }),
  synthesizeSpeechClientDirect: tts.synthesize
}))

interface FakeSource {
  buffer: unknown
  connect: () => void
  onended: (() => void) | null
  start: ReturnType<typeof vi.fn>
  stop: ReturnType<typeof vi.fn>
}

class FakeAudioContext {
  static sources: FakeSource[] = []

  currentTime = 0
  destination = {}
  state = 'running'

  close = vi.fn(async () => undefined)
  resume = vi.fn(async () => undefined)
  decodeAudioData = vi.fn(async (bytes: ArrayBuffer) => ({ duration: 0.6, text: new TextDecoder().decode(bytes) }))

  createGain = vi.fn(() => ({ connect: vi.fn(), gain: fakeGainParam() }))
  createBufferSource = () => {
    const source: FakeSource = { buffer: null, connect: vi.fn(), onended: null, start: vi.fn(), stop: vi.fn() }
    FakeAudioContext.sources.push(source)

    return source
  }
}

const LINES = ['Working on it.', 'One moment.', 'Checking that now.']

beforeEach(() => {
  vi.stubGlobal('AudioContext', FakeAudioContext)
  FakeAudioContext.sources = []
  tts.synthesize.mockClear()
  $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
})

afterEach(() => {
  stopVoicePlayback()
  vi.unstubAllGlobals()
})

describe('pre-synthesized voice acknowledgements', () => {
  it('renders each line once at warm-up and plays the line from memory when it is due', async () => {
    tts.config.voice = 'alloy'
    await warmVoiceAcks(LINES)
    expect(tts.synthesize.mock.calls.map(([, text]) => text)).toEqual(LINES)

    const onFirstAudio = vi.fn()

    const played = playSpeechText('One moment.', {
      onFirstAudio,
      prerendered: () => cachedVoiceAck('One moment.', undefined, LINES),
      source: 'voice-conversation'
    })

    await vi.waitFor(() => expect(onFirstAudio).toHaveBeenCalledOnce())
    expect(tts.synthesize).toHaveBeenCalledTimes(LINES.length)
    expect(FakeAudioContext.sources.map(source => source.buffer)).toEqual([{ duration: 0.6, text: 'One moment.' }])
    expect($voicePlayback.get().status).toBe('speaking')

    FakeAudioContext.sources[0].onended?.()
    await expect(played).resolves.toBe(true)
    expect($voicePlayback.get().status).toBe('idle')
  })

  it('a barge cuts a cached line like any other playback', async () => {
    tts.config.voice = 'echo'
    await warmVoiceAcks(LINES)

    const played = playSpeechText('Working on it.', {
      prerendered: () => cachedVoiceAck('Working on it.', undefined, LINES),
      source: 'voice-conversation'
    })

    await vi.waitFor(() => expect($voicePlayback.get().status).toBe('speaking'))
    stopVoicePlayback()

    await expect(played).resolves.toBe(false)
    expect(FakeAudioContext.sources[0].stop).toHaveBeenCalledOnce()
  })

  it('a voice change misses the cache and renders every line in the new voice', async () => {
    tts.config.voice = 'fable'
    await warmVoiceAcks(LINES)
    tts.config.voice = 'nova'

    await expect(cachedVoiceAck('One moment.', undefined, LINES)).resolves.toBeNull()
    await vi.waitFor(() => expect(tts.synthesize).toHaveBeenCalledTimes(LINES.length * 2))
    await vi.waitFor(async () => expect(await cachedVoiceAck('One moment.', undefined, LINES)).not.toBeNull())
  })
})
