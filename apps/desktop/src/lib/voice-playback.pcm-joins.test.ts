// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/lib/voice-client-direct', () => ({ directTtsConfig: vi.fn(async () => null) }))

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn(async () => {
    throw new Error('no audio in test')
  })
}))

vi.mock('@hermes/shared', () => ({
  resolveGatewayWsUrl: vi.fn(async () => 'ws://127.0.0.1:9/api/ws')
}))

import { RenderingAudioContext } from './pcm-player.fixture'
import { playSpeechText, prefetchSpeechSpan, stopVoicePlayback } from './voice-playback'

const RATE = 24_000
const TONE = 442.5
const TEXT = 'One sentence to speak.'

class FakeWebSocket {
  static CONNECTING = 0
  static OPEN = 1
  static latest: FakeWebSocket | null = null
  readyState = FakeWebSocket.OPEN
  onmessage: ((event: { data: unknown }) => void) | null = null
  constructor() {
    FakeWebSocket.latest = this
  }
  send() {}
  close() {}
}

/** The server's side of one clip: a tone as int16 PCM, cut into chunks. */
function serveTone(chunkBytes: number) {
  const pcm = Int16Array.from({ length: 0.4 * RATE }, (_, i) => 16_000 * Math.sin((2 * Math.PI * TONE * i) / RATE))
  const emit = (data: unknown) => FakeWebSocket.latest!.onmessage!({ data })

  emit(JSON.stringify({ sample_rate: RATE, type: 'start' }))

  for (let at = 0; at < pcm.byteLength; at += chunkBytes) {
    emit(pcm.buffer.slice(at, at + chunkBytes))
  }

  emit(JSON.stringify({ type: 'end' }))
}

/** How far the sound is from a clean tone at its worst sample, ignoring the fade-out at the very end. */
function worstJoin(sound: Float32Array, rate: number): number {
  const turn = 2 * Math.cos((2 * Math.PI * TONE) / rate)
  const end = sound.findLastIndex(sample => sample !== 0) - rate / 100
  let worst = 0

  for (let i = 2; i < end; i += 1) {
    worst = Math.max(worst, Math.abs(sound[i] - turn * sound[i - 1] + sound[i - 2]))
  }

  return worst
}

beforeEach(() => {
  FakeWebSocket.latest = null
  vi.stubGlobal('WebSocket', FakeWebSocket)
  vi.stubGlobal('AudioContext', RenderingAudioContext)
  vi.stubGlobal('hermesDesktop', { getConnection: vi.fn(async () => ({})) })
})

afterEach(() => {
  stopVoicePlayback()
  vi.unstubAllGlobals()
})

// 64 samples a chunk is 375 joins a second: their clicks are heard as a 375 Hz beep.
it.each([
  ['the live stream', undefined, 1_297],
  ['the live stream', undefined, 128],
  ['a prefetched clip', 'turn:0', 1_297],
  ['a prefetched clip', 'turn:0', 128]
])('%s (key %s) has no click where chunks of %i bytes meet', async (_name, prefetchKey, chunkBytes) => {
  const options = { prefetchKey, queued: Boolean(prefetchKey), source: 'read-aloud' as const }

  if (prefetchKey) {
    prefetchSpeechSpan(TEXT, options)
    await vi.waitFor(() => expect(FakeWebSocket.latest?.onmessage).toBeTruthy())
    serveTone(chunkBytes)
    void playSpeechText(TEXT, options)
  } else {
    void playSpeechText(TEXT, options)
    await vi.waitFor(() => expect(FakeWebSocket.latest?.onmessage).toBeTruthy())
    serveTone(chunkBytes)
  }

  const heard = await vi.waitFor(() => {
    const sound = RenderingAudioContext.latest.render(1)
    expect(sound.some(sample => sample !== 0)).toBe(true)

    return sound
  })

  expect(worstJoin(heard, RenderingAudioContext.latest.sampleRate)).toBeLessThan(0.004)
})
