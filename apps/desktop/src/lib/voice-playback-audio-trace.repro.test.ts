// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as VoiceClientDirect from '@/lib/voice-client-direct'

const h = vi.hoisted(() => ({
  bytes: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]),
  plays: [] as string[],
  live: [] as Array<{ url: string; end: () => void }>
}))

vi.mock('@/lib/voice-client-direct', async importOriginal => {
  const actual = await importOriginal<typeof VoiceClientDirect>()

  return {
    ...actual,
    directTtsConfig: async () => ({
      api_key: 'x',
      base_url: 'http://127.0.0.1',
      min_len: 0,
      mode: 'direct' as const,
      model: null,
      provider: 'edge',
      speed: null,
      voice: 'test-voice',
      wire: 'openai-speech' as const
    }),
    synthesizeSpeechClientDirect: async () => h.bytes.buffer.slice(0)
  }
})

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => 'default',
  speakText: async () => ({ data_url: 'data:audio/mpeg;base64,AAAA' })
}))

import { playSpeechText, stopVoicePlayback } from '@/lib/voice-playback'
import { setVoiceAudioDebug } from '@/lib/voice-playback-trace'

class FakeAudio {
  currentSrc = ''
  private srcValue = ''
  private listeners = new Map<string, Array<() => void>>()

  constructor(url: string) {
    this.srcValue = url
    this.currentSrc = url
  }

  get src() {
    return this.srcValue
  }

  set src(v: string) {
    this.srcValue = v
    this.currentSrc = v
  }

  addEventListener(type: string, cb: () => void, _opts?: unknown) {
    const arr = this.listeners.get(type) ?? []
    arr.push(cb)
    this.listeners.set(type, arr)
  }

  removeEventListener(type: string, cb: () => void) {
    const arr = this.listeners.get(type) ?? []
    this.listeners.set(type, arr.filter(f => f !== cb))
  }

  load() {}

  pause() {}

  play() {
    h.plays.push(this.srcValue)
    h.live.push({
      end: () => (this.listeners.get('ended') ?? []).forEach(cb => cb()),
      url: this.srcValue
    })

    return Promise.resolve()
  }
}

const waitFor = async (cond: () => boolean, ms = 1000) => {
  const start = Date.now()

  while (!cond()) {
    if (Date.now() - start > ms) {
      throw new Error('waitFor timed out')
    }

    await new Promise(r => setTimeout(r, 5))
  }
}

const flush = () => new Promise(r => setTimeout(r, 0))

describe('audio-layer replay repro', () => {
  let lines: string[]

  beforeEach(() => {
    setVoiceAudioDebug(true)
    lines = []
    h.plays.length = 0
    h.live.length = 0
    vi.stubGlobal('Audio', FakeAudio as unknown as typeof Audio)
    vi.spyOn(console, 'error').mockImplementation((...args: unknown[]) => {
      const s = args.map(String).join(' ')

      if (s.includes('[AUTO-SPEAK-DBG]')) {
        lines.push(s)
      }
    })
  })

  afterEach(() => {
    setVoiceAudioDebug(false)
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('audio truth: a mid-play stop is not reported as played and never replays the same audio', async () => {
    const TEXT = 'Alpha bravo charlie delta.'

    // Attempt 1 — the hook's first dispatch.
    const first = playSpeechText(TEXT, {
      attempt: 1,
      messageId: 'm1',
      source: 'read-aloud',
      utterance: 'speak:u:u1'
    })

    await waitFor(() => h.live.length === 1)

    // Barge-in / teardown lands while the first clip is audible.
    stopVoicePlayback()

    // A cut clip is not reported as played; the delivery sink tells it from a synthesis miss by
    // the stop token, so no retry plays the same audio again.
    expect(await first).toBe(false)

    const creates = lines.filter(l => l.includes('audio:create'))
    const plays = lines.filter(l => l.includes('audio:play'))
    const hashes = plays.map(l => /hash=(\w+)/.exec(l)?.[1]).filter(Boolean) as string[]

    // The clip was synthesised and played exactly ONCE — no duplicate hash.
    expect(creates.length).toBe(1)
    expect(plays.length).toBe(1)
    expect(new Set(hashes).size).toBe(1)
    expect(hashes.length).toBe(1)
  })

  it('a single uninterrupted play yields no duplicate hash', async () => {
    const done = playSpeechText('Solo sentence here.', { attempt: 1, messageId: 'm9', source: 'read-aloud', utterance: 'speak:s:9' })

    await waitFor(() => h.live.length === 1)
    h.live[0].end()
    await flush()
    expect(await done).toBe(true)

    const hashes = lines
      .filter(l => l.includes('audio:play'))
      .map(l => /hash=(\w+)/.exec(l)?.[1])
      .filter(Boolean) as string[]

    expect(hashes.length).toBe(1)
    expect(new Set(hashes).size).toBe(1)
  })
})
