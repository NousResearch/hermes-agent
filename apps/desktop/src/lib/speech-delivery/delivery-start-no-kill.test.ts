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

  addEventListener(type: string, cb: () => void) {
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
    h.live.push({ end: () => (this.listeners.get('ended') ?? []).forEach(cb => cb()), url: this.srcValue })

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

describe('delivery start does not kill the clip already speaking', () => {
  beforeEach(() => {
    h.plays.length = 0
    h.live.length = 0
    vi.stubGlobal('Audio', FakeAudio as unknown as typeof Audio)
  })

  afterEach(async () => {
    // Drain anything still "playing" so a leaked speaker never blocks the next test.
    h.live.forEach(l => l.end())
    await flush()
    stopVoicePlayback()
    await flush()
    vi.unstubAllGlobals()
  })

  it('queues the second start behind the first; the first is not killed', async () => {
    let aSettled = false

    // No turnKey = the live delivery/sink path.
    const a = playSpeechText('Alpha one.', { messageId: 'a', queued: true, source: 'read-aloud' })
    void a.then(() => {
      aSettled = true
    })

    await waitFor(() => h.live.length === 1)

    const b = playSpeechText('Bravo two.', { messageId: 'b', queued: true, source: 'read-aloud' })

    await flush()

    expect(h.plays.length).toBe(1)
    expect(h.live.length).toBe(1)
    expect(aSettled).toBe(false)

    // A finishes naturally: A is PLAYED, THEN B plays.
    h.live[0].end()
    await waitFor(() => h.live.length === 2)

    expect(await a).toBe(true)
    expect(h.plays.length).toBe(2)

    h.live[1].end()
    expect(await b).toBe(true)
  })

  it('a user Stop cancels a start still queued behind the current clip', async () => {
    const a = playSpeechText('Alpha one.', { messageId: 'a', queued: true, source: 'read-aloud' })
    await waitFor(() => h.live.length === 1)

    const b = playSpeechText('Bravo two.', { messageId: 'b', queued: true, source: 'read-aloud' })
    await flush()

    expect(h.plays.length).toBe(1)

    stopVoicePlayback()

    // The queued clip must never be heard (one Stop halts everything).
    expect(await b).toBe(false)

    await Promise.allSettled([a])
  })
})
