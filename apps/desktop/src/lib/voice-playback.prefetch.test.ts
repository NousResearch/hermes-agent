// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/voice-client-direct', () => ({
  cutSentences: (text: string) => [text],
  directTtsConfig: vi.fn(async () => null),
  synthesizeSpeechClientDirect: vi.fn(),
  TtsProviderError: class extends Error {}
}))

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

import { fakeGainParam } from './pcm-player.fixture'
import { discardSpeechPrefetch, playSpeechText, prefetchSpeechSpan, stopVoicePlayback } from './voice-playback'

// ---------------------------------------------------------------------------
// Browser doubles — a WebSocket that never talks, and an AudioContext that never sounds.
// ---------------------------------------------------------------------------


class FakeWebSocket {
  static CONNECTING = 0
  static OPEN = 1
  static CLOSING = 2
  static CLOSED = 3
  static instances: FakeWebSocket[] = []

  readyState = FakeWebSocket.CONNECTING
  binaryType = 'blob'
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onerror: (() => void) | null = null
  onclose: (() => void) | null = null
  sent: string[] = []
  closed = false

  constructor(readonly url: string) {
    FakeWebSocket.instances.push(this)

    // Connect on the next tick: the real `openSpeechStream` defers sends until `onopen`,
    // so an unopened socket would never reach `send()` and the injected latency would
    // never be applied.
    setTimeout(() => {
      if (this.readyState === FakeWebSocket.CONNECTING) {
        this.emitOpen()
      }
    }, 0)
  }

  send(data: string): void {
    this.sent.push(data)
  }

  close(): void {
    this.closed = true
    this.readyState = FakeWebSocket.CLOSED
  }

  emitOpen(): void {
    this.readyState = FakeWebSocket.OPEN
    this.onopen?.()
  }

  emit(data: unknown): void {
    this.onmessage?.({ data })
  }
}

// Every clip here ends on a zero sample, so the player adds no fade-out source after it.
class FakeSource {
  buffer: unknown = null
  onended: (() => void) | null = null
  connect(): void {}
  start(): void {}
  stop(): void {}
}

class FakeBuffer {
  duration = 0.25
  private readonly data: Float32Array

  constructor(length: number) {
    this.data = new Float32Array(length)
  }

  getChannelData(): Float32Array {
    return this.data
  }
}

let lastSource: FakeSource | null = null
let lastContext: FakeAudioContext | null = null
const allSources: FakeSource[] = []
/** When the FIRST audio buffer of the current arm was scheduled — the `audio:play` instant. */

class FakeAudioContext {
  destination = {}
  currentTime = 0
  state = 'running'
  sampleRate: number

  constructor(options?: { sampleRate?: number }) {
    this.sampleRate = options?.sampleRate ?? 48_000
    lastContext = this
  }

  createGain() {
    return { connect: () => undefined, gain: fakeGainParam() }
  }

  createBuffer(_channels: number, length: number): FakeBuffer {
    return new FakeBuffer(length)
  }

  createBufferSource(): FakeSource {
    lastSource = new FakeSource()
    allSources.push(lastSource)

    return lastSource
  }

  resume(): Promise<void> {
    return Promise.resolve()
  }

  close(): Promise<void> {
    return Promise.resolve()
  }
}

const flush = () => new Promise(resolve => setTimeout(resolve, 0))

const waitUntil = async (done: () => boolean, budgetMs = 4000) => {
  const started = Date.now()

  while (!done() && Date.now() - started < budgetMs) {
    await new Promise(resolve => setTimeout(resolve, 5))
  }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('PREFETCH LANE — voice-playback', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
    lastSource = null
    vi.stubGlobal('WebSocket', FakeWebSocket)
    vi.stubGlobal('AudioContext', FakeAudioContext)
    vi.stubGlobal('hermesDesktop', {
      getConnection: async () => ({}),
      getGatewayWsUrl: () => 'ws://127.0.0.1:9/api/ws'
    })
  })

  afterEach(() => {
    stopVoicePlayback()
  })

  it('ONE Stop closes an in-flight prefetch socket — a prefetch never survives the Stop', async () => {
    prefetchSpeechSpan('Next clip of the reply.', { prefetchKey: 'turn:106:1', source: 'read-aloud' })
    await flush()

    expect(FakeWebSocket.instances).toHaveLength(1)
    const ws = FakeWebSocket.instances[0]
    ws.emitOpen()

    // It buffered its own span on its OWN socket and never spoke.
    expect(ws.sent).toEqual([JSON.stringify({ text: 'Next clip of the reply.' }), JSON.stringify({ done: true })])
    expect(ws.closed).toBe(false)

    stopVoicePlayback()
    expect(ws.closed).toBe(true)
  })

  it('discardSpeechPrefetch drops ONE turn and leaves another turn untouched', async () => {
    prefetchSpeechSpan('One.', { prefetchKey: 'turn:106:1', source: 'read-aloud' })
    prefetchSpeechSpan('Two.', { prefetchKey: 'turn:200:1', source: 'read-aloud' })
    await flush()

    expect(FakeWebSocket.instances).toHaveLength(2)
    const [a, b] = FakeWebSocket.instances
    a.emitOpen()
    b.emitOpen()

    discardSpeechPrefetch('turn:106')

    expect(a.closed).toBe(true)
    expect(b.closed).toBe(false)
  })

  it('a READY buffer is played through the speaker instead of paying the synthesis round-trip', async () => {
    const key = 'turn:106:1'

    prefetchSpeechSpan('Warm clip.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    const ws = FakeWebSocket.instances[0]
    ws.emitOpen()
    ws.emit(JSON.stringify({ sample_rate: 24_000, type: 'start' }))
    ws.emit(new Int16Array([1, 2, 3, 0]).buffer)
    ws.emit(JSON.stringify({ type: 'end' }))

    // Every other rung is mocked to fail (speakText throws), so a start that SUCCEEDS can
    // only have used the prefetched buffer — i.e. the lane really did remove the round-trip.
    const played = playSpeechText('Warm clip.', { prefetchKey: key, queued: true, source: 'read-aloud' })
    await flush()

    expect(lastSource).not.toBeNull()
    lastSource!.onended?.()

    await expect(played).resolves.toBe(true)
  })

  it('a READY clip whose onended never fires ends on the audio clock, not the 15 s stall watchdog', async () => {
    const key = 'turn:106:2'

    prefetchSpeechSpan('Last clip.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    const ws = FakeWebSocket.instances[0]
    ws.emitOpen()
    ws.emit(JSON.stringify({ sample_rate: 24_000, type: 'start' }))
    ws.emit(new Int16Array([1, 2, 3, 0]).buffer)
    ws.emit(JSON.stringify({ type: 'end' }))

    const startedAt = Date.now()
    let result: boolean | null = null

    void playSpeechText('Last clip.', { prefetchKey: key, queued: true, source: 'read-aloud' }).then(value => {
      result = value
    })
    await flush()

    expect(lastSource).not.toBeNull()
    // The clip's audio has played out; onended is never delivered.
    lastContext!.currentTime = 10

    await waitUntil(() => result !== null, 3000)

    expect(result).toBe(true)
    expect(Date.now() - startedAt).toBeLessThan(2000)
  })

  it('a STILL-STREAMING prefetch starts playing on its first audio, before its end', async () => {
    const key = 'turn:106:1'

    prefetchSpeechSpan('Warm clip.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    const ws = FakeWebSocket.instances[0]
    ws.emitOpen()
    ws.emit(JSON.stringify({ sample_rate: 24_000, type: 'start' }))
    ws.emit(new Int16Array([1, 2, 3, 0]).buffer)
    allSources.length = 0

    const played = playSpeechText('Warm clip.', { prefetchKey: key, queued: true, source: 'read-aloud' })
    await flush()

    // Scheduled with no 'end' yet: the first sentence is already playing.
    expect(allSources).toHaveLength(1)

    ws.emit(new Int16Array([5, 0]).buffer)
    ws.emit(JSON.stringify({ type: 'end' }))
    expect(allSources).toHaveLength(2)

    allSources.forEach(source => source.onended?.())

    await expect(played).resolves.toBe(true)
  })

  it('ONE Stop halts an adopted, still-streaming clip and closes its socket', async () => {
    const key = 'turn:106:1'

    prefetchSpeechSpan('Warm clip.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    const ws = FakeWebSocket.instances[0]
    ws.emitOpen()
    ws.emit(JSON.stringify({ sample_rate: 24_000, type: 'start' }))
    ws.emit(new Int16Array([1, 2, 3, 0]).buffer)

    const played = playSpeechText('Warm clip.', { prefetchKey: key, queued: true, source: 'read-aloud' })
    await flush()

    stopVoicePlayback()

    await played
    expect(ws.closed).toBe(true)
  })

  it('a prefetch that FAILED falls through to the normal ladder (never plays unusable audio)', async () => {
    const key = 'turn:106:1'

    prefetchSpeechSpan('Warm clip.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    // The lane's socket dies before any audio. Remove the WS relay too, so the ladder bottoms
    // out at the (throwing) POST fallback.
    const ws = FakeWebSocket.instances[0]
    ws.close()
    ws.onclose?.()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop

    const played = playSpeechText('Warm clip.', { prefetchKey: key, queued: true, source: 'read-aloud' })

    await expect(played).rejects.toThrow('no audio in test')
    expect(lastSource).toBeNull() // the buffer was never played
  })

  it('a prefetch still IN FLIGHT is awaited, not synthesized a second time', async () => {
    const key = 'turn:106:1'

    prefetchSpeechSpan('Warm clip.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    const ws = FakeWebSocket.instances[0]
    ws.emitOpen()

    // The previous clip ended before this span's audio finished synthesizing.
    const played = playSpeechText('Warm clip.', { prefetchKey: key, queued: true, source: 'read-aloud' })
    await flush()

    ws.emit(JSON.stringify({ sample_rate: 24_000, type: 'start' }))
    ws.emit(new Int16Array([1, 2, 3, 0]).buffer)
    ws.emit(JSON.stringify({ type: 'end' }))
    await waitUntil(() => lastSource !== null)
    lastSource?.onended?.()

    await expect(played).resolves.toBe(true)
    expect(FakeWebSocket.instances).toHaveLength(1) // no second synthesis socket
  })
})
