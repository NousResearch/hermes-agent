// @vitest-environment jsdom
// Streaming PCM must not open audible gaps when a chunk arrives a little late:
// the first chunk is held for a short prebuffer and the schedule stays
// back-to-back, so a jittery network does not chop a sentence.

import type * as SharedTypes from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import { startSpeechStream, stopVoicePlayback } from './voice-playback'

vi.mock('@hermes/shared', async importOriginal => {
  const actual = await importOriginal<typeof SharedTypes>()

  return { ...actual, resolveGatewayWsUrl: async () => 'ws://gateway.test/api/ws' }
})

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn()
}))

class FakeSocket {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static instances: FakeSocket[] = []

  binaryType = 'blob'
  readyState = FakeSocket.CONNECTING
  close = vi.fn()
  send = vi.fn()
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((event: { data: ArrayBuffer | string }) => void) | null = null
  onopen: (() => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }
}

class FakeAudioContext {
  static instances: FakeAudioContext[] = []

  currentTime = 0
  destination = {}
  state = 'running'
  starts: { at: number; duration: number }[] = []

  close = vi.fn(() => Promise.resolve())
  resume = vi.fn(() => Promise.resolve())
  createBuffer = (_c: number, length: number, rate: number) => ({
    duration: length / rate,
    getChannelData: () => new Float32Array(length)
  })
  createGain = () => ({ connect: vi.fn(), gain: { value: 1 } })
  createBufferSource = () => {
    const source = {
      buffer: null as null | { duration: number },
      connect: vi.fn(),
      start: (at: number) => this.starts.push({ at, duration: source.buffer?.duration ?? 0 })
    }

    return source
  }

  constructor() {
    FakeAudioContext.instances.push(this)
  }
}

// 0.1 s of 24 kHz mono 16-bit PCM.
const CHUNK_BYTES = 4_800

/** Largest silence between consecutive scheduled chunks, in seconds. */
const maxGap = (starts: { at: number; duration: number }[]) =>
  Math.max(0, ...starts.slice(1).map((s, i) => s.at - (starts[i].at + starts[i].duration)))

describe('streaming PCM prebuffer', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    FakeSocket.instances = []
    FakeAudioContext.instances = []
    vi.stubGlobal('WebSocket', FakeSocket)
    vi.stubGlobal('AudioContext', FakeAudioContext)
    vi.stubGlobal('hermesDesktop', { getConnection: vi.fn(async () => ({ profile: 'test' })) })
    $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  async function open() {
    const session = await startSpeechStream({ source: 'voice-conversation' })
    const ws = FakeSocket.instances[0]

    ws.readyState = FakeSocket.OPEN
    ws.onopen?.()
    ws.onmessage?.({ data: JSON.stringify({ type: 'start', sample_rate: 24_000 }) })

    return { context: FakeAudioContext.instances[0], session, ws }
  }

  it('keeps playback gapless when a chunk arrives slightly late', async () => {
    const { context, session, ws } = await open()

    ws.onmessage?.({ data: new ArrayBuffer(CHUNK_BYTES) })
    context.currentTime = 0.25 // 150 ms later: jitter, but inside any sane prebuffer
    ws.onmessage?.({ data: new ArrayBuffer(CHUNK_BYTES) })

    expect(context.starts).toHaveLength(2)
    expect(maxGap(context.starts)).toBeCloseTo(0, 6)
    stopVoicePlayback()
    await session?.done
  })

  it('schedules every chunk back-to-back after the prebuffer (no audio skipped)', async () => {
    const { context, session, ws } = await open()

    for (let i = 0; i < 5; i += 1) {
      ws.onmessage?.({ data: new ArrayBuffer(CHUNK_BYTES) })
      context.currentTime += 0.08 // chunks arrive faster than realtime
    }

    expect(context.starts).toHaveLength(5)
    expect(context.starts[0].at).toBeGreaterThanOrEqual(0.1)
    expect(maxGap(context.starts)).toBeCloseTo(0, 6)
    stopVoicePlayback()
    await session?.done
  })

  it('widens the lead after a real underrun so the next late chunk is absorbed', async () => {
    const { context, session, ws } = await open()

    ws.onmessage?.({ data: new ArrayBuffer(CHUNK_BYTES) })
    context.currentTime = 2 // stall far beyond the buffer: unavoidable gap
    ws.onmessage?.({ data: new ArrayBuffer(CHUNK_BYTES) })
    const resumedAt = context.starts[1].at

    expect(resumedAt - 2).toBeGreaterThan(0.2) // rebuffered, larger than the first lead
    context.currentTime = resumedAt + 0.04 // next chunk late again, inside the new cushion
    ws.onmessage?.({ data: new ArrayBuffer(CHUNK_BYTES) })

    const [, second, third] = context.starts

    expect(third.at - (second.at + second.duration)).toBeCloseTo(0, 6)
    stopVoicePlayback()
    await session?.done
  })
})
