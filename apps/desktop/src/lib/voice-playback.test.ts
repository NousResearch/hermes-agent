// @vitest-environment jsdom
// Teardown contract for voice-playback (#91991): a barge-in (stopVoicePlayback)
// must drain EVERY live playback — streaming sessions (WebSocket + AudioContext)
// and data-URL audio elements — and a settled session must never resume or
// write stale state into a newer turn.

import type * as SharedTypes from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import { audibleSpeechBetween } from './voice-audible-speech'
import { playSpeechText, startSpeechStream, stopVoicePlayback } from './voice-playback'

const gateway = vi.hoisted(() => {
  let nextUrl: string | null = 'ws://gateway.test/api/ws'

  return {
    currentUrl: () => nextUrl,
    setNextUrl: (url: string | null) => {
      nextUrl = url
    }
  }
})

vi.mock('@hermes/shared', async importOriginal => {
  const actual = await importOriginal<typeof SharedTypes>()

  return {
    ...actual,
    resolveGatewayWsUrl: async () => gateway.currentUrl()
  }
})

const directVoice = vi.hoisted(() => ({
  config: null as null | {
    api_key: string
    base_url: string
    min_len: number
    mode: 'direct'
    model: string
    provider: string
    voice: string
    wire: 'openai-tts'
  },
  synthesize: vi.fn<(tts: unknown, text: string) => Promise<ArrayBuffer>>(async () => new ArrayBuffer(16))
}))

vi.mock('@/lib/voice-client-direct', () => ({
  directTtsConfig: async () => directVoice.config,
  synthesizeSpeechClientDirect: (tts: unknown, text: string) => directVoice.synthesize(tts, text)
}))

vi.mock('@/hermes', () => ({
  getApiRequestProfile: () => null,
  getApiRequestConnection: () => null,
  speakText: vi.fn(async () => ({
    data_url: 'data:audio/mpeg;base64,AAAA',
    mime_type: 'audio/mpeg',
    ok: true
  }))
}))

class FakeSocket {
  static readonly OPEN = 1
  static readonly CONNECTING = 0
  static instances: FakeSocket[] = []

  binaryType = 'blob'
  readyState = FakeSocket.CONNECTING
  sent: string[] = []
  url: string

  close = vi.fn(() => {
    this.readyState = 3
  })
  send = vi.fn((data: string) => {
    this.sent.push(data)
  })

  onopen: (() => void) | null = null
  onmessage: ((event: { data: string | ArrayBuffer }) => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null

  constructor(url: string) {
    this.url = url
    FakeSocket.instances.push(this)
  }

  serverOpen() {
    this.readyState = FakeSocket.OPEN
    this.onopen?.()
  }

  serverFrame(frame: object) {
    this.onmessage?.({ data: JSON.stringify(frame) })
  }

  serverPcm(bytes: number) {
    this.onmessage?.({ data: new ArrayBuffer(bytes) })
  }

  serverClose() {
    this.onclose?.()
  }

  serverError() {
    this.onerror?.()
  }
}

class FakeAudioContext {
  static instances: FakeAudioContext[] = []

  closed = false
  currentTime = 0
  destination = {}
  state = 'running'

  close = vi.fn(() => {
    this.closed = true

    return Promise.resolve()
  })
  resume = vi.fn(() => Promise.resolve())
  createBuffer = vi.fn((_channels: number, length: number, rate: number) => ({
    duration: length / rate,
    getChannelData: () => new Float32Array(length)
  }))
  createBufferSource = vi.fn(() => ({
    buffer: null as unknown,
    connect: vi.fn(),
    start: vi.fn()
  }))

  constructor() {
    FakeAudioContext.instances.push(this)
  }
}

class FakeAudio {
  static instances: FakeAudio[] = []

  paused = false
  src: string

  addEventListener = vi.fn()
  load = vi.fn()
  pause = vi.fn(() => {
    this.paused = true
  })
  play = vi.fn(() => {
    this.paused = false

    return Promise.resolve()
  })
  removeEventListener = vi.fn()

  constructor(src: string) {
    this.src = src
    FakeAudio.instances.push(this)
  }
}

async function liveSession() {
  const session = await startSpeechStream({ source: 'voice-conversation' })

  if (!session) {
    throw new Error('expected a live speech stream')
  }

  return session
}

describe('voice-playback teardown (#91991)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    FakeSocket.instances = []
    FakeAudioContext.instances = []
    FakeAudio.instances = []
    directVoice.config = null
    directVoice.synthesize.mockReset().mockImplementation(async () => new ArrayBuffer(16))
    gateway.setNextUrl('ws://gateway.test/api/ws')
    vi.stubGlobal('WebSocket', FakeSocket)
    vi.stubGlobal('AudioContext', FakeAudioContext)
    vi.stubGlobal('Audio', FakeAudio)
    vi.stubGlobal('hermesDesktop', { getConnection: vi.fn(async () => ({ profile: 'test' })) })
    $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it('abandons a stream start that crosses a stop instead of resuming playback', async () => {
    // Stream discovery (gateway connection) is in flight when the user barges.
    const pending = startSpeechStream({ source: 'voice-conversation' })

    stopVoicePlayback()

    const session = await pending

    expect(session).toBeNull()
    expect(FakeSocket.instances).toHaveLength(0)
    expect($voicePlayback.get().status).toBe('idle')
  })

  it('does not let a settled session reset the playback state of a newer turn', async () => {
    const first = await liveSession()
    const second = await liveSession()

    // Starting the second session settles the first (its socket closes), but
    // the settled session's completion callback must not stomp the state the
    // newer session just wrote.
    expect(FakeSocket.instances[0]?.close).toHaveBeenCalled()
    expect($voicePlayback.get().status).toBe('preparing')

    stopVoicePlayback()
  })

  it('a barge-in closes the socket and audio context of a live streaming session and settles it', async () => {
    const session = await liveSession()
    const ws = FakeSocket.instances[0]

    ws.serverOpen()
    ws.serverFrame({ type: 'start', sample_rate: 24_000 })
    ws.serverPcm(64)

    expect($voicePlayback.get().status).toBe('speaking')

    stopVoicePlayback()

    expect(ws.close).toHaveBeenCalled()
    expect(FakeAudioContext.instances[0]?.closed).toBe(true)
    expect($voicePlayback.get().status).toBe('idle')
    await expect(session.done).resolves.toBe('done')

    // A settled session can no longer feed text — nothing reaches the socket.
    const sentBefore = ws.sent.length

    session.append('stale text')
    session.finish()

    expect(ws.sent.length).toBe(sentBefore)
  })

  it('a barge-in during the drain window settles the session and the late drain is a no-op', async () => {
    const session = await liveSession()
    const ws = FakeSocket.instances[0]

    ws.serverOpen()
    ws.serverFrame({ type: 'start', sample_rate: 24_000 })
    ws.serverPcm(64)
    ws.serverFrame({ type: 'end' }) // drains, then settles — timer pending

    stopVoicePlayback()

    await expect(session.done).resolves.toBe('done')
    expect(ws.close).toHaveBeenCalled()

    // The pending drain timer fires later — it must not double-settle or
    // disturb anything that started since.
    await vi.runOnlyPendingTimersAsync()

    expect($voicePlayback.get().status).toBe('idle')
  })

  it('a barge-in cuts a data-url playback and clears the audio element', async () => {
    gateway.setNextUrl(null) // no streaming endpoint → data-url fallback

    const playback = playSpeechText('hello world', { messageId: 'm1', source: 'read-aloud' })

    await vi.advanceTimersByTimeAsync(0)

    expect($voicePlayback.get().status).toBe('speaking')
    expect(FakeAudio.instances).toHaveLength(1)

    stopVoicePlayback()

    expect(FakeAudio.instances[0]?.pause).toHaveBeenCalled()
    expect(FakeAudio.instances[0]?.src).toBe('')
    expect(FakeAudio.instances[0]?.load).toHaveBeenCalled()
    expect($voicePlayback.get().status).toBe('idle')
    await expect(playback).resolves.toBe(false)
  })

  it('one stop drains BOTH of two overlapping streaming sessions (#91991)', async () => {
    // The reported overlap: session A is live with an open AudioContext;
    // session B starts (its stopVoicePlayback drains A under the Set
    // registry — the old single currentStop slot left A's socket open and
    // its done unsettled). A final explicit stop must still tear down
    // everything that is live.
    const first = await liveSession()

    const firstWs = FakeSocket.instances[0]

    firstWs.serverOpen()
    firstWs.serverFrame({ type: 'start', sample_rate: 24_000 })
    firstWs.serverPcm(64)
    first.append('turn one')

    const second = await liveSession()

    const secondWs = FakeSocket.instances[1]

    secondWs.serverOpen()
    secondWs.serverFrame({ type: 'start', sample_rate: 24_000 })
    secondWs.serverPcm(64)
    second.append('turn two')

    // Starting B drained A: both its socket and its AudioContext are gone.
    await expect(first.done).resolves.toBe('done')
    expect(firstWs.close).toHaveBeenCalled()
    expect(FakeAudioContext.instances[0]?.closed).toBe(true)

    stopVoicePlayback()

    await expect(second.done).resolves.toBe('done')
    expect(secondWs.close).toHaveBeenCalled()
    expect(FakeAudioContext.instances[1]?.closed).toBe(true)
    expect($voicePlayback.get().status).toBe('idle')
  })

  // HADESK-565: the voice echo guard drops a transcript that matches audible
  // reply text, so text only counts as audible once play() really started. A
  // rejected output device played nothing: no `speaking`, nothing to echo.
  it.each<[string, boolean]>([
    ['resolves', true],
    ['rejects', false]
  ])('a data-url play() that %s reports speaking and audible text: %s', async (_label, plays) => {
    gateway.setNextUrl(null)
    const text = `deploy to the staging server ${plays}`
    const statuses: string[] = []
    const unsubscribe = $voicePlayback.subscribe(state => statuses.push(state.status))

    vi.stubGlobal(
      'Audio',
      class extends FakeAudio {
        play = vi.fn(() => (plays ? Promise.resolve() : Promise.reject(new Error('NotAllowedError'))))
      }
    )

    const playback = playSpeechText(text, { messageId: 'm2', source: 'voice-conversation' })
    playback.catch(() => undefined)
    await vi.advanceTimersByTimeAsync(0)
    unsubscribe()

    expect(statuses.includes('speaking')).toBe(plays)
    expect(audibleSpeechBetween(0, Date.now()).includes(text)).toBe(plays)
    stopVoicePlayback()
  })

  // HADESK-565: relay PCM carries no text, so a streamed reply's text becomes
  // audible (echo-guard evidence) only when the server ended it and it
  // drained. A barge mid-stream leaves which sentences played unknown.
  it.each<[string, boolean]>([
    ['ends and drains', true],
    ['is cut mid-stream', false]
  ])('a relay reply that %s marks its text audible: %s', async (_label, completes) => {
    const text = `Should I use the staging server ${completes}?`
    const session = await liveSession()
    const ws = FakeSocket.instances[0]

    ws.serverOpen()
    session.append(text)
    session.finish()
    ws.serverFrame({ type: 'start', sample_rate: 24_000 })
    ws.serverPcm(64)

    if (completes) {
      ws.serverFrame({ type: 'end' })
      await vi.advanceTimersByTimeAsync(1_000)
    } else {
      stopVoicePlayback()
    }

    await expect(session.done).resolves.toBe('done')
    expect(audibleSpeechBetween(0, Date.now()).includes(text)).toBe(completes)
  })

  it('ignores late WebSocket start and PCM frames delivered after stopVoicePlayback()', async () => {
    const session = await liveSession()
    const ws = FakeSocket.instances[0]
    const savedOnMessage = ws.onmessage

    stopVoicePlayback()
    await expect(session.done).resolves.toBe('done')

    // Even if a queued message callback fires after close, it must not open a
    // new AudioContext or flip playback state back to speaking.
    savedOnMessage?.({ data: JSON.stringify({ sample_rate: 24_000, type: 'start' }) })
    savedOnMessage?.({ data: new ArrayBuffer(64) })

    expect(FakeAudioContext.instances).toHaveLength(0)
    expect($voicePlayback.get().status).toBe('idle')
  })

  it('settles a client-direct session as done (not fallback) when barged before the first audio arrives', async () => {
    directVoice.config = {
      api_key: 'k',
      base_url: 'https://tts.test/v1',
      min_len: 10,
      mode: 'direct',
      model: 'tts-1',
      provider: 'openai',
      voice: 'alloy',
      wire: 'openai-tts'
    }

    let resolveSynthesis!: (bytes: ArrayBuffer) => void
    directVoice.synthesize.mockImplementationOnce(
      () =>
        new Promise<ArrayBuffer>(resolve => {
          resolveSynthesis = resolve
        })
    )

    const session = await liveSession()
    session.append('First sentence ready for synthesis. Second sentence queued.')
    session.finish()

    // Barge arrives before the first provider response lands (started === false).
    stopVoicePlayback()

    await expect(session.done).resolves.toBe('done')
    expect($voicePlayback.get().status).toBe('idle')

    // Late synthesis completion must not play audio or synthesize the queued second sentence.
    resolveSynthesis(new ArrayBuffer(32))
    await vi.advanceTimersByTimeAsync(0)

    expect(FakeAudio.instances).toHaveLength(0)
    expect(directVoice.synthesize).toHaveBeenCalledTimes(1)
  })

  it('cuts current client-direct audio and drops queued sentences on stopVoicePlayback()', async () => {
    directVoice.config = {
      api_key: 'k',
      base_url: 'https://tts.test/v1',
      min_len: 10,
      mode: 'direct',
      model: 'tts-1',
      provider: 'openai',
      voice: 'alloy',
      wire: 'openai-tts'
    }

    const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:sentence-1')
    const revokeObjectURL = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined)

    try {
      const session = await liveSession()
      session.append('First sentence to play aloud. Second sentence should stay silent.')
      session.finish()

      await vi.advanceTimersByTimeAsync(0)

      expect(FakeAudio.instances).toHaveLength(1)
      expect($voicePlayback.get().status).toBe('speaking')

      stopVoicePlayback()

      await expect(session.done).resolves.toBe('done')
      await vi.advanceTimersByTimeAsync(0)

      expect(FakeAudio.instances[0]?.pause).toHaveBeenCalled()
      expect(FakeAudio.instances[0]?.src).toBe('')
      expect(revokeObjectURL).toHaveBeenCalledWith('blob:sentence-1')
      expect(directVoice.synthesize).toHaveBeenCalledTimes(1)
      expect(FakeAudio.instances).toHaveLength(1)
      expect($voicePlayback.get().status).toBe('idle')
    } finally {
      createObjectURL.mockRestore()
      revokeObjectURL.mockRestore()
    }
  })
})
