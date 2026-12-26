// @vitest-environment jsdom
// Teardown contract for voice-playback (#91991): a barge-in (stopVoicePlayback)
// must drain EVERY live playback — streaming sessions (WebSocket + AudioContext)
// and data-URL audio elements — and a settled session must never resume or
// write stale state into a newer turn.

import type * as SharedTypes from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import { audibleSpeechBetween } from './voice-audible-speech'
import {
  isVoicePlaybackActive,
  isVoicePlaybackSilenced,
  isVoicePlaybackSounding,
  isVoiceReplyAudible,
  playSpeechText,
  silenceVoicePlayback,
  startSpeechStream,
  stopVoicePlayback
} from './voice-playback'
import { cutMicFrames, type TalkFrame } from './voice-talk-over'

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
  createGain = vi.fn(() => ({ connect: vi.fn(), gain: { value: 1 } }))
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
    gateway.setNextUrl('ws://gateway.test/api/ws')
    vi.stubGlobal('WebSocket', FakeSocket)
    vi.stubGlobal('AudioContext', FakeAudioContext)
    vi.stubGlobal('Audio', FakeAudio)
    vi.stubGlobal('hermesDesktop', { getConnection: vi.fn(async () => ({ profile: 'test' })) })
    $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, sessionId: null, source: null, status: 'idle' })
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

  it('talk-over mutes a live reply in place until the monitor lifts it', async () => {
    const session = await liveSession()
    const ws = FakeSocket.instances[0]

    ws.serverOpen()
    ws.serverFrame({ type: 'start', sample_rate: 24_000 })
    ws.serverPcm(64)
    const output = FakeAudioContext.instances[0].createGain.mock.results[0]?.value as { gain: { value: number } }

    silenceVoicePlayback(true)

    expect(output.gain.value).toBe(0)
    expect(ws.close).not.toHaveBeenCalled()
    expect($voicePlayback.get().status).toBe('speaking')

    // A cough: the reply is heard again.
    silenceVoicePlayback(false)
    expect(output.gain.value).toBe(1)
    stopVoicePlayback()
    await expect(session.done).resolves.toBe('done')
  })

  it('a sentence that starts while a talk-over is pending starts muted', async () => {
    gateway.setNextUrl(null)
    void playSpeechText('First sentence.', { messageId: 'm1', source: 'voice-conversation' })
    await vi.advanceTimersByTimeAsync(0)
    silenceVoicePlayback(true)
    expect(FakeAudio.instances[0]).toMatchObject({ muted: true, paused: false })

    // The sentence fallback stops the previous clip before the next one plays.
    const next = playSpeechText('Second sentence.', { messageId: 'm1', source: 'voice-conversation' })
    await vi.advanceTimersByTimeAsync(0)
    expect(isVoicePlaybackSilenced()).toBe(true)
    expect(FakeAudio.instances[1]).toMatchObject({ muted: true })

    silenceVoicePlayback(false)
    expect(FakeAudio.instances[1]).toMatchObject({ muted: false })
    stopVoicePlayback()
    await expect(next).resolves.toBe(false)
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

  // Speakers: the reply's echo reaches the uncancelled mic copy only while audio comes out. A tool
  // run mid-reply keeps the session (and its 'speaking' status) open in silence; read as the reply
  // being audible, that silence teaches the echo route there is no echo path, and the answer's own
  // echo then reads as the user talking over it.
  it('a silent tool gap inside a live reply does not teach the mic that the speakers have no echo', async () => {
    const session = await liveSession()
    const ws = FakeSocket.instances[0]
    const RATE = 16_000
    const pcmSeconds = (seconds: number) => ws.serverPcm(24_000 * 2 * seconds)
    const processor: { connect: () => void; onaudioprocess: null | ((event: unknown) => void) } = {
      connect: () => undefined,
      onaudioprocess: null
    }

    const micContext = {
      createChannelMerger: () => ({ connect: () => undefined }),
      createGain: () => ({ connect: () => undefined, gain: { value: 1 } }),
      createMediaStreamSource: () => ({ connect: () => undefined }),
      createScriptProcessor: () => processor,
      destination: {},
      sampleRate: RATE
    } as unknown as AudioContext

    const talks: TalkFrame[] = []
    cutMicFrames(
      micContext,
      RATE,
      [{} as MediaStream, {} as MediaStream],
      { onFrame: (_frame, talk) => talks.push(talk), voicePlaying: isVoiceReplyAudible },
      () => false
    )

    ws.serverOpen()
    ws.serverFrame({ type: 'start', sample_rate: 24_000 })
    const playback = FakeAudioContext.instances[0]
    let echoUntil = 0

    // One ~100 ms mic frame: the canceller removes the echo; the uncancelled copy carries it.
    const frame = () => {
      const echo = playback.currentTime < echoUntil
      const level = (rms: number) => new Float32Array(1_600).fill(rms / 32_768)
      const channels = [level(echo ? 20 : 5), level(echo ? 2_000 : 5)]
      processor.onaudioprocess?.({ inputBuffer: { getChannelData: (channel: number) => channels[channel] } })
      playback.currentTime += 0.1
    }

    const speak = (seconds: number) => {
      pcmSeconds(seconds)
      echoUntil = playback.currentTime + 0.05 + seconds
    }

    speak(3) // "Let me check that."
    for (let i = 0; i < 30; i += 1) {
      frame()
    }
    expect(isVoicePlaybackSounding()).toBe(true)

    // A tool runs for 7 s; the speech session stays open.
    for (let i = 0; i < 70; i += 1) {
      frame()
    }

    expect($voicePlayback.get().status).toBe('speaking')
    expect(isVoiceReplyAudible()).toBe(false)

    speak(10) // the answer
    for (let i = 0; i < 100; i += 1) {
      frame()
    }

    expect(talks.filter(talk => talk.uncancelled)).toEqual([])
    expect(talks.filter(talk => talk.talkOver)).toEqual([])
    stopVoicePlayback()
    await expect(session.done).resolves.toBe('done')
  })
})

// Session ownership of the single playback slot. One renderer, one speaker:
// starting a clip in one session takes the speaker over and records WHICH
// session owns it, so sibling sessions' surfaces do not react to it. The bug
// this pins: clicking Read aloud in one chat lit every open chat's pill and
// disabled every other message's button.
describe('voice-playback session ownership', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    FakeSocket.instances = []
    FakeAudioContext.instances = []
    FakeAudio.instances = []
    gateway.setNextUrl('ws://gateway.test/api/ws')
    vi.stubGlobal('WebSocket', FakeSocket)
    vi.stubGlobal('AudioContext', FakeAudioContext)
    vi.stubGlobal('Audio', FakeAudio)
    vi.stubGlobal('hermesDesktop', { getConnection: vi.fn(async () => ({ profile: 'test' })) })
    $voicePlayback.set({
      audioElement: null,
      messageId: null,
      sequence: 0,
      sessionId: null,
      source: null,
      status: 'idle'
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it('stamps the starting session on the playback state', async () => {
    const session = await startSpeechStream({ sessionId: 'session-a', source: 'voice-conversation' })

    expect(session).not.toBeNull()

    const ws = FakeSocket.instances[0]

    ws.serverOpen()
    ws.serverFrame({ type: 'start', sample_rate: 24_000 })
    ws.serverPcm(64)

    expect($voicePlayback.get().status).toBe('speaking')
    expect($voicePlayback.get().sessionId).toBe('session-a')

    stopVoicePlayback()
  })

  it('reports playback as active for the owning session only', async () => {
    const session = await startSpeechStream({ sessionId: 'session-a', source: 'voice-conversation' })

    expect(session).not.toBeNull()

    const ws = FakeSocket.instances[0]

    ws.serverOpen()
    ws.serverFrame({ type: 'start', sample_rate: 24_000 })
    ws.serverPcm(64)

    expect(isVoicePlaybackActive('session-a')).toBe(true)
    // A sibling chat must not believe it is speaking.
    expect(isVoicePlaybackActive('session-b')).toBe(false)
    // No id → the renderer-wide answer, unchanged for callers that want it.
    expect(isVoicePlaybackActive()).toBe(true)

    stopVoicePlayback()
  })

  it('hands the speaker to a second session and leaves it as the owner after a stop', async () => {
    const first = await startSpeechStream({ sessionId: 'session-a', source: 'voice-conversation' })

    if (!first) {
      throw new Error('expected a live speech stream')
    }

    const firstWs = FakeSocket.instances[0]

    firstWs.serverOpen()
    firstWs.serverFrame({ type: 'start', sample_rate: 24_000 })
    firstWs.serverPcm(64)
    expect($voicePlayback.get().sessionId).toBe('session-a')

    // Session B takes the speaker: A's clip is drained, B owns the slot.
    const second = await startSpeechStream({ sessionId: 'session-b', source: 'voice-conversation' })

    expect(second).not.toBeNull()
    await expect(first.done).resolves.toBe('done')
    expect($voicePlayback.get().sessionId).toBe('session-b')
    expect(isVoicePlaybackActive('session-a')).toBe(false)

    stopVoicePlayback()

    // The stop is attributed to B, not to the sibling that was cut earlier.
    expect($voicePlayback.get().status).toBe('idle')
    expect($voicePlayback.get().sessionId).toBe('session-b')
  })
})
