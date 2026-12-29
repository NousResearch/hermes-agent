// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'

import { VoiceLiveSession } from './voice-live'

// A GPT-Live call on Nous credits is billed by the Nous tool gateway until the session is closed
// there. Hanging up (or the call dropping) must ask the backend, which holds the Nous token, to
// release it, exactly once; a call on the user's own credentials has nothing to release.

const RELEASE = '/api/audio/voice-live/release'

function install(answer: Record<string, unknown>) {
  const channel: Record<string, (event?: unknown) => void> = {}
  // What the call sent on the data channel (`open()` it first; it starts connecting).
  const sent: Array<{ type: string }> = []

  const dataChannel = {
    addEventListener: (name: string, listener: (event?: unknown) => void) => (channel[name] = listener),
    close: () => undefined,
    readyState: 'connecting',
    send: (raw: string) => sent.push(JSON.parse(raw) as { type: string })
  }
  const track = { enabled: true, stop: vi.fn() }
  const stream = { getAudioTracks: () => [track], getTracks: () => [track] }

  const PeerConnection = class {
    addEventListener = () => undefined
    addTrack = () => undefined
    close = () => undefined
    connectionState = 'new'
    createDataChannel = () => dataChannel
    createOffer = async () => ({})
    iceGatheringState = 'complete'
    localDescription = { sdp: 'v=0\r\n' }
    setLocalDescription = async () => undefined
    setRemoteDescription = async () => undefined
  }

  Object.defineProperty(globalThis, 'RTCPeerConnection', {
    configurable: true,
    value: PeerConnection
  })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn(async () => stream) }
  })
  // `answers`: what each release request gets, in order ('network' throws); then a confirmed close.
  const gate = { answers: [] as Array<'network' | Record<string, unknown>>, release: Promise.resolve() }
  const api = vi.fn(async (request: { path: string }) => {
    if (request.path !== RELEASE) {
      return { ok: true, transport: { sdp: 'answer', type: 'answer' }, ...answer }
    }

    await gate.release
    const next = gate.answers.shift() ?? { ok: true, released: true, retry: false }

    if (next === 'network') {
      throw new Error('backend unreachable')
    }

    return next
  })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api }
  })

  const releases = () =>
    api.mock.calls.map(([request]) => request as { body?: unknown; path: string }).filter(r => r.path === RELEASE)

  const open = () => {
    dataChannel.readyState = 'open'
    channel.open?.()
  }

  return { channel, gate, open, releases, sent, track }
}

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('GPT-Live release on Nous credits', () => {
  it('releases the gateway session once when the user hangs up', async () => {
    const rig = install({ release_id: 'olg_1', session: { id: 'olg_1' } })
    const onClosed = vi.fn()
    const session = new VoiceLiveSession({
      onClosed,
      onDelegation: () => undefined,
      onError: () => undefined
    })
    await session.start([])

    session.close()
    await vi.waitFor(() => expect(onClosed).toHaveBeenCalled())

    expect(rig.releases()).toEqual([
      expect.objectContaining({
        body: { engine: 'gpt-live', release_id: 'olg_1' }
      })
    ])
  })

  it('stops sending the microphone the moment the user hangs up, before the release answers', async () => {
    const rig = install({ release_id: 'olg_3', session: { id: 'olg_3' } })
    rig.gate.release = new Promise(() => undefined)
    const session = new VoiceLiveSession({ onClosed: vi.fn(), onDelegation: () => undefined, onError: () => undefined })
    await session.start([])

    session.close()

    expect(rig.track.stop).toHaveBeenCalled()
    expect(rig.releases()).toHaveLength(1)
  })

  it('sends session.close on the data channel at once, whatever the gateway release is doing', async () => {
    const rig = install({ release_id: 'olg_5', session: { id: 'olg_5' } })
    rig.gate.release = new Promise(() => undefined)
    const session = new VoiceLiveSession({ onClosed: vi.fn(), onDelegation: () => undefined, onError: () => undefined })
    await session.start([])
    rig.open()

    session.close()

    expect(rig.sent.map(event => event.type)).toContain('session.close')
    expect(rig.releases()).toHaveLength(1)
  })

  it('asks for the release once, best effort: a failed release is never retried', async () => {
    const rig = install({ release_id: 'olg_6', session: { id: 'olg_6' } })
    rig.gate.answers.push('network', 'network', 'network')
    const onClosed = vi.fn()
    const session = new VoiceLiveSession({ onClosed, onDelegation: () => undefined, onError: () => undefined })
    await session.start([])
    vi.useFakeTimers()

    try {
      session.close()
      rig.channel.close?.()
      await vi.advanceTimersByTimeAsync(120_000)
    } finally {
      vi.useRealTimers()
    }

    expect(rig.releases()).toHaveLength(1)
    expect(onClosed).toHaveBeenCalledTimes(1)
  })

  it('releases on the profile the call was created on, even after a profile switch', async () => {
    setApiRequestProfile('work')
    const rig = install({ release_id: 'olg_4', session: { id: 'olg_4' } })
    const onClosed = vi.fn()
    const session = new VoiceLiveSession({ onClosed, onDelegation: () => undefined, onError: () => undefined })
    await session.start([])

    setApiRequestProfile('home')
    session.close()
    await vi.waitFor(() => expect(onClosed).toHaveBeenCalled())
    setApiRequestProfile(null)

    expect(rig.releases()).toEqual([expect.objectContaining({ profile: 'work' })])
  })

  it('releases on the gateway the call was created on, even after a gateway switch', async () => {
    setApiRequestConnection('remote-a')
    const rig = install({ release_id: 'olg_5', session: { id: 'olg_5' } })
    const onClosed = vi.fn()
    const session = new VoiceLiveSession({ onClosed, onDelegation: () => undefined, onError: () => undefined })
    await session.start([])

    setApiRequestConnection('remote-b')
    session.close()
    await vi.waitFor(() => expect(onClosed).toHaveBeenCalled())
    setApiRequestConnection(null)

    expect(rig.releases()).toEqual([expect.objectContaining({ connectionId: 'remote-a' })])
  })

  it('releases the gateway session when the call drops without a hang-up', async () => {
    const rig = install({ release_id: 'olg_2', session: { id: 'olg_2' } })
    const onClosed = vi.fn()
    const session = new VoiceLiveSession({
      onClosed,
      onDelegation: () => undefined,
      onError: () => undefined
    })
    await session.start([])

    rig.channel.close?.()

    expect(onClosed).toHaveBeenCalledWith('connection_lost', null)
    expect(rig.releases()).toEqual([
      expect.objectContaining({
        body: { engine: 'gpt-live', release_id: 'olg_2' }
      })
    ])
  })

  it("asks for no release on a call that runs on the user's own credentials", async () => {
    const rig = install({ session: { id: 'live_own_key' } })
    const onClosed = vi.fn()
    const session = new VoiceLiveSession({
      onClosed,
      onDelegation: () => undefined,
      onError: () => undefined
    })
    await session.start([])

    session.close()

    expect(onClosed).toHaveBeenCalled()
    expect(rig.releases()).toEqual([])
  })

  it('after hang-up, only session.closed is heard: late transcripts and errors are dropped', async () => {
    const rig = install({ session: { id: 'live_own_key' } })
    const onClosed = vi.fn()
    const onError = vi.fn()
    const onTranscript = vi.fn()
    const session = new VoiceLiveSession({ onClosed, onDelegation: () => undefined, onError, onTranscript })
    await session.start([])
    rig.open()
    const deliver = (event: Record<string, unknown>) => rig.channel.message?.({ data: JSON.stringify(event) })
    const words = { delta: 'book a table', end_ms: 900, start_ms: 100, type: 'session.input_transcript.delta' }
    const error = { error: { code: 'server_error', message: 'stale' }, type: 'error' }

    deliver(words)
    expect(onTranscript).toHaveBeenCalledTimes(1)

    session.close()
    deliver(words)
    deliver(error)
    deliver({ delta: 'goodbye', type: 'session.output_transcript.delta' })

    expect(onTranscript).toHaveBeenCalledTimes(1)
    expect(onError).not.toHaveBeenCalled()

    deliver({ reason: 'client_closed', type: 'session.closed', usage: { seconds: 4 } })
    expect(onClosed).toHaveBeenCalledWith('client_closed', 4)
  })
})
