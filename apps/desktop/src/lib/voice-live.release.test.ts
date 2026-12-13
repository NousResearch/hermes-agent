// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestProfile } from '@/api/client'

import { VoiceLiveSession } from './voice-live'

// A GPT-Live call on Nous credits is billed by the Nous tool gateway until the session is closed
// there. Hanging up (or the call dropping) must ask the backend, which holds the Nous token, to
// release it, exactly once; a call on the user's own credentials has nothing to release.

const RELEASE = '/api/audio/voice-live/release'

function install(answer: Record<string, unknown>) {
  const channel: Record<string, (event?: unknown) => void> = {}
  const track = { enabled: true, stop: vi.fn() }
  const stream = { getAudioTracks: () => [track], getTracks: () => [track] }

  const PeerConnection = class {
    addEventListener = () => undefined
    addTrack = () => undefined
    close = () => undefined
    connectionState = 'new'
    createDataChannel = () => ({
      addEventListener: (name: string, listener: (event?: unknown) => void) => (channel[name] = listener),
      close: () => undefined,
      readyState: 'connecting'
    })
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
  const gate = { release: Promise.resolve() }
  const api = vi.fn(async (request: { path: string }) => {
    if (request.path === RELEASE) {
      await gate.release
    }

    return respond(request)
  })
  const respond = (request: { path: string }) =>
    request.path === RELEASE
      ? { ok: true, released: true }
      : { ok: true, transport: { sdp: 'answer', type: 'answer' }, ...answer }
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api }
  })

  const releases = () =>
    api.mock.calls.map(([request]) => request as { body?: unknown; path: string }).filter(r => r.path === RELEASE)

  return { channel, gate, releases, track }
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

    expect(rig.track.enabled).toBe(false)
    expect(rig.releases()).toHaveLength(1)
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
})
