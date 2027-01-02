// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { VoiceLiveSession } from './voice-live'

// Hanging up while GPT-Live is still connecting must not leave the mic open or
// finish the WebRTC handshake for a call nobody is on.

function install() {
  const track = { enabled: true, stop: vi.fn() }
  const stream = { getAudioTracks: () => [track], getTracks: () => [track] }
  let grantMic: (value: typeof stream) => void = () => undefined
  let answerPost: (value: unknown) => void = () => undefined
  const createDataChannel = vi.fn(() => ({
    addEventListener: () => undefined,
    close: () => undefined,
    readyState: 'connecting'
  }))
  const setRemoteDescription = vi.fn(async () => undefined)

  const PeerConnection = class {
    addEventListener = () => undefined
    addTrack = () => undefined
    close = () => undefined
    connectionState = 'new'
    createDataChannel = createDataChannel
    createOffer = async () => ({})
    iceGatheringState = 'complete'
    localDescription = { sdp: 'v=0\r\n' }
    setLocalDescription = async () => undefined
    setRemoteDescription = setRemoteDescription
  }

  Object.defineProperty(globalThis, 'RTCPeerConnection', { configurable: true, value: PeerConnection })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn(() => new Promise(resolve => (grantMic = resolve))) }
  })
  const api = vi.fn(() => new Promise(resolve => (answerPost = resolve)))
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return {
    answerPost: () => answerPost({ ok: true, session: { id: 's1' }, transport: { sdp: 'answer', type: 'answer' } }),
    api,
    createDataChannel,
    grantMic: () => grantMic(stream),
    setRemoteDescription,
    track
  }
}

const handlers = { onClosed: vi.fn(), onDelegation: () => undefined, onError: () => undefined }

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('GPT-Live hangup while connecting', () => {
  it('stops a mic granted after the hangup and never negotiates', async () => {
    const rig = install()
    const session = new VoiceLiveSession(handlers)
    const started = session.start([]).catch(() => undefined)

    session.close()
    rig.grantMic()
    await started

    expect(rig.track.stop).toHaveBeenCalled()
    expect(rig.createDataChannel).not.toHaveBeenCalled()
    expect(rig.api).not.toHaveBeenCalled()
  })

  it('does not apply the answer when the hangup lands during the session request', async () => {
    const rig = install()
    const session = new VoiceLiveSession(handlers)
    const started = session.start([]).catch(() => undefined)

    rig.grantMic()
    await vi.waitFor(() => expect(rig.api).toHaveBeenCalled())
    session.close()
    rig.answerPost()
    await started

    expect(rig.track.stop).toHaveBeenCalled()
    expect(rig.setRemoteDescription).not.toHaveBeenCalled()
  })
})
