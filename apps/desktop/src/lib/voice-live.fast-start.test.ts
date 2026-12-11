// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'

// A call must not wait seconds for ICE gathering to report "complete": the vendor answers with
// the candidates it has, so the SDP offer goes out after a short cap.

const handlers: VoiceLiveHandlers = {
  onClosed: () => undefined,
  onDelegation: () => undefined,
  onError: () => undefined
}

function installPeerThatNeverFinishesGathering() {
  const PeerConnection = class {
    addEventListener = () => undefined
    removeEventListener = () => undefined
    connectionState = 'new'
    createDataChannel = () => ({ addEventListener: () => undefined, readyState: 'connecting', send: () => undefined })
    createOffer = async () => ({})
    iceGatheringState = 'gathering'
    localDescription = { sdp: 'v=0\r\n' }
    setLocalDescription = async () => undefined
    setRemoteDescription = async () => undefined
  }

  Object.defineProperty(globalThis, 'RTCPeerConnection', { configurable: true, value: PeerConnection })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [], getTracks: () => [] }) }
  })
  const api = vi.fn(async (_request: Record<string, unknown>) => ({
    ok: true,
    session: { id: 's1' },
    transport: { sdp: 'answer', type: 'answer' }
  }))
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return api
}

afterEach(() => {
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('GPT-Live fast start', () => {
  it('sends the offer within half a second even when gathering never completes', async () => {
    vi.useFakeTimers()
    const api = installPeerThatNeverFinishesGathering()
    const started = new VoiceLiveSession(handlers).start([])

    await vi.advanceTimersByTimeAsync(500)
    await started

    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0]).toMatchObject({ body: { engine: 'gpt-live', sdp: 'v=0\r\n' } })
  })
})
