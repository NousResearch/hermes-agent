// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { VoiceLiveSession } from './voice-live'
import * as video from './voice-live-camera'

afterEach(() => {
  video.$cameraOffers.set(false)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(navigator, 'mediaDevices')
})

function setup(reject: boolean, reason = 'Video not supported', model = 'gpt-live-1.2-codex') {
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined)
  const offers: string[] = []
  const capture = vi.fn(async () => ({ getTracks: () => [], getAudioTracks: () => [] }))
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia: capture } })
  vi.stubGlobal('RTCPeerConnection', class {
    iceGatheringState = 'complete'
    localDescription = { sdp: 'audio' }
    addEventListener = vi.fn()
    close = vi.fn()
    createDataChannel = () => ({ addEventListener: vi.fn(), close: vi.fn() })
    addTransceiver() {
      this.localDescription.sdp = 'audio+video'
      return { currentDirection: 'sendonly' }
    }
    createOffer = async () => offers.push(this.localDescription.sdp)
    setLocalDescription = vi.fn()
    setRemoteDescription = vi.fn()
  })
  vi.stubGlobal('hermesDesktop', {
    api: async ({ path, body }: { path: string; body?: { sdp: string } }) => {
      if (path.endsWith('/status')) return { ok: true, engines: { 'gpt-live': { model } } }
      if (reason === 'unknown') return { ok: false, error: 'timeout' }
      if (reject && body?.sdp === 'audio+video') throw new Error(reason)
      return { ok: true, protocol: 'frameless_bidi', transport: { sdp: 'answer' } }
    }
  })
  const session = new VoiceLiveSession({ onClosed: vi.fn(), onDelegation: vi.fn(), onError: vi.fn() })
  return { session, offers, capture }
}

it.each(['gpt-live-1.1', 'gpt-live-1.1-codex'])('keeps %s audio-only even with opt-in', async model => {
  const f = setup(false, undefined, model)
  video.$cameraOffers.set(true)
  await f.session.start([])
  expect(f.offers).toEqual(['audio'])
  expect(video.$callCamera.get()).toBeNull()
  f.session.close()
})

it('does not retry an ambiguous failed session response', async () => {
  const f = setup(false, 'unknown', 'gpt-live-1.2')
  video.$cameraOffers.set(true)
  await expect(f.session.start([])).rejects.toThrow()
  expect(f.offers).toEqual(['audio+video'])
  f.session.close()
})

it('retries rejected video once with a fresh audio offer and the same microphone', async () => {
  const f = setup(true)
  video.$cameraOffers.set(true)
  await f.session.start([])
  expect(f.offers).toEqual(['audio+video', 'audio'])
  expect(f.capture).toHaveBeenCalledOnce()
  f.session.close()
})

it('exposes the negotiated sender without opening the camera and removes it on close', async () => {
  const f = setup(false)
  video.$cameraOffers.set(true)
  await f.session.start([])
  expect(f.offers).toEqual(['audio+video'])
  expect(f.capture).toHaveBeenCalledOnce()
  expect(video.$callCamera.get()?.state.get()).toBe('off')
  f.session.close()
  expect(video.$callCamera.get()).toBeNull()
})

it('falls back on a subscription refusing the offer without naming video', async () => {
  const f = setup(true, 'GPT-Live: OpenAI refused your ChatGPT sign-in for voice (400: invalid offer).')
  video.$cameraOffers.set(true)
  await f.session.start([])
  expect(f.offers).toEqual(['audio+video', 'audio'])
  f.session.close()
})

it('does not duplicate a possibly billed session on timeout', async () => {
  const f = setup(true, 'SDP request timed out')
  video.$cameraOffers.set(true)
  await expect(f.session.start([])).rejects.toThrow('timed out')
  expect(f.offers).toEqual(['audio+video'])
  f.session.close()
})
