// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { VoiceLiveSession } from './voice-live'

// Hanging up is terminal for what the user hears and what the call hears: the microphone and the
// talk-over detector stop at once, and nothing that happens afterwards (a fresh talk-over, a
// capture that finishes starting late) can bring the voice back while the release is pending.

const talkOver = vi.hoisted(() => ({
  io: null as null | { onTalkOver: () => void },
  tap: { close: vi.fn() },
  ready: null as null | Promise<unknown>
}))

vi.mock('./voice-talk-over', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  openTalkOverTap: (_mic: unknown, io: { onTalkOver: () => void }) => {
    talkOver.io = io

    return talkOver.ready ?? Promise.resolve(talkOver.tap)
  }
}))

function install() {
  const track = { enabled: true, stop: vi.fn() }
  const stream = { getAudioTracks: () => [track], getTracks: () => [track] }

  Object.defineProperty(globalThis, 'RTCPeerConnection', {
    configurable: true,
    value: class {
      addEventListener = () => undefined
      addTrack = () => undefined
      close = () => undefined
      connectionState = 'new'
      createDataChannel = () => ({
        addEventListener: () => undefined,
        close: () => undefined,
        readyState: 'connecting'
      })
      createOffer = async () => ({})
      iceGatheringState = 'complete'
      localDescription = { sdp: 'v=0\r\n' }
      setLocalDescription = async () => undefined
      setRemoteDescription = async () => undefined
    }
  })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn(async () => stream) }
  })
  // The release never answers: the call is mid-hang-up for the whole test.
  const api = vi.fn((request: { path: string }) =>
    request.path.endsWith('/release')
      ? new Promise(() => undefined)
      : Promise.resolve({
          ok: true,
          release_id: 'olg_1',
          session: { id: 'olg_1' },
          transport: { sdp: 'a', type: 'answer' }
        })
  )
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return { track }
}

const audioOf = (session: VoiceLiveSession) => (session as unknown as { audio: HTMLAudioElement }).audio

afterEach(() => {
  vi.useRealTimers()
  talkOver.io = null
  talkOver.ready = null
  talkOver.tap.close.mockClear()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('GPT-Live hang-up is terminal for media', () => {
  it('a new talk-over after hang-up cannot bring the voice back', async () => {
    const rig = install()
    const session = new VoiceLiveSession({ onClosed: vi.fn(), onDelegation: () => undefined, onError: () => undefined })
    await session.start([])
    await vi.waitFor(() => expect(talkOver.io).not.toBeNull())
    vi.useFakeTimers()

    session.close()
    expect(rig.track.stop).toHaveBeenCalled()
    expect(talkOver.tap.close).toHaveBeenCalled()

    // A detector event arriving after the hang-up, then every hold timer running out.
    talkOver.io?.onTalkOver()
    vi.advanceTimersByTime(10_000)

    expect(audioOf(session).muted).toBe(true)
  })

  it('closes a talk-over capture that finishes starting after the hang-up', async () => {
    install()
    let ready: (tap: unknown) => void = () => undefined
    talkOver.ready = new Promise(resolve => (ready = resolve))
    const session = new VoiceLiveSession({ onClosed: vi.fn(), onDelegation: () => undefined, onError: () => undefined })
    await session.start([])

    session.close()
    ready(talkOver.tap)
    await vi.waitFor(() => expect(talkOver.tap.close).toHaveBeenCalled())
    talkOver.io?.onTalkOver()

    expect(audioOf(session).muted).toBe(true)
  })
})
