// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $bargeInEnabled } from '@/store/voice-prefs'

import { type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'

// GPT-Live's reply plays from a WebRTC track: the vendor's VAD stops it ~0.8 s into a barge-in.
// The mic's own reading (an uncancelled twin, only when it hears no echo) mutes it locally first.

const handlers: VoiceLiveHandlers = {
  onClosed: () => undefined,
  onDelegation: () => undefined,
  onError: () => undefined
}

function rig() {
  const listeners = {
    message: [] as Array<(event: { data: string }) => void>,
    track: [] as Array<(event: unknown) => void>
  }
  const processors: Array<{ onaudioprocess: ((event: unknown) => void) | null }> = []
  /** Peak of the remote track's waveform, 0..127, as the speaking probe's analyser reads it. */
  const remote = { peak: 0 }

  const channel = {
    addEventListener: (type: string, listener: (event: { data: string }) => void) => {
      if (type === 'message') {
        listeners.message.push(listener)
      }
    },
    close: () => undefined,
    readyState: 'open' as const,
    send: () => undefined
  }

  const PeerConnection = class {
    connectionState = 'new'
    iceGatheringState = 'complete'
    localDescription = { sdp: 'v=0\r\n' }
    addEventListener = (type: string, listener: (event: unknown) => void) => {
      if (type === 'track') {
        listeners.track.push(listener)
      }
    }
    addTrack = () => undefined
    close = () => undefined
    createDataChannel = () => channel
    createOffer = async () => ({})
    setLocalDescription = async () => undefined
    setRemoteDescription = async () => undefined
  }

  class FakeAudioContext {
    readonly sampleRate: number
    readonly destination = {}
    readonly currentTime = 0
    constructor(options?: { sampleRate?: number }) {
      this.sampleRate = options?.sampleRate ?? 48_000
    }
    createMediaStreamSource() {
      return { connect: () => undefined }
    }
    createAnalyser() {
      return {
        connect: () => undefined,
        disconnect: () => undefined,
        fftSize: 512,
        frequencyBinCount: 256,
        getByteTimeDomainData: (buffer: Uint8Array) => buffer.fill(128 + remote.peak)
      }
    }
    createChannelMerger() {
      return { connect: () => undefined }
    }
    createScriptProcessor() {
      const processor = { connect: () => undefined, disconnect: () => undefined, onaudioprocess: null }
      processors.push(processor)

      return processor
    }
    createGain() {
      return { connect: () => undefined, gain: { value: 1 } }
    }
    close() {
      return Promise.resolve()
    }
  }

  const getUserMedia = async ({ audio }: { audio: MediaTrackConstraints }) => {
    const track = {
      enabled: true,
      getSettings: () => ({ echoCancellation: audio.echoCancellation }),
      stop: () => undefined
    }

    return { getAudioTracks: () => [track], getTracks: () => [track] }
  }

  vi.stubGlobal('RTCPeerConnection', PeerConnection)
  vi.stubGlobal('AudioContext', FakeAudioContext)
  vi.stubGlobal('MediaStream', class {})
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
  Object.defineProperty(window.navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api: async () => ({ ok: true, session: { id: 's1' }, transport: { sdp: 'answer', type: 'answer' } }) }
  })

  /** ~100 ms: one mic frame on each capture (cancelled, uncancelled twin) and one probe read. */
  const step = (cancelled: number, uncancelled: number) => {
    processors.at(-1)?.onaudioprocess?.({
      inputBuffer: {
        getChannelData: (index: number) => new Float32Array(1_600).fill(index === 0 ? cancelled : uncancelled)
      }
    })
    vi.advanceTimersByTime(100)
  }

  const userSaid = (delta: string) =>
    listeners.message.forEach(listener =>
      listener({ data: JSON.stringify({ delta, type: 'session.input_transcript.delta' }) })
    )

  return { listeners, processors, remote, step, userSaid }
}

/** A connected call whose voice has played for 2.5 s, its echo on the twin at `echo`. */
async function playingCall(echo: number) {
  const call = rig()
  const session = new VoiceLiveSession(handlers)
  await session.start([])
  await vi.waitFor(() => expect(call.processors).toHaveLength(1))
  vi.useFakeTimers()
  call.listeners.track.forEach(listener => listener({ track: {} }))
  call.remote.peak = 40

  for (let frame = 0; frame < 25; frame += 1) {
    call.step(0, echo)
  }

  return { ...call, session }
}

afterEach(() => {
  $bargeInEnabled.set(true)
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('GPT-Live talk-over', () => {
  it('ignores local talk-over while barge-in is disabled and starts counting fresh when re-enabled', async () => {
    const { session, step } = await playingCall(0)

    // A quiet start qualified the twin. Now only the uncancelled mic hears loud playback.
    $bargeInEnabled.set(false)
    step(0, 0.2)
    step(0, 0.2)
    expect(session.audio.muted).toBe(false)

    $bargeInEnabled.set(true)
    step(0, 0.2)
    expect(session.audio.muted).toBe(false)
    step(0, 0.2)
    expect(session.audio.muted).toBe(true)
    session.close()
  })

  it('releases a pending local mute on opt-out without waiting for the timeout', async () => {
    const { session, step } = await playingCall(0)

    step(0, 0.2)
    step(0, 0.2)
    expect(session.audio.muted).toBe(true)
    $bargeInEnabled.set(false)
    expect(session.audio.muted).toBe(false)
    session.close()
  })

  it('over headphones the reply is muted ~200 ms into talk-over and heard again after a cough', async () => {
    const { session, step } = await playingCall(0)

    step(0, 0.2)
    expect(session.audio.muted).toBe(false)
    step(0, 0.2)
    expect(session.audio.muted).toBe(true)

    // Nothing the user said follows and the reply keeps coming (a cough): it is heard again.
    for (let frame = 0; frame < 13; frame += 1) {
      step(0, 0)
    }

    expect(session.audio.muted).toBe(true)
    step(0, 0)
    step(0, 0)
    expect(session.audio.muted).toBe(false)
    session.close()
  })

  it('a barge-in GPT-Live hears stays muted until its reply stops, then the next one is heard', async () => {
    const { remote, session, step, userSaid } = await playingCall(0)

    step(0, 0.2)
    step(0, 0.2)
    userSaid('Actually')
    $bargeInEnabled.set(false) // A provider-confirmed interruption is no longer a local guess.

    for (let frame = 0; frame < 20; frame += 1) {
      step(0, 0.2)
    }

    expect(session.audio.muted).toBe(true)
    // The vendor truncates its reply.
    remote.peak = 0

    for (let frame = 0; frame < 5; frame += 1) {
      step(0, 0)
    }

    expect(session.audio.muted).toBe(false)
    session.close()
  })

  it('a backchannel GPT-Live talks through ("mm-hmm") is heard again within 3 s, not muted to the end', async () => {
    const { session, step, userSaid } = await playingCall(0)

    step(0, 0.2)
    step(0, 0.2)
    userSaid('mm-hmm')

    // The reply keeps coming (the vendor did not cut it).
    for (let frame = 0; frame < 29; frame += 1) {
      step(0, 0)
    }

    expect(session.audio.muted).toBe(true)
    step(0, 0)
    step(0, 0)
    expect(session.audio.muted).toBe(false)
    session.close()
  })

  it('over speakers a softly spoken opening does not make the louder reply mute itself (#171504)', async () => {
    // The greeting's echo reads 65 RMS: quiet, but the room without it reads nothing.
    const { session, step } = await playingCall(0.002)

    for (let frame = 0; frame < 20; frame += 1) {
      step(0, 0.2)
      expect(session.audio.muted).toBe(false)
    }

    session.close()
  })

  it('a reply that did mute itself is not cut out over and over (#171504)', async () => {
    const { session, step } = await playingCall(0)
    let mutes = 0
    let muted = false

    // One minute of a reply whose echo reaches the twin only while it is heard.
    for (let frame = 0; frame < 600; frame += 1) {
      step(0, session.audio.muted ? 0 : frame % 10 < 7 ? 0.2 : 0)
      mutes += session.audio.muted && !muted ? 1 : 0
      muted = session.audio.muted
    }

    expect(mutes).toBe(1)
    session.close()
  })

  it('talking over the reply still mutes it every time the user goes on talking', async () => {
    const { session, step, userSaid } = await playingCall(0)

    for (let turn = 0; turn < 4; turn += 1) {
      step(0, 0.2)
      step(0, 0.2)
      expect(session.audio.muted).toBe(true)
      userSaid('Actually')

      // With the voice silenced the canceller lets the user through on both captures.
      for (let frame = 0; frame < 20; frame += 1) {
        step(0.2, 0.2)
      }

      for (let frame = 0; frame < 30; frame += 1) {
        step(0, 0)
      }

      expect(session.audio.muted).toBe(false)
    }

    session.close()
  })

  it("over speakers the reply's echo on the twin never mutes it", async () => {
    const { session, step } = await playingCall(0.1)

    for (let frame = 0; frame < 6; frame += 1) {
      step(0.2, 0.3)
    }

    expect(session.audio.muted).toBe(false)
    session.close()
  })
})
