// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $notifications } from '@/store/notifications'
import { $voiceInputDevice } from '@/store/voice-prefs'

import { GeminiLiveSession } from './gemini-live'
import { openRealtimeMic } from './realtime-socket-mic'
import { type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'
import { createSharedMic } from './voice-shared-mic'

// A call opened on the laptop's microphone stayed on it after the user put in headphones and the
// system default moved (#171242). Every engine runs here against two microphones and a default.

interface Mic {
  groupId: string
  label: string
}

const LAPTOP: Mic = { groupId: 'laptop', label: 'MacBook Pro Microphone' }
const PODS: Mic = { groupId: 'pods', label: 'AirPods Pro' }

class Track extends EventTarget {
  enabled = true
  readyState: 'ended' | 'live' = 'live'
  constructor(
    readonly mic: Mic,
    readonly settings: MediaTrackSettings
  ) {
    super()
  }
  getSettings = () => this.settings
  stop = () => void (this.readyState = 'ended')
  /** The OS took the device away. */
  unplug() {
    this.readyState = 'ended'
    this.dispatchEvent(new Event('ended'))
  }
}

class Devices extends EventTarget {
  plugged = [LAPTOP, PODS]
  standard = LAPTOP
  tracks: Track[] = []
  refuse: null | string = null

  enumerateDevices = async () => [
    { deviceId: 'default', groupId: this.standard.groupId, kind: 'audioinput', label: `Default - ${this.standard.label}` },
    ...this.plugged.map(mic => ({ ...mic, deviceId: `id-${mic.groupId}`, kind: 'audioinput' }))
  ]

  getUserMedia = async ({ audio }: { audio: MediaTrackConstraints }) => {
    const id = (audio.deviceId as undefined | { exact: string })?.exact
    // Chromium: asking for the default again while a default capture is open hands that one back.
    const open = this.live().find(track => track.settings.deviceId === 'default')?.mic
    const mic = id ? this.plugged.find(({ groupId }) => `id-${groupId}` === id) : (open ?? this.standard)

    if (!mic || mic.label === this.refuse) {
      throw new DOMException('gone', mic ? 'NotReadableError' : 'NotFoundError')
    }

    const settings = { deviceId: id ?? 'default', echoCancellation: audio.echoCancellation !== false }
    const track = new Track(mic, settings)
    this.tracks.push(track)

    return { getAudioTracks: () => [track], getTracks: () => [track] } as unknown as MediaStream
  }

  live = () => this.tracks.filter(track => track.readyState === 'live')
  /** What the call listens to: its open captures, as "microphone" or "microphone (muted)". */
  heard = () =>
    [...new Set(this.live().map(({ enabled, mic }) => `${mic.label}${enabled ? '' : ' (muted)'}`))].sort()

  setDefault(mic: Mic) {
    this.standard = mic
    this.dispatchEvent(new Event('devicechange'))
  }
}

class Context extends EventTarget {
  readonly audioWorklet = { addModule: async () => undefined }
  readonly currentTime = 0
  readonly destination = {}
  readonly sampleRate = 16_000
  readonly state = 'running'
  close = async () => undefined
  resume = async () => undefined
  private node = () => ({ connect: () => undefined, disconnect: () => undefined, gain: { value: 1 } })
  createAnalyser = () => ({ ...this.node(), getFloatTimeDomainData: () => undefined })
  createChannelMerger = this.node
  createGain = this.node
  createMediaStreamSource = this.node
  createScriptProcessor = this.node
}

class Worklet {
  port = { close: () => undefined, onmessage: null, postMessage: () => undefined }
  connect = () => undefined
  disconnect = () => undefined
}

/** The track GPT-Live's connection is sending. */
let sent: null | Track = null

class Peer {
  connectionState = 'new'
  iceGatheringState = 'complete'
  localDescription = { sdp: 'v=0' }
  addEventListener = () => undefined
  addTrack = (track: Track) => {
    sent = track

    return { replaceTrack: async (next: Track) => void (sent = next) }
  }
  close = () => undefined
  createDataChannel = () => ({ addEventListener: () => undefined, close: () => undefined, readyState: 'open', send: () => undefined })
  createOffer = async () => ({})
  setLocalDescription = async () => undefined
  setRemoteDescription = async () => undefined
}

const handlers = (): VoiceLiveHandlers => ({
  onClosed: vi.fn(),
  onDelegation: () => undefined,
  onError: () => undefined,
  onMicStream: vi.fn()
})

interface Call {
  close: () => void
  setMuted: (muted: boolean) => void
}

const engines: Record<string, () => Promise<Call>> = {
  'chained Voice Chat': async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true } })
    const mic = await createSharedMic(stream, { uncancelled: Promise.resolve(null), voiceAudible: () => false })

    return {
      close: mic.release,
      setMuted: muted => mic.stream.getTracks().forEach(track => (track.enabled = !muted))
    }
  },
  'Gemini Live': async () => {
    const session = new GeminiLiveSession(handlers())
    void session.start([]).catch(() => undefined)

    return session
  },
  'GPT-Live': async () => {
    const session = new VoiceLiveSession(handlers())
    void session.start([]).catch(() => undefined)

    return session
  },
  'Grok Voice and ElevenLabs': () =>
    openRealtimeMic(16_000, { onFrame: () => undefined, onTalkOver: () => undefined, voicePlaying: () => false })
}

describe('a running call and the system microphone', () => {
  let devices: Devices

  beforeEach(() => {
    sent = null
    devices = new Devices()
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: devices })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { api: () => new Promise(() => undefined) }
    })
    vi.stubGlobal('AudioContext', Context)
    vi.stubGlobal('AudioWorkletNode', Worklet)
    vi.stubGlobal('RTCPeerConnection', Peer)
    vi.stubGlobal('Audio', class { muted = false; pause = () => undefined })
  })

  afterEach(() => {
    $voiceInputDevice.set(null)
    $notifications.set([])
    vi.useRealTimers()
    vi.unstubAllGlobals()
    Reflect.deleteProperty(navigator, 'mediaDevices')
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  const settle = () => vi.advanceTimersByTimeAsync(1_000)

  describe.each(Object.entries(engines))('%s', (name, open) => {
    it('moves to the new default, still muted, and leaves nothing open', async () => {
      const call = await open()
      await settle()
      expect(devices.heard()).toEqual([LAPTOP.label])

      call.setMuted(true)
      devices.setDefault(PODS)
      await settle()
      expect(devices.live().filter(track => track.settings.echoCancellation)).toMatchObject([
        { enabled: false, mic: PODS }
      ])
      expect(devices.live().filter(track => track.mic === LAPTOP)).toEqual([])

      call.setMuted(false)
      expect(devices.heard()).toEqual([PODS.label])

      if (name === 'GPT-Live') {
        expect(sent).toMatchObject({ mic: PODS, readyState: 'live' })
      }

      call.close()
      devices.setDefault(LAPTOP)
      await settle()
      expect(devices.live()).toEqual([])
    })

    it('keeps the microphone the user chose, and takes the default once that one is gone', async () => {
      $voiceInputDevice.set('MacBook')
      const call = await open()
      await settle()

      devices.setDefault(PODS)
      await settle()
      expect(devices.heard()).toEqual([LAPTOP.label])

      devices.plugged = [PODS]
      devices.live().forEach(track => track.unplug())
      devices.dispatchEvent(new Event('devicechange'))
      await settle()
      expect(devices.heard()).toEqual([PODS.label])
      expect($notifications.get()).toHaveLength(1)
      call.close()
    })
  })

  it('keeps the call on the old microphone when the new one does not open or never delivers', async () => {
    const call = await engines['GPT-Live']()
    await settle()
    const [before] = devices.tracks
    devices.refuse = PODS.label
    devices.setDefault(PODS)
    await settle()
    expect(sent).toBe(before)

    devices.refuse = null
    const read = () => new Promise(() => undefined)
    const reader = { cancel: vi.fn(async () => undefined), read }
    vi.stubGlobal('MediaStreamTrackProcessor', class { readable = { getReader: () => reader } })
    devices.setDefault(PODS)
    await settle()
    expect(sent).toMatchObject({ enabled: true, mic: LAPTOP, readyState: 'live' })

    // Hang-up while the headset is still waking up.
    call.close()
    expect(devices.live()).toEqual([])
  })

  it('another device coming or going leaves the capture alone', async () => {
    const call = await engines['GPT-Live']()
    await settle()
    const before = devices.tracks.length

    devices.plugged = [...devices.plugged, { groupId: 'webcam', label: 'Webcam' }]
    devices.dispatchEvent(new Event('devicechange'))
    await settle()
    expect(devices.tracks).toHaveLength(before)
    call.close()
  })
})
