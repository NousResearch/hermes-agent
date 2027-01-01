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
  /** Where one sound card has several inputs. */
  id?: string
  label: string
}

const LAPTOP: Mic = { groupId: 'laptop', label: 'MacBook Pro Microphone' }
const PODS: Mic = { groupId: 'pods', label: 'AirPods Pro' }

const idOf = ({ groupId, id }: Mic) => id ?? `id-${groupId}`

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
  prefix = 'Default - '
  tracks: Track[] = []
  refuse: null | string = null

  enumerateDevices = async () => [
    {
      deviceId: 'default',
      groupId: this.standard.groupId,
      kind: 'audioinput',
      label: `${this.prefix}${this.standard.label}`
    },
    ...this.plugged.map(mic => ({ ...mic, deviceId: idOf(mic), kind: 'audioinput' }))
  ]

  getUserMedia = async ({ audio }: { audio: MediaTrackConstraints }) => {
    const id = (audio.deviceId as undefined | { exact: string })?.exact
    // Chromium: asking for the default again while a default capture is open hands that one back.
    const open = this.live().find(track => track.settings.deviceId === 'default')?.mic
    const mic = id ? this.plugged.find(plugged => idOf(plugged) === id) : (open ?? this.standard)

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
  heard = () => [...new Set(this.live().map(({ enabled, mic }) => `${mic.label}${enabled ? '' : ' (muted)'}`))].sort()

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
  createMediaStreamSource = (stream: MediaStream) => {
    if ((stream.getAudioTracks()[0] as unknown as Track).mic === unusable) {
      throw new DOMException('no', 'NotSupportedError')
    }

    return this.node()
  }
  createScriptProcessor = this.node
}

class Worklet {
  port = { close: () => undefined, onmessage: null, postMessage: () => undefined }
  connect = () => undefined
  disconnect = () => undefined
}

/** The track GPT-Live's connection is sending. */
let sent: null | Track = null
/** The connection and the audio graph refuse this microphone. */
let unusable: Mic | null = null
/** What the connection waits for before it takes a track. */
let handover: Promise<void> = Promise.resolve()

class Peer {
  connectionState = 'new'
  iceGatheringState = 'complete'
  localDescription = { sdp: 'v=0' }
  addEventListener = () => undefined
  addTrack = (track: Track) => {
    sent = track

    return {
      replaceTrack: async (next: Track) => {
        await handover

        if (next.mic === unusable) {
          throw new DOMException('needs renegotiation', 'InvalidModificationError')
        }

        sent = next
      }
    }
  }
  close = () => undefined
  createDataChannel = () => ({
    addEventListener: () => undefined,
    close: () => undefined,
    readyState: 'open',
    send: () => undefined
  })
  createOffer = async () => ({})
  setLocalDescription = async () => undefined
  setRemoteDescription = async () => undefined
}

/** An engine says which capture it uses: once at the start, once per switch. */
const switched = vi.fn()

const handlers = (): VoiceLiveHandlers => ({
  onClosed: vi.fn(),
  onDelegation: () => undefined,
  onError: () => undefined,
  onMicStream: switched
})

interface Call {
  close: () => void
  setMuted: (muted: boolean) => void
}

const engines: Record<string, () => Promise<Call>> = {
  'chained Voice Chat': async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true } })
    const mic = await createSharedMic(stream, { uncancelled: Promise.resolve(null), voiceAudible: () => false })
    switched(mic.stream)
    mic.onSwitch(() => switched(mic.stream))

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
  'Grok Voice and ElevenLabs': async () => {
    const io = { onFrame: () => undefined, onSwitch: switched, onTalkOver: () => undefined, voicePlaying: () => false }
    const mic = await openRealtimeMic(16_000, io)
    switched(mic.stream)

    return mic
  }
}

describe('a running call and the system microphone', () => {
  let devices: Devices

  beforeEach(() => {
    sent = null
    unusable = null
    handover = Promise.resolve()
    switched.mockClear()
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
    vi.stubGlobal(
      'Audio',
      class {
        muted = false
        pause = () => undefined
      }
    )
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

    it('stays on the old microphone, and says nothing, when the call cannot take the new one', async () => {
      const call = await open()
      await settle()
      const before = devices.live()

      unusable = PODS
      devices.setDefault(PODS)
      await settle()
      expect(devices.live()).toEqual(before)
      expect(switched).toHaveBeenCalledOnce()

      call.setMuted(true)
      expect(devices.heard()).toContain(`${LAPTOP.label} (muted)`)
      call.setMuted(false)

      unusable = null
      devices.setDefault(PODS)
      await settle()
      expect(devices.heard()).toEqual([PODS.label])
      expect(switched).toHaveBeenCalledTimes(2)
      call.close()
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
    let finish: (result: { done: boolean }) => void = () => undefined
    const read = () => new Promise(resolve => (finish = resolve))
    const reader = { cancel: async () => finish({ done: true }), read }
    vi.stubGlobal(
      'MediaStreamTrackProcessor',
      class {
        readable = { getReader: () => reader }
      }
    )
    devices.setDefault(PODS)
    await settle()
    expect(devices.heard()).toContain(LAPTOP.label)
    expect(devices.live().filter(track => track.mic === PODS)).toHaveLength(1)

    // Past the wait for its first sound: given up and closed, the old one untouched.
    await vi.advanceTimersByTimeAsync(5_000)
    expect(devices.heard()).toEqual([LAPTOP.label])
    expect(sent).toBe(before)
    expect(before).toMatchObject({ enabled: true, readyState: 'live' })

    devices.setDefault(PODS)
    await settle()

    // Hang-up while the headset is still waking up.
    call.close()
    expect(devices.live()).toEqual([])
  })

  it('mutes a microphone that is being handed over, and closes it when the call ends first', async () => {
    const call = await engines['GPT-Live']()
    await settle()
    let take: () => void = () => undefined
    handover = new Promise(resolve => (take = resolve))
    devices.setDefault(PODS)
    await settle()
    expect(sent).toMatchObject({ mic: LAPTOP, readyState: 'live' })
    // Silent until the call has it: the mute below reaches only the one in use.
    expect(devices.live().filter(track => track.mic === PODS)).toMatchObject([{ enabled: false }])
    call.setMuted(true)
    take()
    await settle()
    expect(sent).toMatchObject({ enabled: false, mic: PODS })

    handover = new Promise(resolve => (take = resolve))
    devices.setDefault(LAPTOP)
    await settle()
    call.close()
    expect(devices.live()).toEqual([])
    take()
    await settle()
    expect(devices.live()).toEqual([])
    expect(switched).toHaveBeenCalledTimes(2)
  })

  const CARD: Mic = { groupId: 'realtek', id: 'card', label: 'Microphone (Realtek Audio)' }
  const HEADSET: Mic = { groupId: 'realtek', id: 'headset', label: 'Headset Microphone (Realtek Audio)' }

  it.each(['Default - ', 'Standard - ', '既定 - ', 'برنامج افتراضي - '])(
    'tells two inputs of one sound card apart when one name ends with the other (%s)',
    async prefix => {
      Object.assign(devices, { plugged: [CARD, HEADSET], prefix, standard: CARD })
      const call = await engines['GPT-Live']()
      await settle()

      devices.setDefault(HEADSET)
      await settle()
      expect(devices.heard()).toEqual([HEADSET.label])
      devices.setDefault(CARD)
      await settle()
      expect(devices.heard()).toEqual([CARD.label])
      call.close()
    }
  )

  it.each<[string, Mic, Mic]>([
    ['the same name twice', { ...CARD, id: 'other' }, CARD],
    ['no group', { ...CARD, groupId: '' }, { ...HEADSET, groupId: '', label: '' }],
    ['no name', { ...CARD, label: '' }, { ...HEADSET, label: '' }],
    ['only another input of the card listed', CARD, { ...HEADSET, label: 'Line In (Realtek Audio)' }]
  ])('stays where it is when the default cannot be told: %s', async (what, listed, standard) => {
    Object.assign(devices, { plugged: [LAPTOP, listed, standard] })
    const call = await engines['GPT-Live']()
    await settle()
    const before = devices.tracks.length

    if (what.startsWith('only')) {
      devices.plugged = [LAPTOP, listed]
    }

    devices.setDefault(standard)
    await settle()
    expect(devices.tracks).toHaveLength(before)
    expect(devices.heard()).toEqual([LAPTOP.label])
    call.close()
  })

  it('replaces a microphone that was unplugged while the call was being set up', async () => {
    const getUserMedia = devices.getUserMedia

    devices.getUserMedia = async constraints => {
      const stream = await getUserMedia(constraints)
      devices.getUserMedia = getUserMedia
      devices.standard = PODS
      devices.tracks[0].unplug()

      return stream
    }

    const call = await engines['GPT-Live']()
    await settle()
    expect(sent).toMatchObject({ mic: PODS, readyState: 'live' })
    call.close()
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
