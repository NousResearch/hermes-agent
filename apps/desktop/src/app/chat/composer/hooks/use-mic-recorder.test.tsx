import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createSharedMic } from '@/lib/voice-shared-mic'
import { WAKE_SAMPLE_RATE, WakeAudioHandoff } from '@/lib/wake-audio-handoff'
import { $voiceInputDevice } from '@/store/voice-prefs'
import { fakeSharedMic } from '@/test/fake-shared-mic'

import { type MicRecorderErrorCopy, type MicRecording, useMicRecorder } from './use-mic-recorder'

const meter = vi.hoisted(() => ({
  onLevel: null as ((level: number, audioTimeMs: number) => void) | null,
  onError: null as (() => void) | null
}))

vi.mock('@/lib/voice-level-meter', () => ({
  startVoiceLevelMeter: (
    context: AudioContext,
    _source: MediaStreamAudioSourceNode,
    onLevel: (level: number, audioTimeMs: number, isCurrent: boolean) => void,
    onError: () => void
  ) => {
    meter.onLevel = (level, at) => onLevel(level, at, context.currentTime * 1_000 < at + 1_000 / 60)
    meter.onError = onError

    const onStateChange = () => {
      if (context.state === 'closed') {
        onError()
      }
    }

    context.addEventListener('statechange', onStateChange)

    return {
      ready: Promise.resolve(true),
      stop: () => {
        context.removeEventListener('statechange', onStateChange)
        meter.onLevel = null
        meter.onError = null
      }
    }
  }
}))

// The level meter behind continuous voice mode is an AudioContext on the
// capture stream. #75329: a torn-down context was still closing when the next
// take opened another, the device errored, and the dead meter silently
// dropped every later utterance.

const copy: MicRecorderErrorCopy = {
  microphoneAccessDenied: 'denied',
  microphoneBlockedByWindows: 'blocked by windows',
  microphoneConstraintsUnsupported: 'constraints',
  microphoneInUse: 'in use',
  microphoneNeedsHttps: 'needs https',
  microphonePermissionDenied: 'permission',
  microphoneStartFailed: 'start failed',
  microphoneUnsupported: 'unsupported',
  noMicrophone: 'no mic'
}

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>(done => (resolve = done))

  return { promise, resolve }
}

class FakeAudioContext extends EventTarget {
  static instances: FakeAudioContext[] = []
  static throwOnConstruct = false
  state: AudioContextState = 'running'
  currentTime = 40
  closing = deferred()

  constructor() {
    super()

    if (FakeAudioContext.throwOnConstruct) {
      throw new DOMException('too many contexts', 'NotSupportedError')
    }

    FakeAudioContext.instances.push(this)
  }

  createMediaStreamSource() {
    return { connect: vi.fn() }
  }

  createScriptProcessor() {
    return { connect: vi.fn(), disconnect: vi.fn(), onaudioprocess: null }
  }

  resume = vi.fn(async () => undefined)

  close() {
    return this.closing.promise.then(() => {
      this.state = 'closed'
      this.dispatchEvent(new Event('statechange'))
    })
  }
}

class FakeMediaRecorder {
  static isTypeSupported = () => true
  static instances: FakeMediaRecorder[] = []
  static deferStop = false
  static pendingStops: (() => void)[] = []
  mimeType = 'audio/webm'
  state: RecordingState = 'inactive'
  ondataavailable: ((event: { data: Blob }) => void) | null = null
  onstop: (() => void) | null = null
  onerror: ((event: Event) => void) | null = null

  constructor(
    _stream?: MediaStream,
    readonly options?: MediaRecorderOptions
  ) {
    FakeMediaRecorder.instances.push(this)
  }

  emit(text: string) {
    this.ondataavailable?.({ data: new Blob([text], { type: this.mimeType }) })
  }

  start() {
    this.state = 'recording'
  }

  stop() {
    this.state = 'inactive'

    const deliver = () => {
      this.ondataavailable?.({ data: new Blob(['clip'], { type: 'audio/webm' }) })
      this.onstop?.()
    }

    if (FakeMediaRecorder.deferStop) {
      FakeMediaRecorder.pendingStops.push(deliver)
    } else {
      deliver()
    }
  }
}

const flush = () => act(async () => new Promise<void>(resolve => window.setTimeout(resolve, 0)))

beforeEach(() => {
  FakeAudioContext.instances = []
  FakeAudioContext.throwOnConstruct = false
  FakeMediaRecorder.deferStop = false
  FakeMediaRecorder.instances = []
  FakeMediaRecorder.pendingStops = []
  meter.onLevel = null
  meter.onError = null
  vi.stubGlobal('AudioContext', FakeAudioContext)
  vi.stubGlobal('MediaRecorder', FakeMediaRecorder)
  vi.stubGlobal(
    'requestAnimationFrame',
    vi.fn(() => 1)
  )
  vi.stubGlobal('cancelAnimationFrame', vi.fn())
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] })) }
  })
})

afterEach(() => {
  cleanup()
  FakeAudioContext.instances.forEach(context => context.closing.resolve())
  vi.unstubAllGlobals()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('useMicRecorder voice.input_device hint', () => {
  afterEach(() => {
    $voiceInputDevice.set(null)
  })

  const stubMediaDevices = (gUM: ReturnType<typeof vi.fn>) => {
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: gUM,
        enumerateDevices: vi.fn(async () => [
          { kind: 'audioinput', deviceId: 'default', label: 'Default' },
          { kind: 'audioinput', deviceId: '253bc697', label: 'HyperX QuadCast S Analog Stereo' },
          { kind: 'audiooutput', deviceId: 'spk', label: 'Speakers' }
        ])
      }
    })
  }

  const startOnce = async () => {
    const { result } = renderHook(() => useMicRecorder(copy))
    await act(async () => {
      await result.current.handle.start()
    })
  }

  it('requests the configured device by exact ID when the hint matches a name', async () => {
    $voiceInputDevice.set('quadcast')
    const gUM = vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] }))
    stubMediaDevices(gUM)
    await startOnce()
    expect(gUM).toHaveBeenCalledWith({
      audio: expect.objectContaining({ deviceId: { exact: '253bc697' } })
    })
  })

  it('prefers an exact device ID over a name match', async () => {
    $voiceInputDevice.set('253bc697')
    const gUM = vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] }))
    stubMediaDevices(gUM)
    await startOnce()
    expect(gUM).toHaveBeenCalledWith({
      audio: expect.objectContaining({ deviceId: { exact: '253bc697' } })
    })
  })

  it('falls back to the system default when the hint matches nothing', async () => {
    $voiceInputDevice.set('does-not-exist')
    const gUM = vi.fn(async (_constraints: MediaStreamConstraints) => ({ getTracks: () => [{ stop: vi.fn() }] }))
    stubMediaDevices(gUM)
    await startOnce()
    expect(gUM).toHaveBeenCalledTimes(1)
    expect(gUM.mock.calls[0]?.[0]).toEqual({ audio: { echoCancellation: true, noiseSuppression: true } })
  })
})

describe('useMicRecorder recording size', () => {
  const optionsWith = async (supported: string) => {
    vi.spyOn(FakeMediaRecorder, 'isTypeSupported').mockImplementation(((type: string) => type === supported) as () => boolean)
    const { result } = renderHook(() => useMicRecorder(copy))
    await act(async () => result.current.handle.start())

    return FakeMediaRecorder.instances.at(-1)?.options
  }

  it('an hour of Opus speech fits the 25 MB upload limit, and other codecs keep their own bitrate', async () => {
    const opus = await optionsWith('audio/webm;codecs=opus')

    expect(((opus?.audioBitsPerSecond ?? Infinity) / 8) * 3_600).toBeLessThan(25 * 1024 * 1024)
    expect(await optionsWith('audio/mp4')).toEqual({ mimeType: 'audio/mp4' })
  })
})

describe('useMicRecorder level meter', () => {
  it('waits for the previous take’s meter to finish closing before opening the next', async () => {
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start()
    })
    await act(async () => {
      await result.current.handle.stop()
    })

    const first = FakeAudioContext.instances[0]
    let secondStart: Promise<void> | undefined

    act(() => {
      secondStart = result.current.handle.start()
    })
    await flush()

    // Still closing: no second context on top of it.
    expect(FakeAudioContext.instances).toHaveLength(1)

    await act(async () => {
      first.closing.resolve()
      await secondStart
    })

    expect(FakeAudioContext.instances).toHaveLength(2)
    expect(first.state).toBe('closed')
  })

  it('treats a meter that cannot be built as failed instead of silently deaf', async () => {
    FakeAudioContext.throwOnConstruct = true
    const onMeterFailure = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onMeterFailure })
    })
    await flush()

    expect(onMeterFailure).toHaveBeenCalledOnce()
  })

  it('does not report its own close at the end of a take as a failure', async () => {
    const onMeterFailure = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onMeterFailure })
    })

    let recording: Awaited<ReturnType<typeof result.current.handle.stop>> = null

    await act(async () => {
      recording = await result.current.handle.stop()
      FakeAudioContext.instances[0].closing.resolve()
    })
    await flush()

    expect(onMeterFailure).not.toHaveBeenCalled()
    expect(recording).toMatchObject({ meterFailed: false })
  })

  it('ends an utterance using audio timestamps even when no animation frame runs', async () => {
    const onSilence = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onSilence, silenceLevel: 0.075, silenceMs: 1_250 })
    })
    act(() => {
      meter.onLevel?.(0.2, 40_017)
      meter.onLevel?.(0, 40_033)
      meter.onLevel?.(0, 41_282)
    })
    expect(onSilence).not.toHaveBeenCalled()
    act(() => meter.onLevel?.(0, 41_283))
    expect(onSilence).toHaveBeenCalledOnce()

    let recording: Awaited<ReturnType<typeof result.current.handle.stop>> = null

    await act(async () => {
      recording = await result.current.handle.stop()
    })
    expect(recording).toMatchObject({ heardSpeech: true, meterFailed: false, speechStartedAt: expect.any(Number) })
  })

  it('measures idle silence from this context’s audio-clock origin', async () => {
    const onSilence = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onSilence, silenceLevel: 0.075, idleSilenceMs: 1_000 })
    })
    act(() => meter.onLevel?.(0, 40_999))
    expect(onSilence).not.toHaveBeenCalled()
    act(() => {
      FakeAudioContext.instances[0].currentTime = 41 + 128 / 48_000
      meter.onLevel?.(0, 41_000)
    })
    expect(onSilence).toHaveBeenCalledOnce()
  })

  it.each(['idle', 'utterance'])('drains historical %s silence before ending captured speech', async boundary => {
    const { result } = renderHook(() => useMicRecorder(copy))
    let stopped: Promise<MicRecording | null> | undefined

    const onSilence = vi.fn(() => {
      stopped = result.current.handle.stop()
    })

    await act(async () => {
      await result.current.handle.start({
        onSilence,
        silenceLevel: 0.075,
        silenceMs: 1_250,
        idleSilenceMs: 12_000
      })
    })
    const context = FakeAudioContext.instances[0]
    const recorder = FakeMediaRecorder.instances[0]

    act(() => {
      if (boundary === 'utterance') {
        meter.onLevel?.(0.2, 40_017)
      }

      // The recorder already contains speech while quiet reports are queued.
      context.currentTime = 52.8
      recorder.emit('onset')
      meter.onLevel?.(0, 40_033)
      meter.onLevel?.(0, 52_000)
    })
    expect(onSilence).not.toHaveBeenCalled()
    expect(result.current.recording).toBe(true)
    act(() => {
      meter.onLevel?.(0.2, 52_200)
      meter.onLevel?.(0.2, 52_800)
      recorder.emit('command')
    })
    expect(onSilence).not.toHaveBeenCalled()
    act(() => {
      context.currentTime = 54.25
      meter.onLevel?.(0, 53_000)
      meter.onLevel?.(0, 54_250)
    })

    expect(onSilence).toHaveBeenCalledOnce()
    const recording = await stopped
    expect(recording).toMatchObject({ heardSpeech: true, meterFailed: false })
    expect(recording?.audio.size).toBe('onsetcommandclip'.length)
  })

  it('reports worklet failure instead of silently waiting for speech', async () => {
    const onMeterFailure = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onMeterFailure })
    })
    act(() => meter.onError?.())
    await flush()
    expect(onMeterFailure).toHaveBeenCalledOnce()

    let recording: Awaited<ReturnType<typeof result.current.handle.stop>> = null

    await act(async () => {
      recording = await result.current.handle.stop()
    })
    expect(recording).toMatchObject({ meterFailed: true })
  })

  it('does not deliver a deferred failure from a cancelled take into the next take', async () => {
    vi.useFakeTimers()
    const oldFailure = vi.fn()
    const nextFailure = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onMeterFailure: oldFailure })
    })
    act(() => {
      meter.onError?.()
      result.current.handle.cancel()
      FakeAudioContext.instances[0].closing.resolve()
    })
    await act(async () => {
      await result.current.handle.start({ onMeterFailure: nextFailure })
      await vi.runOnlyPendingTimersAsync()
    })
    expect(oldFailure).not.toHaveBeenCalled()
    expect(nextFailure).not.toHaveBeenCalled()
    expect(result.current.recording).toBe(true)
  })

  it('does not let a cancelled stop event tear down a newer take', async () => {
    FakeMediaRecorder.deferStop = true
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start()
    })
    let stopped!: ReturnType<typeof result.current.handle.stop>

    act(() => {
      stopped = result.current.handle.stop()
      result.current.handle.cancel()
      FakeAudioContext.instances[0].closing.resolve()
    })
    await act(async () => {
      await result.current.handle.start()
    })
    act(() => FakeMediaRecorder.pendingStops.splice(0).forEach(deliver => deliver()))

    expect(await stopped).toBeNull()
    expect(result.current.recording).toBe(true)
    expect(FakeAudioContext.instances[1].state).toBe('running')
  })

  it('keeps functional samples while hidden and refreshes the visual meter when visible again', async () => {
    const visibility = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden')
    const onSilence = vi.fn()
    let renders = 0

    const { result } = renderHook(() => {
      renders++

      return useMicRecorder(copy)
    })

    await act(async () => {
      await result.current.handle.start({ onSilence, silenceLevel: 0.075, silenceMs: 1_250 })
    })
    const before = renders
    act(() => meter.onLevel?.(0.2, 40_017))
    expect(renders).toBe(before)
    visibility.mockReturnValue('visible')
    act(() => meter.onLevel?.(0.3, 40_033))
    expect(result.current.levelStore.get()).toBe(0.3)
    visibility.mockReturnValue('hidden')
    act(() => {
      meter.onLevel?.(0, 40_050)
      meter.onLevel?.(0, 41_300)
    })
    expect(onSilence).toHaveBeenCalledOnce()
  })
  it('publishes the meter level without re-rendering the recorder consumer', async () => {
    const visibility = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible')
    let renders = 0

    const { result } = renderHook(() => {
      renders += 1

      return useMicRecorder(copy)
    })

    await act(async () => {
      await result.current.handle.start()
    })
    const before = renders

    act(() => meter.onLevel?.(0.4, 40_017))

    expect(result.current.levelStore.get()).toBe(0.4)
    expect(renders).toBe(before)
    visibility.mockRestore()
  })
})

/** A capture track the OS can end (device switch, another app took the mic, sleep). */
function endableStream() {
  const track = Object.assign(new EventTarget(), { readyState: 'live' as MediaStreamTrackState, stop: vi.fn() })
  const stream = { getAudioTracks: () => [track], getTracks: () => [track] } as unknown as MediaStream
  const end = () => {
    track.readyState = 'ended'
    track.dispatchEvent(new Event('ended'))
  }

  return { end, stream }
}

describe('a capture the OS ends under a take', () => {
  it('closes the take, keeps what it recorded for the next stop(), and tells the caller', async () => {
    const { end, stream } = endableStream()
    vi.mocked(navigator.mediaDevices.getUserMedia).mockResolvedValueOnce(stream)
    const onCaptureEnded = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onCaptureEnded, onSilence: vi.fn(), silenceLevel: 0.075, silenceMs: 1_250 })
    })
    act(() => meter.onLevel?.(0.4, 40_017))
    act(end)
    await flush()

    expect(onCaptureEnded).toHaveBeenCalledOnce()

    let recording: MicRecording | null = null

    await act(async () => {
      recording = await result.current.handle.stop()
    })

    expect(recording).toMatchObject({ heardSpeech: true })
  })

  it('a stop() in the gap before the ended take reaches onstop still gets the recording', async () => {
    FakeMediaRecorder.deferStop = true
    const { end, stream } = endableStream()
    vi.mocked(navigator.mediaDevices.getUserMedia).mockResolvedValueOnce(stream)
    const onCaptureEnded = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ onCaptureEnded, onSilence: vi.fn(), silenceLevel: 0.075, silenceMs: 1_250 })
    })
    act(() => meter.onLevel?.(0.4, 40_017))
    act(end)

    let recording: MicRecording | null = null
    let settled = false

    // The user (or the call's turn timeout) stops while the recorder's events are still queued.
    const stopping = result.current.handle.stop().then(take => {
      recording = take
      settled = true
    })

    await flush()
    expect(settled).toBe(false)

    await act(async () => {
      FakeMediaRecorder.pendingStops.splice(0).forEach(deliver => deliver())
      await stopping
    })

    expect(recording).toMatchObject({ heardSpeech: true })
    // The waiting stop took the take: no separate "capture ended" notice.
    await flush()
    expect(onCaptureEnded).not.toHaveBeenCalled()
  })

  it('reads a shared conversation mic whose capture ended as failed, so the next take reopens the device', async () => {
    const { end, stream } = endableStream()
    const mic = await createSharedMic(stream, { uncancelled: Promise.resolve(null), voiceAudible: () => false })

    expect(mic.failed).toBe(false)
    end()
    expect(mic.failed).toBe(true)
    mic.release()
  })

  it('a conversation that moves to another microphone keeps what the running take recorded', async () => {
    let switched: () => void = () => undefined
    const { mic } = fakeSharedMic({
      onSwitch: listener => {
        switched = listener

        return () => undefined
      },
      stream: endableStream().stream
    })
    const onCaptureEnded = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ mic, onCaptureEnded, onSilence: vi.fn(), silenceLevel: 0.075 })
    })
    act(() => switched())
    await flush()
    expect(onCaptureEnded).toHaveBeenCalledOnce()

    let recording: MicRecording | null = null

    await act(async () => {
      recording = await result.current.handle.stop()
    })
    expect(recording).toMatchObject({ audio: expect.any(Blob) })
  })
})

// Phase 3 (#131518): the wake handoff's retained PCM IS the first take's mic
// stream — one continuous segment encoded once, never joined to a MediaRecorder
// blob and never followed by a second getUserMedia. The handoff here is the
// REAL one: only the microphone boundary is faked.

const getUserMediaMock = () => navigator.mediaDevices.getUserMedia as unknown as ReturnType<typeof vi.fn>

async function decodeWav(blob: Blob) {
  const buf = await blob.arrayBuffer()
  const view = new DataView(buf)
  const tag = (offset: number) => String.fromCharCode(...new Uint8Array(buf, offset, 4))

  return {
    channels: view.getUint16(22, true),
    samples: new Int16Array(buf, 44),
    sampleRate: view.getUint32(24, true),
    tag: [tag(0), tag(8)]
  }
}

const ramp = (from: number, count: number) => Int16Array.from({ length: count }, (_, i) => from + i)

async function stopTake(handle: { stop: () => Promise<MicRecording | null> }): Promise<MicRecording | null> {
  const stops: (MicRecording | null)[] = []

  await act(async () => {
    stops.push(await handle.stop())
  })

  return stops.at(-1) ?? null
}

describe('useMicRecorder leased first-utterance take', () => {
  it('consumes the retained prefix and continues gaplessly without opening a stream', async () => {
    const handoff = new WakeAudioHandoff({ retentionSamples: 8, now: () => 0 })
    handoff.write(ramp(1, 8))
    const lease = handoff.offer()!
    // Spoken before the UI started: held for the eventual begin() snapshot.
    handoff.write(ramp(9, 4))

    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ captureLease: lease })
    })

    expect(result.current.recording).toBe(true)
    // The lease IS the mic: no second getUserMedia while it owns the device.
    expect(getUserMediaMock()).not.toHaveBeenCalled()

    // Live continuation after begin() joins the prefix with no gap or duplicate.
    act(() => {
      handoff.write(ramp(13, 4))
    })

    const recording = await stopTake(result.current.handle)

    expect(recording).not.toBeNull()
    expect(recording?.meterFailed).toBe(false)
    expect(recording?.truncated).toBeFalsy()
    expect(recording?.durationMs).toBeCloseTo((16 / 16_000) * 1000)

    const wav = await decodeWav(recording!.audio)

    expect(wav.tag).toEqual(['RIFF', 'WAVE'])
    expect(wav.sampleRate).toBe(16_000)
    expect(wav.channels).toBe(1)
    expect(Array.from(wav.samples)).toEqual(Array.from(ramp(1, 16)))
  })

  it('does not count a brief sound inside the pre-wake look-back as speech', async () => {
    // The look-back is the wake phrase and what was said before it: it is audio
    // carried for the transcript, never the user's speech. A "Hey Hermes!" with
    // nothing after it must not become a message, and a loud word before the
    // phrase must not count as the utterance.
    const handoff = new WakeAudioHandoff({ retentionSamples: 16_000, now: () => 0 })
    handoff.write(new Int16Array(15_000))
    handoff.write(Int16Array.from({ length: 320 }, () => 2000))
    handoff.write(new Int16Array(680))
    const lease = handoff.offer()!
    const onSilence = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({
        captureLease: lease,
        onSilence,
        silenceLevel: 0.075,
        idleSilenceMs: 60_000,
        silenceMs: 25
      })
    })

    expect(lease.truncated).toBe(false)
    expect(result.current.recording).toBe(true)
    await flush()

    expect(onSilence).not.toHaveBeenCalled()

    const recording = await stopTake(result.current.handle)

    // The sound is in the WAV, but it was not heard as the user's speech.
    expect(recording?.heardSpeech).toBe(false)
    expect(recording?.truncated).toBe(false)
  })

  it('keeps the wake phrase audio but does not let it end the take as speech', async () => {
    // Bare "Hey Hermes!": loud phrase in the look-back, then nothing. Counting
    // the prefix as speech sent the phrase alone as a message.
    const handoff = new WakeAudioHandoff({ retentionSamples: 8, now: () => 0 })
    handoff.write(Int16Array.from({ length: 8 }, () => 20_000))
    const lease = handoff.offer()!
    const onSilence = vi.fn()

    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({
        captureLease: lease,
        onSilence,
        silenceLevel: 0.05,
        idleSilenceMs: 60_000,
        silenceMs: 25
      })
    })

    // Trailing silence after begin is post-wake: it accrues on the audio
    // timeline, but with nobody having spoken it is idle listening, not the
    // end of a turn.
    act(() => {
      handoff.write(new Int16Array(400))
    })
    await flush()

    expect(onSilence).not.toHaveBeenCalled()

    const recording = await stopTake(result.current.handle)

    // The phrase is in the audio for the transcript; it is not "speech heard".
    expect(recording?.heardSpeech).toBe(false)
  })

  it('a 2 s pause after the phrase does not lose the question that follows', async () => {
    // The reviewer's failing clip: phrase, 2 s pause, question → the pause used
    // to end the take and the question was lost (only "Hey Hermes!" sent).
    const handoff = new WakeAudioHandoff({ retentionSamples: 16_000, now: () => 0 })
    handoff.write(Int16Array.from({ length: 8000 }, () => 20_000)) // the phrase
    const lease = handoff.offer()!
    const onSilence = vi.fn()

    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({
        captureLease: lease,
        onSilence,
        silenceLevel: 0.05,
        silenceMs: 1_250
      })
    })

    // 2 s of quiet AFTER the wake: longer than the 1.25 s end-of-speech hold,
    // but nobody has spoken yet — the call is still listening, not ending.
    act(() => {
      handoff.write(new Int16Array(WAKE_SAMPLE_RATE * 2))
    })
    await flush()

    expect(onSilence).not.toHaveBeenCalled()
    expect(lease.truncated).toBe(false)

    // The question arrives and is heard as the user's speech.
    act(() => {
      handoff.write(Int16Array.from({ length: 3200 }, () => 20_000))
    })
    await flush()

    expect(result.current.recording).toBe(true)

    const recording = await stopTake(result.current.handle)

    expect(recording?.heardSpeech).toBe(true)
  })

  it('flags a take clipped by the hard ceiling as truncated — retry, never submit', async () => {
    // capSamples = (5 + 5) ms at 16 kHz = 160 samples.
    const handoff = new WakeAudioHandoff({ offerTtlMs: 5, retentionSamples: 8, utteranceCapMs: 5, now: () => 0 })
    handoff.write(ramp(1, 8))
    const lease = handoff.offer()!
    // UI startup hangs: speech accumulates past the ceiling before begin().
    handoff.write(ramp(1, 200))

    expect(lease.truncated).toBe(true)

    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ captureLease: lease })
    })

    const recording = await stopTake(result.current.handle)

    // The clip is INCOMPLETE — the caller must cancel/retry visibly.
    expect(recording?.truncated).toBe(true)
  })

  it('falls back to an ordinary stream acquisition when the lease is already terminal', async () => {
    const handoff = new WakeAudioHandoff({ now: () => 0 })
    const lease = handoff.offer()!
    lease.cancel()

    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ captureLease: lease })
    })

    // begin() returned null — the turn still works through the normal path.
    expect(getUserMediaMock()).toHaveBeenCalledOnce()

    const recording = await stopTake(result.current.handle)

    expect(recording).toMatchObject({ heardSpeech: false, meterFailed: false })
    expect(recording?.audio.type).toBe('audio/webm')
  })

  it('cancel() releases a live leased take exactly once', async () => {
    const onRelease = vi.fn()
    const handoff = new WakeAudioHandoff({ now: () => 0, onRelease })
    const lease = handoff.offer()!

    const { result, unmount } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ captureLease: lease })
    })

    act(() => {
      result.current.handle.cancel()
      result.current.handle.cancel()
    })

    expect(lease.state).toBe('cancelled')
    expect(onRelease).toHaveBeenCalledOnce()
    expect(getUserMediaMock()).not.toHaveBeenCalled()

    // Unmount after the cancel must not release (or cancel) anything twice.
    unmount()
    expect(onRelease).toHaveBeenCalledOnce()
  })

  it('meters later continuation chunks in windows too', async () => {
    const handoff = new WakeAudioHandoff({ retentionSamples: 16, now: () => 0 })
    const lease = handoff.offer()!
    const onSilence = vi.fn()
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({
        captureLease: lease,
        onSilence,
        silenceLevel: 0.075,
        silenceMs: 25
      })
    })

    // One 20 ms request inside 200 ms of silence: whole-chunk RMS is ~0.059,
    // below the 0.075 speech threshold; a single metered window hears it.
    const chunk = new Int16Array(3200)
    for (let i = 1280; i < 1600; i++) {
      chunk[i] = 2000
    }

    act(() => {
      handoff.write(chunk)
    })
    await flush()

    const recording = await stopTake(result.current.handle)

    expect(onSilence).toHaveBeenCalledOnce()
    expect(recording?.heardSpeech).toBe(true)
  })

  it('returns a truncated take when the active handoff ceiling clips live audio', async () => {
    const handoff = new WakeAudioHandoff({ offerTtlMs: 5, retentionSamples: 8, utteranceCapMs: 5, now: () => 0 })
    handoff.write(ramp(1, 8))
    const lease = handoff.offer()!
    const { result } = renderHook(() => useMicRecorder(copy))

    await act(async () => {
      await result.current.handle.start({ captureLease: lease })
    })

    act(() => {
      handoff.write(ramp(9, 200))
    })

    const recording = await stopTake(result.current.handle)

    expect(lease.truncated).toBe(true)
    expect(recording?.truncated).toBe(true)
    // 8-sample prefix + 80-sample active ceiling (5 ms at 16 kHz).
    expect(recording?.durationMs).toBeCloseTo((88 / 16_000) * 1000)
  })
})
