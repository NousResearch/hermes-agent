import { atom, type WritableAtom } from 'nanostores'
import { useEffect, useRef, useState } from 'react'

import { hostHas } from '@/lib/host-capabilities'
import { closeMeterContext, meterContextsClosed } from '@/lib/mic-meter-context'
import { isWindowsPlatform } from '@/lib/platform'
import { openVoiceMicrophone } from '@/lib/voice-input-device'
import { startVoiceLevelMeter } from '@/lib/voice-level-meter'
import { createSharedMic, SHARED_MIC_AUDIO, type SharedMic } from '@/lib/voice-shared-mic'
import { SOUND_GAP_MS, SOUND_LEVEL } from '@/lib/voice-silent-take'
import { openUncancelled } from '@/lib/voice-talk-over'
import { encodePcmWavMono, pcmInt16Level, WAKE_SAMPLE_RATE, type WakeUtteranceLease } from '@/lib/wake-audio-handoff'

type BrowserAudioContext = typeof AudioContext

/** Leased PCM meter window: 20 ms at 16 kHz so a short utterance inside a
 *  multi-second retained prefix is not averaged away by one chunk-level RMS. */
const LEASE_METER_WINDOW_SAMPLES = Math.max(1, Math.round(WAKE_SAMPLE_RATE / 50))

export interface MicRecorderOptions {
  onLevel?: (level: number) => void
  onError?: (error: Error) => void
  onSilence?: () => void
  /** The level meter died (AudioContext device/renderer error). Recording
   *  goes on, but silence detection and `heardSpeech` are blind from here. */
  onMeterFailure?: () => void
  silenceLevel?: number
  /** Quiet (ms) after speech that ends the take; a function is re-read every
   *  frame, so an adaptive hold can follow the live transcript. */
  silenceMs?: number | (() => number)
  idleSilenceMs?: number
  /** First-utterance wake handoff: consume the retained PCM instead of
   *  opening a stream. Single-use — a terminal lease falls back to the
   *  ordinary start so the turn still works. */
  captureLease?: WakeUtteranceLease
  /** The level meter first heard speech in this take. */
  onSpeechStart?: () => void
  /** The capture ended under the take with nobody stopping it (device switch,
   *  another app took the mic, sleep). The take is kept: the next `stop()`
   *  returns what was recorded before the end. */
  onCaptureEnded?: () => void
  /** Record from this conversation-long capture graph instead of opening the
   *  device: the take neither opens nor releases the stream or its context. */
  mic?: SharedMic
  /** Live PCM tap (streaming dictation): mono s16le chunks at the meter context's rate, which
   *  `onPcmRate` reports once before the first chunk. The MediaRecorder blob is unaffected. */
  onPcm?: (chunk: ArrayBuffer) => void
  onPcmRate?: (sampleRate: number) => void
}

export interface MicRecording {
  audio: Blob
  durationMs: number
  heardSpeech: boolean
  /** The level meter failed during this take, so `heardSpeech` is unknown
   *  rather than false. */
  meterFailed?: boolean
  /** The hard ceiling cut this take short — samples were dropped, so the
   *  clip must be cancelled and retried, never submitted as complete. */
  truncated?: boolean
  /** Epoch ms the level meter first heard speech; absent when it never did
   *  (or the meter failed first). */
  speechStartedAt?: number
  /** How long the level meter heard any sound (short pauses included); absent when it failed. */
  soundMs?: number
}

export interface MicRecorderErrorCopy {
  microphoneAccessDenied: string
  microphoneBlockedByWindows: string
  microphoneConstraintsUnsupported: string
  microphoneInUse: string
  microphoneNeedsHttps: string
  microphonePermissionDenied: string
  microphoneStartFailed: string
  microphoneUnsupported: string
  noMicrophone: string
}

interface MicRecorderHandle {
  start: (options?: MicRecorderOptions) => Promise<void>
  stop: () => Promise<MicRecording | null>
  cancel: () => void
}

/** A live leased take: the wake handoff's PCM IS the mic stream. */
interface LeasedTake {
  take: WakeUtteranceLease
  unsubscribe: () => void
}

/** "Microphone unsupported" copy. The Webapp opened over plain HTTP from another machine is an
 *  insecure context with no mediaDevices: it says HTTPS or a tunnel fixes that. Native Desktop
 *  keeps the plain copy. */
function unsupportedMicrophone(copy: MicRecorderErrorCopy): string {
  return hostHas('webappCopy') && window.isSecureContext === false
    ? copy.microphoneNeedsHttps
    : copy.microphoneUnsupported
}

/** Recorder + live-start mic failures → the same friendly copy: a DOMException
 *  name is mapped, an unrecognized DOMException falls back to the generic start
 *  copy, and anything else keeps its own message (non-mic failures must not be
 *  mislabeled as microphone problems). */
export function micError(error: unknown, copy: MicRecorderErrorCopy): Error {
  if (error instanceof DOMException) {
    // `cause` carries the browser's own name and message into desktop.log.
    return new Error(micErrorCopy(error, copy), { cause: error })
  }

  return error instanceof Error ? error : new Error(copy.microphoneStartFailed)
}

function micErrorCopy({ message, name }: DOMException, copy: MicRecorderErrorCopy): string {
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    // Chromium's wording when Windows itself refused the device; a refusal by the app
    // reads "Permission denied". In a browser tab, Windows names the browser, not Hermes.
    return message === 'Permission denied by system' && isWindowsPlatform() && !hostHas('webappCopy')
      ? copy.microphoneBlockedByWindows
      : copy.microphonePermissionDenied
  }

  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return copy.noMicrophone
  }

  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return copy.microphoneInUse
  }

  if (name === 'OverconstrainedError') {
    return copy.microphoneConstraintsUnsupported
  }

  return name === 'NotSupportedError' ? unsupportedMicrophone(copy) : copy.microphoneStartFailed
}

// Chromium records speech at 128 kbit/s unless told otherwise, which fills the 25 MB upload limit in
// half an hour. Opus speech transcribes the same at 32; other codecs (Safari's AAC) keep their default.
const OPUS_SPEECH_BITS_PER_SECOND = 32_000

function recorderOptions(mimeType: string): MediaRecorderOptions | undefined {
  if (!mimeType) {
    return undefined
  }

  return mimeType.includes('opus') ? { audioBitsPerSecond: OPUS_SPEECH_BITS_PER_SECOND, mimeType } : { mimeType }
}

function createMicRecorder(stream: MediaStream, mimeType: string, copy: MicRecorderErrorCopy, owned: boolean) {
  try {
    return new MediaRecorder(stream, recorderOptions(mimeType))
  } catch (error) {
    if (owned) {
      stream.getTracks().forEach(track => track.stop())
    }

    throw micError(error, copy)
  }
}

/** Open the capture device once for a whole Voice Chat (see voice-shared-mic),
 *  plus its uncancelled twin for talk-over (`voiceAudible`: the reply is audible).
 *  Same permission, contention and error-copy path as a recorder take. */
export async function openSharedMic(
  copy: MicRecorderErrorCopy,
  isCurrent: () => boolean,
  voiceAudible: () => boolean
): Promise<SharedMic> {
  const checkCurrent = () => {
    if (!isCurrent()) {
      throw new DOMException('Capture cancelled', 'AbortError')
    }
  }

  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
    throw new Error(unsupportedMicrophone(copy))
  }

  const permitted = await window.hermesDesktop?.requestMicrophoneAccess?.()
  checkCurrent()

  if (permitted === false) {
    throw new Error(copy.microphoneAccessDenied)
  }

  await meterContextsClosed()
  checkCurrent()

  let stream: MediaStream

  try {
    stream = await openVoiceMicrophone(SHARED_MIC_AUDIO)
  } catch (error) {
    checkCurrent()
    throw micError(error, copy)
  }

  const mic = await createSharedMic(stream, { uncancelled: openUncancelled(), voiceAudible })

  if (!isCurrent()) {
    mic.release()
    checkCurrent()
  }

  return mic
}

/** A recorder whose every capture track ended stops, so its take settles
 *  instead of waiting on a meter that hears nothing. Returns the unsubscribe:
 *  a shared stream outlives the take. */
function stopWhenCaptureEnds(stream: MediaStream, recorder: MediaRecorder, onStopping: () => void): () => void {
  const tracks = stream.getAudioTracks?.() ?? []

  const onEnded = () => {
    if (recorder.state !== 'inactive' && tracks.every(track => track.readyState === 'ended')) {
      onStopping()
      recorder.stop()
    }
  }

  tracks.forEach(track => track.addEventListener('ended', onEnded))

  return () => tracks.forEach(track => track.removeEventListener('ended', onEnded))
}

// ScriptProcessor keeps streaming PCM independent of AudioWorklet support.
function startPcmTap(audioContext: AudioContext, source: MediaStreamAudioSourceNode, options: MicRecorderOptions) {
  const tap = audioContext.createScriptProcessor(4096, 1, 1)

  tap.onaudioprocess = event => {
    const input = event.inputBuffer.getChannelData(0)
    const pcm = new Int16Array(input.length)

    for (let i = 0; i < input.length; i += 1) {
      const sample = Math.max(-1, Math.min(1, input[i]))
      pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
    }

    options.onPcm?.(pcm.buffer)
  }

  // A tap only fires while connected through to the destination; output stays silent.
  source.connect(tap)
  tap.connect(audioContext.destination)

  return tap
}

export function useMicRecorder(copy: MicRecorderErrorCopy): {
  handle: MicRecorderHandle
  /** Audio level mirrored outside React. The meter reports at the audio rate
   *  (60 Hz); subscribing the composer to that is a re-render per frame, so
   *  only the meter component reads this atom. */
  levelStore: WritableAtom<number>
  recording: boolean
} {
  // One atom per recorder instance: two engines (and two compositors) can be
  // mounted at once, so this must not be module-global.
  const levelStoreRef = useRef<WritableAtom<number> | null>(null)
  levelStoreRef.current ??= atom(0)

  const levelStore = levelStoreRef.current
  const setLevel = levelStore.set
  const [recording, setRecording] = useState(false)

  const recorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const audioContextRef = useRef<AudioContext | null>(null)
  const pcmTapRef = useRef<ScriptProcessorNode | null>(null)
  // A shared mic's subscriptions for this take; the shared graph outlives it.
  const sharedUnsubscribeRef = useRef<(() => void) | null>(null)
  const ownsStreamRef = useRef(true)
  const stopMeterRef = useRef<(() => void) | null>(null)
  const startedAtRef = useRef(0)
  const heardSpeechRef = useRef(false)
  const speechStartedAtRef = useRef<number | undefined>(undefined)
  const soundRef = useRef<{ lastAt: null | number; ms: number }>({ lastAt: null, ms: 0 })
  const meterFailedRef = useRef(false)
  const silenceTriggeredRef = useRef(false)
  const silenceStartedAtRef = useRef<number | null>(null)
  const stopResolverRef = useRef<((recording: MicRecording | null) => void) | null>(null)
  const generationRef = useRef(0)
  // A take whose capture ended with no stop() waiting: the next stop() returns it.
  const endedTakeRef = useRef<MicRecording | null>(null)
  // The capture ended and the recorder is stopping: its take is still on the way to onstop.
  const captureStoppingRef = useRef(false)
  const offCaptureEndRef = useRef<(() => void) | null>(null)
  const leaseRef = useRef<LeasedTake | null>(null)
  const leasePcmRef = useRef<Int16Array[]>([])
  const leaseSamplesRef = useRef(0)
  /** ALL audio samples in the leased take (prefix + utterance) — the WAV's length. */
  const leaseAudioSamplesRef = useRef(0)
  /** Leading samples of the leased snapshot that are the pre-wake look-back:
   *  kept in the WAV, never metered as speech or silence. */
  const leasePrefixRef = useRef(0)

  const cleanup = () => {
    generationRef.current += 1

    const leased = leaseRef.current
    leaseRef.current = null

    if (leased) {
      // Unmount / outer teardown while a leased take is still live: drop the
      // handoff so its buffers and capture chain release exactly once.
      leased.unsubscribe()
      leased.take.cancel()
    }

    leasePcmRef.current = []
    leaseSamplesRef.current = 0
    leaseAudioSamplesRef.current = 0
    leasePrefixRef.current = 0
    stopMeterRef.current?.()
    stopMeterRef.current = null
    offCaptureEndRef.current?.()
    offCaptureEndRef.current = null
    captureStoppingRef.current = false

    pcmTapRef.current?.disconnect()
    pcmTapRef.current = null
    sharedUnsubscribeRef.current?.()
    sharedUnsubscribeRef.current = null
    // Null the ref before closing so the context's own 'closed' statechange
    // isn't mistaken for a meter failure.
    const audioContext = audioContextRef.current
    audioContextRef.current = null
    closeMeterContext(audioContext)

    if (ownsStreamRef.current) {
      streamRef.current?.getTracks().forEach(track => track.stop())
    }

    streamRef.current = null
    recorderRef.current = null
    setLevel(0)
    setRecording(false)
    silenceTriggeredRef.current = false
  }

  // A take being stopped for its owner (stop() is waiting) still reaches onstop, which cleans up.
  const unmountRef = useRef(cleanup)
  unmountRef.current = () => void (stopResolverRef.current ?? cleanup())
  useEffect(() => () => unmountRef.current(), [])

  /** Speech/silence tracking for one take's level frames. `isLive` fences a
   *  replaced meter; `meterStartedAt` anchors the idle (no speech) timer. */
  const levelHandler =
    (options: MicRecorderOptions, isLive: () => boolean, meterStartedAt: () => number) =>
    (normalized: number, now: number, isCurrent: boolean) => {
      if (!isLive()) {
        return
      }

      if (document.visibilityState === 'visible') {
        setLevel(normalized)
      }

      options.onLevel?.(normalized)

      if (normalized >= SOUND_LEVEL) {
        const sound = soundRef.current
        const gap = now - (sound.lastAt ?? now)
        sound.ms += gap <= SOUND_GAP_MS ? gap : 0
        sound.lastAt = now
      }

      if (!isLive()) {
        return
      }

      const speechThreshold = options.silenceLevel ?? 0

      if (speechThreshold > 0 && options.onSilence && !silenceTriggeredRef.current) {
        if (normalized >= speechThreshold) {
          if (!heardSpeechRef.current) {
            heardSpeechRef.current = true
            options.onSpeechStart?.()
          }

          speechStartedAtRef.current ??= Date.now()
          silenceStartedAtRef.current = null

          return
        }

        silenceStartedAtRef.current ??= now
        const speechHold = typeof options.silenceMs === 'function' ? options.silenceMs() : options.silenceMs
        const silenceMs = (heardSpeechRef.current ? speechHold : options.idleSilenceMs) ?? 0
        const quietSince = heardSpeechRef.current ? silenceStartedAtRef.current : meterStartedAt()

        if (isCurrent && silenceMs > 0 && now - quietSince >= silenceMs) {
          silenceTriggeredRef.current = true
          stopMeterRef.current?.()
          stopMeterRef.current = null
          options.onSilence()
        }
      }
    }

  const meterFailure = (options: MicRecorderOptions) => {
    const recorder = recorderRef.current

    return () => {
      if (meterFailedRef.current || recorderRef.current !== recorder || !recorder) {
        return
      }

      meterFailedRef.current = true

      stopMeterRef.current?.()
      stopMeterRef.current = null

      setLevel(0)
      // Deferred: a meter that fails while start() is still running must not
      // re-enter the caller before start() has resolved.
      window.setTimeout(() => {
        if (recorderRef.current === recorder) {
          options.onMeterFailure?.()
        }
      }, 0)
    }
  }

  /** The recorder stopped with no stop() waiting: the capture ended under the
   *  take. Keep it for the next stop() and tell the caller, deferred like a
   *  meter failure; a start/cancel/stop in between supersedes the notice. */
  const keepEndedTake = (take: MicRecording | null, options: MicRecorderOptions) => {
    endedTakeRef.current = take
    const generation = generationRef.current

    window.setTimeout(() => {
      if (generationRef.current === generation) {
        options.onCaptureEnded?.()
      }
    }, 0)
  }

  const attachSharedMeter = (mic: SharedMic, options: MicRecorderOptions) => {
    const failMeter = meterFailure(options)
    const startedAt = mic.audioTimeMs()
    const generation = generationRef.current
    const live = () => generationRef.current === generation
    const offLevel = mic.onLevel(levelHandler(options, live, () => startedAt))
    const offPcm = options.onPcm ? mic.onPcm(options.onPcm) : () => undefined
    const offFailure = mic.onFailure(failMeter)
    const recorder = recorderRef.current

    // The conversation moved to another microphone: a recorder cannot follow, so its take ends here,
    // kept, as when the OS ends the capture.
    const offSwitch = mic.onSwitch(() => {
      if (recorder && recorder.state !== 'inactive') {
        captureStoppingRef.current = true
        recorder.stop()
      }
    })

    sharedUnsubscribeRef.current = () => {
      offLevel()
      offPcm()
      offFailure()
      offSwitch()
    }
    stopMeterRef.current = offLevel

    if (options.onPcm && mic.sampleRate > 0) {
      options.onPcmRate?.(mic.sampleRate)
    }

    if (mic.failed) {
      failMeter()
    }
  }

  const startMeter = async (stream: MediaStream, options: MicRecorderOptions) => {
    const audioWindow = window as Window & { webkitAudioContext?: BrowserAudioContext }
    const AudioContextCtor = window.AudioContext || audioWindow.webkitAudioContext
    const failMeter = meterFailure(options)

    if (!AudioContextCtor) {
      failMeter()

      return
    }

    try {
      const audioContext = new AudioContextCtor()
      let meterStartedAt = audioContext.currentTime * 1_000
      const source = audioContext.createMediaStreamSource(stream)

      audioContextRef.current = audioContext

      // Device and renderer failures must not leave continuous voice waiting
      // forever for a silence notification.
      const failIfCurrent = () => {
        if (audioContextRef.current === audioContext) {
          failMeter()
        }
      }

      const meter = startVoiceLevelMeter(
        audioContext,
        source,
        levelHandler(
          options,
          () => audioContextRef.current === audioContext,
          () => meterStartedAt
        ),
        failIfCurrent
      )

      stopMeterRef.current = meter.stop
      await meter.ready
      meterStartedAt = audioContext.currentTime * 1_000

      if (audioContextRef.current === audioContext && options.onPcm) {
        pcmTapRef.current = startPcmTap(audioContext, source, options)
        options.onPcmRate?.(audioContext.sampleRate)
      }
    } catch {
      failMeter()
    }
  }

  const openTakeStream = async (checkCurrent: () => void, generation: number) => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      throw new Error(unsupportedMicrophone(copy))
    }

    const permitted = await window.hermesDesktop?.requestMicrophoneAccess?.()
    checkCurrent()

    if (permitted === false) {
      throw new Error(copy.microphoneAccessDenied)
    }

    // The previous take's meter (or the barge monitor's) may still be
    // closing; opening another context on top of it is what trips the
    // AudioContext device error (#75329).
    await meterContextsClosed()
    checkCurrent()

    let stream: MediaStream

    try {
      stream = await openVoiceMicrophone({ echoCancellation: true, noiseSuppression: true })
    } catch (error) {
      checkCurrent()
      throw micError(error, copy)
    }

    if (generationRef.current !== generation) {
      stream.getTracks().forEach(track => track.stop())
      checkCurrent()
    }

    return stream
  }

  /**
   * Leased-take VAD/silence policy adapter: the meter's semantics driven by
   *  short raw PCM windows instead of analyser ticks. The level is
   *  `pcmInt16Level` (the meter's normalized scale, NOT raw int16 RMS), and
   *  silence accrues on the audio timeline (sample counts) — so a prefix-only
   *  utterance still counts as speech and ends the take on trailing silence.
   */
  const meterLeasedWindow = (frame: Int16Array, options: MicRecorderOptions) => {
    leaseSamplesRef.current += frame.length

    const level = pcmInt16Level(frame)

    if (document.visibilityState === 'visible') {
      setLevel(level)
    }

    options.onLevel?.(level)

    const speechThreshold = options.silenceLevel ?? 0

    if (speechThreshold > 0 && options.onSilence && !silenceTriggeredRef.current) {
      const frameMs = (frame.length / WAKE_SAMPLE_RATE) * 1000
      const elapsedMs = (leaseSamplesRef.current / WAKE_SAMPLE_RATE) * 1000
      // The frame covers [elapsedMs - frameMs, elapsedMs] of audio: quiet
      // accrues from the frame's START, not from its end, so a whole quiet
      // frame counts toward the silence hold against the frame before it.
      const frameStartMs = elapsedMs - frameMs

      if (level >= speechThreshold) {
        if (!heardSpeechRef.current) {
          heardSpeechRef.current = true
          options.onSpeechStart?.()
        }

        speechStartedAtRef.current ??= Date.now()
        silenceStartedAtRef.current = null

        return
      }

      silenceStartedAtRef.current ??= frameStartMs
      const speechHold = typeof options.silenceMs === 'function' ? options.silenceMs() : options.silenceMs
      const silenceMs = (heardSpeechRef.current ? speechHold : options.idleSilenceMs) ?? 0
      const quietSince = heardSpeechRef.current ? (silenceStartedAtRef.current ?? frameStartMs) : 0

      if (silenceMs > 0 && elapsedMs - quietSince >= silenceMs) {
        silenceTriggeredRef.current = true
        // Deferred like failMeter: a verdict reached inside start()'s prefix
        // processing must not re-enter the caller before start() resolves.
        window.setTimeout(() => options.onSilence?.(), 0)
      }
    }
  }

  const processLeasedChunk = (chunk: Int16Array, options: MicRecorderOptions) => {
    // Keep the original samples intact for the WAV; meter chronologically in
    // short windows so a brief request among silence is still heard.
    leasePcmRef.current.push(chunk)
    leaseAudioSamplesRef.current += chunk.length

    // The pre-wake look-back (the wake phrase and anything said before it) is
    // audio, not part of the utterance: it must never count as the user's
    // speech or as silence. Skipping it keeps a 2 s pause after the phrase
    // from ending the take, and a bare "Hey Hermes" from becoming a message.
    let start = 0
    const prefix = leasePrefixRef.current

    if (prefix > 0) {
      start = Math.min(prefix, chunk.length)
      leasePrefixRef.current = prefix - start
    }

    for (let offset = start; offset < chunk.length; offset += LEASE_METER_WINDOW_SAMPLES) {
      const frame = chunk.subarray(offset, Math.min(chunk.length, offset + LEASE_METER_WINDOW_SAMPLES))
      meterLeasedWindow(frame, options)
    }
  }

  const start: MicRecorderHandle['start'] = async (options = {}) => {
    if (recorderRef.current || leaseRef.current) {
      throw new DOMException('Capture already started', 'AbortError')
    }

    // First-utterance wake handoff: the retained PCM is the mic stream — no
    // second getUserMedia, no MediaRecorder, no meter context. `begin()` is
    // single-use; a terminal lease (TTL expiry, cancel) falls through to the
    // ordinary start so the turn still works.
    const lease = options.captureLease
    const snapshot = lease ? lease.begin() : null

    if (lease && snapshot) {
      generationRef.current += 1
      endedTakeRef.current = null
      heardSpeechRef.current = false
      speechStartedAtRef.current = undefined
      meterFailedRef.current = false
      silenceTriggeredRef.current = false
      silenceStartedAtRef.current = null
      leasePcmRef.current = []
      leaseSamplesRef.current = 0
      leaseAudioSamplesRef.current = 0
      leasePrefixRef.current = lease.prefixSamples

      // Subscribe in the same synchronous block as begin() — the handoff is
      // gapless only for listeners registered there.
      const unsubscribe = lease.onSamples(chunk => processLeasedChunk(chunk, options))
      leaseRef.current = { take: lease, unsubscribe }
      setRecording(true)
      processLeasedChunk(snapshot, options)

      return
    }

    const generation = ++generationRef.current

    const checkCurrent = () => {
      if (generationRef.current !== generation) {
        throw new DOMException('Capture cancelled', 'AbortError')
      }
    }

    const stream = options.mic ? options.mic.stream : await openTakeStream(checkCurrent, generation)

    const mimeType =
      ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus', 'audio/ogg', 'audio/wav'].find(
        type => MediaRecorder.isTypeSupported(type)
      ) ?? ''

    const recorder = createMicRecorder(stream, mimeType, copy, !options.mic)

    chunksRef.current = []
    endedTakeRef.current = null
    ownsStreamRef.current = !options.mic
    streamRef.current = stream
    recorderRef.current = recorder
    captureStoppingRef.current = false
    offCaptureEndRef.current = stopWhenCaptureEnds(stream, recorder, () => {
      captureStoppingRef.current = true
    })
    heardSpeechRef.current = false
    speechStartedAtRef.current = undefined
    soundRef.current = { lastAt: null, ms: 0 }
    meterFailedRef.current = false
    silenceTriggeredRef.current = false
    silenceStartedAtRef.current = null
    startedAtRef.current = 0

    recorder.ondataavailable = event => {
      if (recorderRef.current === recorder && event.data.size > 0) {
        chunksRef.current.push(event.data)
      }
    }

    recorder.onstop = () => {
      if (recorderRef.current !== recorder) {
        return
      }

      const chunks = chunksRef.current
      const recordingType = recorder.mimeType || mimeType || 'audio/webm'
      const durationMs = Date.now() - startedAtRef.current
      const heardSpeech = heardSpeechRef.current
      const meterFailed = meterFailedRef.current
      const speechStartedAt = speechStartedAtRef.current
      const soundMs = meterFailed ? undefined : soundRef.current.ms

      chunksRef.current = []
      cleanup()

      const resolver = stopResolverRef.current
      stopResolverRef.current = null

      const take = chunks.length
        ? {
            audio: new Blob(chunks, { type: recordingType }),
            durationMs,
            heardSpeech,
            meterFailed,
            soundMs,
            speechStartedAt
          }
        : null

      if (resolver) {
        resolver(take)
      } else {
        keepEndedTake(take, options)
      }
    }

    recorder.onerror = event => {
      if (recorderRef.current !== recorder) {
        return
      }

      const error = micError((event as Event & { error?: unknown }).error, copy)
      const resolver = stopResolverRef.current
      stopResolverRef.current = null
      cleanup()
      options.onError?.(error)
      resolver?.(null)
    }

    if (options.mic) {
      attachSharedMeter(options.mic, options)
    } else {
      await startMeter(stream, options)
    }

    checkCurrent()

    try {
      recorder.start()
      startedAtRef.current = Date.now()
      setRecording(true)
    } catch (error) {
      cleanup()
      throw micError(error, copy)
    }
  }

  const stop: MicRecorderHandle['stop'] = () =>
    new Promise<MicRecording | null>(resolve => {
      const leased = leaseRef.current

      if (leased) {
        leaseRef.current = null
        leased.unsubscribe()

        const chunks = leasePcmRef.current
        const totalSamples = leaseAudioSamplesRef.current
        const heardSpeech = heardSpeechRef.current
        const speechStartedAt = speechStartedAtRef.current
        const truncated = leased.take.truncated

        // Terminal, exactly-once release of the handoff's capture chain.
        leased.take.finish()
        cleanup()

        if (!totalSamples) {
          resolve(null)

          return
        }

        const merged = new Int16Array(totalSamples)
        let offset = 0

        for (const chunk of chunks) {
          merged.set(chunk, offset)
          offset += chunk.length
        }

        resolve({
          // One continuous segment, encoded once — never joined to a
          // MediaRecorder blob (that pairing produces an invalid file).
          audio: encodePcmWavMono(merged, WAKE_SAMPLE_RATE),
          durationMs: (totalSamples / WAKE_SAMPLE_RATE) * 1000,
          heardSpeech,
          // The level is computed directly from PCM — there is no meter to
          // fail, so `heardSpeech` is known rather than blind.
          meterFailed: false,
          speechStartedAt,
          truncated
        })

        return
      }

      const recorder = recorderRef.current

      // The capture just ended and the take has not reached onstop yet: wait for it there.
      if (recorder && captureStoppingRef.current && !stopResolverRef.current) {
        stopResolverRef.current = resolve

        return
      }

      if (!recorder || recorder.state === 'inactive') {
        const ended = endedTakeRef.current
        endedTakeRef.current = null
        cleanup()
        resolve(ended)

        return
      }

      stopResolverRef.current = resolve
      recorder.stop()
    })

  const cancel: MicRecorderHandle['cancel'] = () => {
    const leased = leaseRef.current
    const recorder = recorderRef.current
    const resolver = stopResolverRef.current
    stopResolverRef.current = null
    endedTakeRef.current = null

    if (leased) {
      leaseRef.current = null
      leased.unsubscribe()
      leased.take.cancel()
    }

    if (recorder) {
      recorder.ondataavailable = null
      recorder.onerror = null
      recorder.onstop = null

      if (recorder.state !== 'inactive') {
        recorder.stop()
      }
    }

    cleanup()
    resolver?.(null)
  }

  const handle: MicRecorderHandle = { start, stop, cancel }

  return { handle, levelStore, recording }
}
