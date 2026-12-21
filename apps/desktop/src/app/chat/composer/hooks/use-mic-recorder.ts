import { atom, type WritableAtom } from 'nanostores'
import { useEffect, useRef, useState } from 'react'

import { hostHas } from '@/lib/host-capabilities'
import { closeMeterContext, meterContextsClosed } from '@/lib/mic-meter-context'
import { startVoiceLevelMeter } from '@/lib/voice-level-meter'
import { createSharedMic, type SharedMic } from '@/lib/voice-shared-mic'
import { openUncancelled } from '@/lib/voice-talk-over'

type BrowserAudioContext = typeof AudioContext

const ADAPTIVE_FLOOR_CALIBRATION_MS = 400
const ADAPTIVE_FLOOR_SAMPLE_CAP = 200
const ADAPTIVE_FLOOR_MULTIPLIER = 2.2
const ADAPTIVE_THRESHOLD_CEILING = 0.35
const SUSTAINED_SPEECH_MAJORITY = 0.75

function medianLevel(samples: readonly number[]): number {
  if (samples.length === 0) {
    return 0
  }

  return [...samples].sort((a, b) => a - b)[samples.length >> 1] ?? 0
}

function createSpeechDetector(
  options: Pick<MicRecorderOptions, 'adaptiveFloor' | 'silenceLevel' | 'sustainedSpeechMs'>
) {
  const speechThreshold = options.silenceLevel ?? 0
  const adaptiveFloor = Boolean(options.adaptiveFloor)
  const sustainedSpeechMs = options.sustainedSpeechMs ?? 0
  const floorSamples: number[] = []
  const recentAbove: { above: boolean; at: number }[] = []
  let calibratedSince: number | null = null
  let floorLocked = !adaptiveFloor
  let ambientFloor = 0

  const pushFloorSample = (level: number) => {
    floorSamples.push(level)

    if (floorSamples.length > ADAPTIVE_FLOOR_SAMPLE_CAP) {
      floorSamples.shift()
    }

    ambientFloor = medianLevel(floorSamples)
  }

  const currentThreshold = (normalized: number, now: number, heardSpeech: boolean) => {
    if (!adaptiveFloor) {
      return speechThreshold
    }

    if (!floorLocked) {
      calibratedSince ??= now
      pushFloorSample(normalized)

      if (now - calibratedSince >= ADAPTIVE_FLOOR_CALIBRATION_MS) {
        floorLocked = true
      }
    }

    let threshold = Math.min(
      Math.max(speechThreshold, ambientFloor * ADAPTIVE_FLOOR_MULTIPLIER),
      ADAPTIVE_THRESHOLD_CEILING
    )

    if (floorLocked && !heardSpeech && normalized < threshold) {
      pushFloorSample(normalized)
      threshold = Math.min(
        Math.max(speechThreshold, ambientFloor * ADAPTIVE_FLOOR_MULTIPLIER),
        ADAPTIVE_THRESHOLD_CEILING
      )
    }

    return threshold
  }

  const isSustainedSpeech = (above: boolean, now: number) => {
    if (sustainedSpeechMs <= 0) {
      return above
    }

    recentAbove.push({ above, at: now })

    while (recentAbove.length && now - recentAbove[0].at > sustainedSpeechMs) {
      recentAbove.shift()
    }

    const aboveCount = recentAbove.reduce((count, sample) => count + (sample.above ? 1 : 0), 0)
    const spanMs = recentAbove.length ? now - recentAbove[0].at : 0

    return (
      above &&
      spanMs >= sustainedSpeechMs * SUSTAINED_SPEECH_MAJORITY &&
      aboveCount >= recentAbove.length * SUSTAINED_SPEECH_MAJORITY
    )
  }

  return (normalized: number, now: number, heardSpeech: boolean): boolean => {
    const threshold = currentThreshold(normalized, now, heardSpeech)

    if (heardSpeech) {
      return normalized >= threshold
    }

    const above = floorLocked && normalized >= threshold

    return isSustainedSpeech(above, now)
  }
}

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
  /** Calibrate a rolling ambient noise floor so steady background playback
   *  (e.g. a video playing while the user is silent) raises the speech trigger
   *  instead of latching `heardSpeech`. Off by default. */
  adaptiveFloor?: boolean
  /** Require speech to remain above threshold for this long (windowed
   *  majority) before latching `heardSpeech`. Omitted/0 keeps single-frame
   *  detection. */
  sustainedSpeechMs?: number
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
  /** Epoch ms the level meter first heard speech; absent when it never did
   *  (or the meter failed first). */
  speechStartedAt?: number
}

export interface MicRecorderErrorCopy {
  microphoneAccessDenied: string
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
  const name = error instanceof DOMException ? error.name : ''

  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return new Error(copy.microphonePermissionDenied)
  }

  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return new Error(copy.noMicrophone)
  }

  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return new Error(copy.microphoneInUse)
  }

  if (name === 'OverconstrainedError') {
    return new Error(copy.microphoneConstraintsUnsupported)
  }

  if (name === 'NotSupportedError') {
    return new Error(unsupportedMicrophone(copy))
  }

  if (error instanceof DOMException) {
    return new Error(copy.microphoneStartFailed)
  }

  if (error instanceof Error) {
    return error
  }

  return new Error(copy.microphoneStartFailed)
}

function createMicRecorder(stream: MediaStream, mimeType: string, copy: MicRecorderErrorCopy, owned: boolean) {
  try {
    return new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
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
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true }
    })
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

  const cleanup = () => {
    generationRef.current += 1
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

  useEffect(() => () => cleanup(), [])

  /** Speech/silence tracking for one take's level frames. `isLive` fences a
   *  replaced meter; `meterStartedAt` anchors the idle (no speech) timer. */
  const levelHandler = (options: MicRecorderOptions, isLive: () => boolean, meterStartedAt: () => number) => {
    const isSpeechFrame = createSpeechDetector(options)

    return (normalized: number, now: number, isCurrent: boolean) => {
      if (!isLive()) {
        return
      }

      if (document.visibilityState === 'visible') {
        setLevel(normalized)
      }

      options.onLevel?.(normalized)

      if (!isLive()) {
        return
      }

      const speechThreshold = options.silenceLevel ?? 0

      if (speechThreshold > 0 && options.onSilence && !silenceTriggeredRef.current) {
        if (isSpeechFrame(normalized, now, heardSpeechRef.current)) {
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

    sharedUnsubscribeRef.current = () => {
      offLevel()
      offPcm()
      offFailure()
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
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true }
      })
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

  const start: MicRecorderHandle['start'] = async (options = {}) => {
    if (recorderRef.current) {
      throw new DOMException('Capture already started', 'AbortError')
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

      chunksRef.current = []
      cleanup()

      const resolver = stopResolverRef.current
      stopResolverRef.current = null

      const take = chunks.length
        ? { audio: new Blob(chunks, { type: recordingType }), durationMs, heardSpeech, meterFailed, speechStartedAt }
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
    const recorder = recorderRef.current
    const resolver = stopResolverRef.current
    stopResolverRef.current = null
    endedTakeRef.current = null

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
