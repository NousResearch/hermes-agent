// Local, in-memory mic recording for in-person notes.
//
// - Nothing listens until `start()` is called from a user action, after
//   consent and a verified mic-only readiness (see audio-readiness.ts).
// - Audio stays in this renderer's memory as bounded MediaRecorder chunks.
//   No transcription, no model, no network, no file writes. Playback is a
//   local `blob:` object URL created only once the take has stopped.
// - `discard()` drops every chunk and revokes the URL; callbacks that arrive
//   late (a permission grant, a final `dataavailable`, a recorder `stop`) for
//   a discarded or replaced take are ignored and their tracks released.
// - No retries: a failed start reports an error and waits for the user.
// - Capture stops on page hide, device end, owner change, disconnect (via
//   `stop('disconnect')`), byte/chunk/duration caps, and an optional,
//   user-set silence policy measured only while recording.

import { closeMeterContext } from '@/lib/mic-meter-context'

import { type MeetingAudioReadiness, micStateForError } from './audio-readiness'

export type LocalCaptureStatus = 'idle' | 'requesting' | 'recording' | 'paused' | 'stopping' | 'stopped' | 'error'

export type CaptureStopReason =
  | 'user'
  | 'disconnect'
  | 'hidden'
  | 'device-ended'
  | 'owner-changed'
  | 'silence'
  | 'limit'
  | 'recorder-error'
  | 'discarded'

export type LocalCaptureError =
  | 'consent-required'
  | 'not-ready'
  | 'unsaved-take'
  | 'busy'
  | 'not-mic-only'
  | 'denied'
  | 'no-device'
  | 'in-use'
  | 'permission-timeout'
  | 'unsupported'
  | 'recorder-failed'
  | 'error'

export interface SilencePolicy {
  /** Show a warning after this much continuous silence while recording. */
  warnAfterMs: number
  /** Optionally stop the take after this much continuous silence. */
  stopAfterMs?: number
  /** RMS level below which a sample counts as silent. */
  threshold?: number
}

export interface LocalCaptureLimits {
  maxBytes: number
  maxChunks: number
  maxDurationMs: number
}

export interface LocalCaptureSnapshot {
  status: LocalCaptureStatus
  error: LocalCaptureError | null
  stopReason: CaptureStopReason | null
  elapsedMs: number
  bytes: number
  chunks: number
  limits: LocalCaptureLimits
  silence: { policy: SilencePolicy | null; silentForMs: number; warning: boolean }
  playbackUrl: string | null
  mimeType: string | null
}

/** The slice of MediaRecorder the controller drives. */
export interface RecorderLike {
  readonly state: 'inactive' | 'recording' | 'paused'
  readonly mimeType: string
  start: (timesliceMs: number) => void
  pause: () => void
  resume: () => void
  stop: () => void
  addEventListener: (type: 'dataavailable' | 'stop' | 'error', listener: (event: { data?: Blob }) => void) => void
}

export interface CaptureLifecycle {
  /** Subscribe to "page hidden / going away"; returns an unsubscribe. */
  onHidden: (listener: () => void) => () => void
}

/** Media seams; tests pass synthetic ones, production omits them. */
export interface LocalCaptureMedia {
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream>
  createRecorder?: (stream: MediaStream) => RecorderLike
  createAudioContext?: () => AudioContext
  closeAudioContext?: (context: AudioContext) => void
  createObjectURL?: (blob: Blob) => string
  revokeObjectURL?: (url: string) => void
}

export interface LocalCaptureOptions {
  media?: LocalCaptureMedia
  lifecycle?: CaptureLifecycle | null
  ownerKey?: string | null
  timesliceMs?: number
  tickMs?: number
  permissionTimeoutMs?: number
  limits?: Partial<LocalCaptureLimits>
  now?: () => number
}

export interface StartCaptureInput {
  readiness: MeetingAudioReadiness
  consent: boolean
  deviceId?: string
}

export interface StartCaptureResult {
  ok: boolean
  error: LocalCaptureError | null
  snapshot: LocalCaptureSnapshot
}

export interface LocalCaptureController {
  getSnapshot: () => LocalCaptureSnapshot
  subscribe: (listener: (snapshot: LocalCaptureSnapshot) => void) => () => void
  start: (input: StartCaptureInput) => Promise<StartCaptureResult>
  pause: () => void
  resume: () => void
  stop: (reason?: CaptureStopReason) => void
  setOwner: (ownerKey: string | null) => void
  setSilencePolicy: (policy: SilencePolicy | null) => void
  discard: () => void
  dispose: () => void
}

export const LOCAL_CAPTURE_DEFAULTS = {
  timesliceMs: 1_000,
  tickMs: 250,
  permissionTimeoutMs: 15_000,
  silenceThreshold: 0.01,
  limits: { maxBytes: 64 * 1024 * 1024, maxChunks: 7_200, maxDurationMs: 2 * 60 * 60 * 1_000 }
} as const

function defaultMedia(): LocalCaptureMedia {
  const devices = typeof navigator === 'undefined' ? undefined : navigator.mediaDevices
  const Recorder = typeof MediaRecorder === 'undefined' ? undefined : MediaRecorder

  const AudioCtor =
    typeof window === 'undefined'
      ? undefined
      : window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext

  return {
    getUserMedia: devices?.getUserMedia ? constraints => devices.getUserMedia(constraints) : undefined,
    createRecorder: Recorder ? stream => new Recorder(stream) as unknown as RecorderLike : undefined,
    createAudioContext: AudioCtor ? () => new AudioCtor() : undefined,
    closeAudioContext: closeMeterContext,
    createObjectURL: typeof URL?.createObjectURL === 'function' ? blob => URL.createObjectURL(blob) : undefined,
    revokeObjectURL: typeof URL?.revokeObjectURL === 'function' ? url => URL.revokeObjectURL(url) : undefined
  }
}

function defaultLifecycle(): CaptureLifecycle | null {
  if (typeof document === 'undefined' || typeof window === 'undefined') {
    return null
  }

  return {
    onHidden: listener => {
      const onVisibility = () => document.visibilityState === 'hidden' && listener()
      document.addEventListener('visibilitychange', onVisibility)
      window.addEventListener('pagehide', listener)

      return () => {
        document.removeEventListener('visibilitychange', onVisibility)
        window.removeEventListener('pagehide', listener)
      }
    }
  }
}

function stopTracks(stream: MediaStream | null) {
  for (const track of stream?.getTracks() ?? []) {
    try {
      track.stop()
    } catch {
      // Already ended by the OS.
    }
  }
}

function rms(samples: Float32Array): number {
  let sum = 0

  for (const sample of samples) {
    sum += sample * sample
  }

  return samples.length ? Math.sqrt(sum / samples.length) : 0
}

const newFrame = (size: number) => new Float32Array(size)

function readinessAllowsStart(readiness: MeetingAudioReadiness): boolean {
  return (
    readiness.mode === 'in-person' &&
    readiness.canStart &&
    readiness.micOnlyConfirmed &&
    readiness.mic.state === 'heard'
  )
}

/** One recording attempt; every callback checks it is still the live take. */
interface Take {
  stream: MediaStream | null
  recorder: RecorderLike | null
  chunks: Blob[]
  context: AudioContext | null
  analyser: AnalyserNode | null
  frame: ReturnType<typeof newFrame> | null
  ticker: ReturnType<typeof setInterval> | undefined
  permissionTimer: ReturnType<typeof setTimeout> | undefined
  segmentStartedAt: number | null
  recordedMs: number
  silentSince: number | null
  dead: boolean
  /** Resolves a pending start() when the take ends before the grant does. */
  settle: (() => void) | null
}

export function createLocalCaptureController(options: LocalCaptureOptions = {}): LocalCaptureController {
  const media = { ...defaultMedia(), ...options.media }
  const now = options.now ?? (() => Date.now())
  const timesliceMs = options.timesliceMs ?? LOCAL_CAPTURE_DEFAULTS.timesliceMs
  const tickMs = options.tickMs ?? LOCAL_CAPTURE_DEFAULTS.tickMs
  const permissionTimeoutMs = options.permissionTimeoutMs ?? LOCAL_CAPTURE_DEFAULTS.permissionTimeoutMs
  const limits: LocalCaptureLimits = { ...LOCAL_CAPTURE_DEFAULTS.limits, ...options.limits }
  const listeners = new Set<(snapshot: LocalCaptureSnapshot) => void>()
  let owner = options.ownerKey ?? null
  let policy: SilencePolicy | null = null
  let take: Take | null = null
  let disposed = false

  let snapshot: LocalCaptureSnapshot = {
    status: 'idle',
    error: null,
    stopReason: null,
    elapsedMs: 0,
    bytes: 0,
    chunks: 0,
    limits,
    silence: { policy: null, silentForMs: 0, warning: false },
    playbackUrl: null,
    mimeType: null
  }

  const emit = (patch: Partial<LocalCaptureSnapshot>) => {
    snapshot = { ...snapshot, ...patch }

    for (const listener of [...listeners]) {
      listener(snapshot)
    }
  }

  const lifecycle = options.lifecycle === undefined ? defaultLifecycle() : options.lifecycle
  const unsubscribeHidden = lifecycle?.onHidden(() => stop('hidden'))

  const elapsed = (t: Take) => t.recordedMs + (t.segmentStartedAt === null ? 0 : now() - t.segmentStartedAt)

  const closeAnalyser = (t: Take) => {
    if (t.context) {
      try {
        ;(media.closeAudioContext ?? closeMeterContext)(t.context)
      } catch {
        // Nothing left to release.
      }
    }

    t.context = null
    t.analyser = null
    t.frame = null
  }

  /** Release the mic, timers and analyser; buffers are untouched. */
  const releaseInputs = (t: Take) => {
    clearInterval(t.ticker)
    clearTimeout(t.permissionTimer)
    t.ticker = undefined
    stopTracks(t.stream)
    t.stream = null
    closeAnalyser(t)
  }

  const ensureAnalyser = (t: Take) => {
    if (!policy || t.analyser || !t.stream || !media.createAudioContext) {
      return
    }

    try {
      const context = media.createAudioContext()
      const analyser = context.createAnalyser()
      analyser.fftSize = 1024
      context.createMediaStreamSource(t.stream).connect(analyser)
      t.context = context
      t.analyser = analyser
      t.frame = newFrame(analyser.fftSize)
    } catch {
      closeAnalyser(t)
    }
  }

  const tick = (t: Take) => {
    if (t.dead || snapshot.status !== 'recording') {
      return
    }

    const elapsedMs = elapsed(t)

    if (elapsedMs >= limits.maxDurationMs) {
      emit({ elapsedMs })
      stop('limit')

      return
    }

    let silence = snapshot.silence

    if (policy && t.analyser && t.frame) {
      t.analyser.getFloatTimeDomainData(t.frame)
      const threshold = policy.threshold ?? LOCAL_CAPTURE_DEFAULTS.silenceThreshold

      if (rms(t.frame) >= threshold) {
        t.silentSince = null
      } else if (t.silentSince === null) {
        t.silentSince = elapsedMs
      }

      const silentForMs = t.silentSince === null ? 0 : elapsedMs - t.silentSince
      silence = { policy, silentForMs, warning: silentForMs >= policy.warnAfterMs }

      if (policy.stopAfterMs !== undefined && silentForMs >= policy.stopAfterMs) {
        emit({ elapsedMs, silence })
        stop('silence')

        return
      }
    }

    emit({ elapsedMs, silence })
  }

  const fail = (t: Take, error: LocalCaptureError) => {
    t.dead = true
    releaseInputs(t)
    t.chunks = []

    if (take === t) {
      take = null
    }

    emit({ status: 'error', error, bytes: 0, chunks: 0, elapsedMs: 0 })
  }

  const finalize = (t: Take) => {
    if (t.dead || take !== t) {
      return
    }

    // The take is sealed: a late `dataavailable` or `error` cannot change it.
    t.dead = true
    releaseInputs(t)
    const type = t.recorder?.mimeType || snapshot.mimeType || 'audio/webm'
    const blob = new Blob(t.chunks, { type })
    const playbackUrl = t.chunks.length && media.createObjectURL ? media.createObjectURL(blob) : null
    emit({ status: 'stopped', playbackUrl, mimeType: type, silence: { ...snapshot.silence, warning: false } })
  }

  const onData = (t: Take, data: Blob | undefined) => {
    if (t.dead || take !== t || !data || data.size === 0) {
      return
    }

    if (snapshot.bytes + data.size > limits.maxBytes || snapshot.chunks + 1 > limits.maxChunks) {
      // Keep the buffer inside the cap: drop this chunk and end the take.
      stop('limit')

      return
    }

    t.chunks.push(data)
    emit({ bytes: snapshot.bytes + data.size, chunks: t.chunks.length })
  }

  const begin = (t: Take, stream: MediaStream) => {
    clearTimeout(t.permissionTimer)
    t.stream = stream

    const videoTracks = stream.getVideoTracks?.() ?? []
    const audioTracks = stream.getAudioTracks()

    if (videoTracks.length > 0 || audioTracks.length === 0) {
      fail(t, audioTracks.length === 0 && videoTracks.length === 0 ? 'no-device' : 'not-mic-only')

      return
    }

    for (const track of audioTracks) {
      track.addEventListener('ended', () => !t.dead && take === t && stop('device-ended'), { once: true })
    }

    let recorder: RecorderLike

    try {
      recorder = media.createRecorder!(stream)
      recorder.addEventListener('dataavailable', event => onData(t, event.data))
      recorder.addEventListener('stop', () => finalize(t))
      recorder.addEventListener('error', () => {
        if (!t.dead && take === t && snapshot.status !== 'stopped') {
          stop('recorder-error')
        }
      })
      t.recorder = recorder
      recorder.start(timesliceMs)
    } catch {
      fail(t, 'recorder-failed')

      return
    }

    t.segmentStartedAt = now()
    ensureAnalyser(t)
    t.ticker = setInterval(() => tick(t), tickMs)
    emit({ status: 'recording', mimeType: recorder.mimeType || null })
  }

  const result = (): StartCaptureResult => ({
    ok: snapshot.status === 'recording',
    error: snapshot.status === 'recording' ? null : snapshot.error,
    snapshot
  })

  const start = (input: StartCaptureInput): Promise<StartCaptureResult> => {
    const refuse = (error: LocalCaptureError) => {
      // A refusal never disturbs a live or stopped take.
      if (snapshot.status === 'idle' || snapshot.status === 'error') {
        emit({ status: 'error', error })
      }

      return Promise.resolve({ ok: false, error, snapshot })
    }

    if (disposed || take) {
      return refuse(snapshot.status === 'stopped' ? 'unsaved-take' : 'busy')
    }

    if (input.consent !== true) {
      return refuse('consent-required')
    }

    if (!readinessAllowsStart(input.readiness)) {
      return refuse('not-ready')
    }

    if (!media.getUserMedia || !media.createRecorder) {
      return refuse('unsupported')
    }

    const t: Take = {
      stream: null,
      recorder: null,
      chunks: [],
      context: null,
      analyser: null,
      frame: null,
      ticker: undefined,
      permissionTimer: undefined,
      segmentStartedAt: null,
      recordedMs: 0,
      silentSince: null,
      dead: false,
      settle: null
    }

    take = t
    emit({
      status: 'requesting',
      error: null,
      stopReason: null,
      elapsedMs: 0,
      bytes: 0,
      chunks: 0,
      playbackUrl: null,
      mimeType: null,
      silence: { policy, silentForMs: 0, warning: false }
    })

    const audio: MediaTrackConstraints | true = input.deviceId ? { deviceId: { exact: input.deviceId } } : true

    return new Promise(resolve => {
      t.settle = () => resolve(result())
      t.permissionTimer = setTimeout(() => {
        if (!t.dead && take === t) {
          fail(t, 'permission-timeout')
        }

        resolve(result())
      }, permissionTimeoutMs)

      media.getUserMedia!({ audio, video: false }).then(
        stream => {
          if (t.dead || take !== t) {
            // Late grant after discard/stop/timeout: release it, report nothing.
            stopTracks(stream)
          } else {
            begin(t, stream)
          }

          resolve(result())
        },
        error => {
          if (!t.dead && take === t) {
            const state = micStateForError(error)
            fail(t, state === 'denied' || state === 'no-device' || state === 'in-use' ? state : 'error')
          }

          resolve(result())
        }
      )
    })
  }

  const pause = () => {
    const t = take

    if (!t || t.dead || snapshot.status !== 'recording' || !t.recorder) {
      return
    }

    t.recorder.pause()
    t.recordedMs = elapsed(t)
    t.segmentStartedAt = null
    t.silentSince = null
    emit({ status: 'paused', elapsedMs: t.recordedMs, silence: { policy, silentForMs: 0, warning: false } })
  }

  const resume = () => {
    const t = take

    if (!t || t.dead || snapshot.status !== 'paused' || !t.recorder) {
      return
    }

    t.recorder.resume()
    t.segmentStartedAt = now()
    emit({ status: 'recording' })
  }

  function stop(reason: CaptureStopReason = 'user') {
    const t = take

    if (!t || t.dead) {
      return
    }

    if (snapshot.status === 'requesting') {
      // No recorder yet: abandon the pending grant, keep nothing.
      t.dead = true
      releaseInputs(t)
      take = null
      emit({ status: 'idle', stopReason: reason })
      t.settle?.()

      return
    }

    if (snapshot.status !== 'recording' && snapshot.status !== 'paused') {
      return
    }

    const elapsedMs = elapsed(t)
    t.recordedMs = elapsedMs
    t.segmentStartedAt = null
    // Mic and analyser go first; the recorder flushes its final chunk then fires `stop`.
    releaseInputs(t)
    emit({ status: 'stopping', stopReason: reason, elapsedMs })

    try {
      if (t.recorder && t.recorder.state !== 'inactive') {
        t.recorder.stop()
      } else {
        finalize(t)
      }
    } catch {
      finalize(t)
    }
  }

  const discard = () => {
    const t = take
    const url = snapshot.playbackUrl

    if (t) {
      t.dead = true
      releaseInputs(t)
      t.chunks = []

      try {
        if (t.recorder && t.recorder.state !== 'inactive') {
          t.recorder.stop()
        }
      } catch {
        // The recorder is already gone.
      }
    }

    take = null

    if (url) {
      media.revokeObjectURL?.(url)
    }

    emit({
      status: 'idle',
      error: null,
      stopReason: t ? 'discarded' : null,
      elapsedMs: 0,
      bytes: 0,
      chunks: 0,
      playbackUrl: null,
      mimeType: null,
      silence: { policy, silentForMs: 0, warning: false }
    })
    t?.settle?.()
  }

  const setOwner = (ownerKey: string | null) => {
    if (ownerKey !== owner) {
      owner = ownerKey
      stop('owner-changed')
    }
  }

  const setSilencePolicy = (next: SilencePolicy | null) => {
    policy = next ? { ...next } : null
    const t = take

    if (t && !t.dead) {
      t.silentSince = null

      if (policy && (snapshot.status === 'recording' || snapshot.status === 'paused')) {
        ensureAnalyser(t)
      } else if (!policy) {
        closeAnalyser(t)
      }
    }

    emit({ silence: { policy, silentForMs: 0, warning: false } })
  }

  const dispose = () => {
    if (disposed) {
      return
    }

    discard()
    disposed = true
    unsubscribeHidden?.()
    listeners.clear()
  }

  return {
    getSnapshot: () => snapshot,
    subscribe: listener => {
      listeners.add(listener)

      return () => listeners.delete(listener)
    },
    start,
    pause,
    resume,
    stop,
    setOwner,
    setSilencePolicy,
    discard,
    dispose
  }
}
