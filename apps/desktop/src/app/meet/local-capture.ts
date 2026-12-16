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
//   `stop('disconnect')`) and byte/chunk/duration caps.
// - A recorder error keeps nothing: the take ends in `error` with every
//   buffered chunk dropped and no playback URL.
// - Opt-in quiet watch (WORK-039, off unless `start()` gets a config): the
//   level of the SAME granted stream is sampled on the elapsed ticker. Only
//   measured, recording time counts as quiet, on a monotonic clock; a gap
//   between samples longer than a few ticks is never credited; pause holds
//   the timer; the warning runs its full window before a `silence` stop;
//   `keepRecording()` restarts the timer. Nothing ever resumes a paused or
//   stopped take.

import { type MeetingAudioReadiness, micStateForError } from './audio-readiness'
import { createStreamLevelMeter, type LevelMeter, type QuietWatchConfig } from './quiet-watch'

export type LocalCaptureStatus = 'idle' | 'requesting' | 'recording' | 'paused' | 'stopping' | 'stopped' | 'error'

export type CaptureStopReason =
  | 'user'
  | 'disconnect'
  | 'hidden'
  | 'device-ended'
  | 'owner-changed'
  /** The opted-in quiet watch ran out after its warning. */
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

export interface LocalCaptureLimits {
  maxBytes: number
  maxChunks: number
  maxDurationMs: number
}

/** Opt-in quiet watch state; `null` on the snapshot when the take has none. */
export interface QuietWatchSnapshot {
  warnAfterMs: number
  stopAfterMs: number
  /** Measured quiet time so far (recording time only). */
  quietMs: number
  /** The warning is showing; the take stops when `stopInMs` reaches 0. */
  warning: boolean
  /** Time left in the warning window; `null` before the warning. */
  stopInMs: number | null
  /** The level could not be measured, so the quiet watch is not running. */
  unavailable: boolean
}

export interface LocalCaptureSnapshot {
  status: LocalCaptureStatus
  error: LocalCaptureError | null
  stopReason: CaptureStopReason | null
  elapsedMs: number
  bytes: number
  chunks: number
  limits: LocalCaptureLimits
  playbackUrl: string | null
  mimeType: string | null
  quiet: QuietWatchSnapshot | null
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
  createObjectURL?: (blob: Blob) => string
  revokeObjectURL?: (url: string) => void
  /** Level meter on the granted stream (no new capture); `null` = unmeasurable. */
  createLevelMeter?: (stream: MediaStream) => LevelMeter | null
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
  /** Opt-in quiet watch for this take; omitted or `null` keeps it off. */
  quiet?: QuietWatchConfig | null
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
  /** Restart the quiet timer (the warning's "Keep recording"). */
  keepRecording: () => void
  setOwner: (ownerKey: string | null) => void
  discard: () => void
  dispose: () => void
}

export const LOCAL_CAPTURE_DEFAULTS = {
  timesliceMs: 1_000,
  tickMs: 250,
  permissionTimeoutMs: 15_000,
  limits: { maxBytes: 64 * 1024 * 1024, maxChunks: 7_200, maxDurationMs: 2 * 60 * 60 * 1_000 }
} as const

function defaultMedia(): LocalCaptureMedia {
  const devices = typeof navigator === 'undefined' ? undefined : navigator.mediaDevices
  const Recorder = typeof MediaRecorder === 'undefined' ? undefined : MediaRecorder

  return {
    getUserMedia: devices?.getUserMedia ? constraints => devices.getUserMedia(constraints) : undefined,
    createRecorder: Recorder ? stream => new Recorder(stream) as unknown as RecorderLike : undefined,
    createObjectURL: typeof URL?.createObjectURL === 'function' ? blob => URL.createObjectURL(blob) : undefined,
    revokeObjectURL: typeof URL?.revokeObjectURL === 'function' ? url => URL.revokeObjectURL(url) : undefined,
    createLevelMeter: createStreamLevelMeter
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
  ticker: ReturnType<typeof setInterval> | undefined
  permissionTimer: ReturnType<typeof setTimeout> | undefined
  segmentStartedAt: number | null
  recordedMs: number
  quiet: QuietWatchConfig | null
  meter: LevelMeter | null
  quietMs: number
  /** `quietMs` when the warning showed; the stop waits out the whole window. */
  warnedAtMs: number | null
  /** Last level sample time; `null` while paused, so paused time never counts. */
  sampledAt: number | null
  dead: boolean
  /** Resolves a pending start() when the take ends before the grant does. */
  settle: (() => void) | null
}

export function createLocalCaptureController(options: LocalCaptureOptions = {}): LocalCaptureController {
  const media = { ...defaultMedia(), ...options.media }
  // Monotonic: a wall-clock change never moves elapsed or quiet time.
  const now = options.now ?? (() => performance.now())
  const timesliceMs = options.timesliceMs ?? LOCAL_CAPTURE_DEFAULTS.timesliceMs
  const tickMs = options.tickMs ?? LOCAL_CAPTURE_DEFAULTS.tickMs
  /** Longest sample gap still counted as observed quiet (timer jitter, 1 s background clamp). */
  const maxQuietStepMs = Math.max(4 * tickMs, 1_000)
  const permissionTimeoutMs = options.permissionTimeoutMs ?? LOCAL_CAPTURE_DEFAULTS.permissionTimeoutMs
  const limits: LocalCaptureLimits = { ...LOCAL_CAPTURE_DEFAULTS.limits, ...options.limits }
  const listeners = new Set<(snapshot: LocalCaptureSnapshot) => void>()
  let owner = options.ownerKey ?? null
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
    playbackUrl: null,
    mimeType: null,
    quiet: null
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

  /** Release the mic and timers; buffers are untouched. */
  const releaseInputs = (t: Take) => {
    clearInterval(t.ticker)
    clearTimeout(t.permissionTimer)
    t.ticker = undefined
    t.meter?.close()
    t.meter = null
    t.sampledAt = null
    stopTracks(t.stream)
    t.stream = null
  }

  const quietSnapshot = (t: Take, unavailable = false): QuietWatchSnapshot | null => {
    if (!t.quiet) {
      return null
    }

    const windowMs = t.quiet.stopAfterMs - t.quiet.warnAfterMs

    return {
      warnAfterMs: t.quiet.warnAfterMs,
      stopAfterMs: t.quiet.stopAfterMs,
      quietMs: t.quietMs,
      warning: t.warnedAtMs !== null,
      stopInMs: t.warnedAtMs === null ? null : Math.max(0, windowMs - (t.quietMs - t.warnedAtMs)),
      unavailable
    }
  }

  /** One level sample; returns true when the quiet watch ended the take. */
  const sampleQuiet = (t: Take): boolean => {
    if (!t.quiet || !t.meter) {
      return false
    }

    const at = now()
    const step = at - (t.sampledAt ?? at)
    t.sampledAt = at
    const level = t.meter.read()

    if (level === null) {
      // Unmeasured time is never quiet time.
      return false
    }

    if (level >= t.quiet.threshold) {
      t.quietMs = 0
      t.warnedAtMs = null

      return false
    }

    // Only the span since a sample one tick ago was observed; a longer gap
    // (sleep, a starved or throttled timer) or a clock step credits nothing.
    if (step > 0 && step <= maxQuietStepMs) {
      t.quietMs += step
    }

    if (t.warnedAtMs === null) {
      if (t.quietMs >= t.quiet.warnAfterMs) {
        t.warnedAtMs = t.quietMs
      }

      return false
    }

    // The stop comes only after the full warning window was shown.
    if (t.quietMs - t.warnedAtMs >= t.quiet.stopAfterMs - t.quiet.warnAfterMs) {
      emit({ quiet: quietSnapshot(t) })
      stop('silence')

      return true
    }

    return false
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

    if (sampleQuiet(t)) {
      return
    }

    emit({ elapsedMs, quiet: quietSnapshot(t, snapshot.quiet?.unavailable) })
  }

  /** End the take keeping nothing: mic released, every chunk dropped, no URL. */
  const fail = (t: Take, error: LocalCaptureError, stopReason: CaptureStopReason | null = null) => {
    t.dead = true
    releaseInputs(t)
    t.chunks = []

    try {
      // A late final chunk or `stop` from the recorder lands on a dead take.
      if (t.recorder && t.recorder.state !== 'inactive') {
        t.recorder.stop()
      }
    } catch {
      // The recorder is already gone.
    }

    if (take === t) {
      take = null
    }

    emit({ status: 'error', error, stopReason, bytes: 0, chunks: 0, elapsedMs: 0, playbackUrl: null, quiet: null })
    t.settle?.()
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
    emit({ status: 'stopped', playbackUrl, mimeType: type })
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
        if (!t.dead && take === t) {
          fail(t, 'recorder-failed', 'recorder-error')
        }
      })
      t.recorder = recorder
      recorder.start(timesliceMs)
    } catch {
      fail(t, 'recorder-failed')

      return
    }

    t.segmentStartedAt = now()
    let unavailable = false

    if (t.quiet) {
      // The level comes from the stream the recorder already holds.
      try {
        t.meter = media.createLevelMeter?.(stream) ?? null
      } catch {
        t.meter = null
      }

      unavailable = t.meter === null
      t.sampledAt = t.segmentStartedAt
    }

    t.ticker = setInterval(() => tick(t), tickMs)
    emit({ status: 'recording', mimeType: recorder.mimeType || null, quiet: quietSnapshot(t, unavailable) })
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
      ticker: undefined,
      permissionTimer: undefined,
      segmentStartedAt: null,
      recordedMs: 0,
      quiet: input.quiet && input.quiet.stopAfterMs > input.quiet.warnAfterMs ? { ...input.quiet } : null,
      meter: null,
      quietMs: 0,
      warnedAtMs: null,
      sampledAt: null,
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
      quiet: null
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
    // The quiet timer holds its value while paused and counts nothing.
    t.sampledAt = null
    emit({ status: 'paused', elapsedMs: t.recordedMs })
  }

  const resume = () => {
    const t = take

    if (!t || t.dead || snapshot.status !== 'paused' || !t.recorder) {
      return
    }

    t.recorder.resume()
    t.segmentStartedAt = now()
    t.sampledAt = t.meter ? t.segmentStartedAt : null
    emit({ status: 'recording' })
  }

  const keepRecording = () => {
    const t = take

    if (!t || t.dead || !t.quiet || (snapshot.status !== 'recording' && snapshot.status !== 'paused')) {
      return
    }

    t.quietMs = 0
    t.warnedAtMs = null
    emit({ quiet: quietSnapshot(t, snapshot.quiet?.unavailable) })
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
    // The mic goes first; the recorder flushes its final chunk then fires `stop`.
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
      quiet: null
    })
    t?.settle?.()
  }

  const setOwner = (ownerKey: string | null) => {
    if (ownerKey !== owner) {
      owner = ownerKey
      stop('owner-changed')
    }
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
    keepRecording,
    setOwner,
    discard,
    dispose
  }
}
