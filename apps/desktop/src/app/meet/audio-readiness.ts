// Meeting audio readiness: the two sides of a call are separate sources.
//
// - The microphone (your side) can be tested here, but only when the user
//   presses a button: a short getUserMedia + WebAudio level check that keeps
//   nothing but a running peak. No MediaRecorder, no buffers, no uploads.
// - System audio (the other participants) is never probed here. A capture
//   route that can really hear it must say so via `SystemAudioReport`; with no
//   such report the side is honestly "unavailable". There is deliberately no
//   getDisplayMedia call, which would raise a screen-share prompt to guess.
//
// An online call is never ready from a working mic alone. In-person notes need
// the mic plus an explicit "mic-only" confirmation from the user.

import { closeMeterContext } from '@/lib/mic-meter-context'

export type MeetingAudioMode = 'online' | 'in-person'

export type MicCheckState =
  | 'idle'
  | 'requesting'
  | 'measuring'
  | 'heard'
  | 'silent'
  | 'denied'
  | 'no-device'
  | 'in-use'
  | 'unsupported'
  | 'permission-timeout'
  | 'interrupted'
  | 'error'

/** What a capable capture route (plugin) attests about remote audio. */
export type SystemAudioReport =
  | { state: 'unavailable'; reason?: string }
  | { state: 'denied'; reason?: string }
  | { state: 'verified'; routeLabel: string; level?: number }

export type SystemAudioState = 'unknown' | SystemAudioReport['state']

export type MeetingAudioOverall =
  | 'checking'
  | 'needs-mic-check'
  | 'mic-unavailable'
  | 'remote-audio-unavailable'
  | 'needs-confirmation'
  | 'ready'

export interface MeetingAudioReadiness {
  mode: MeetingAudioMode
  mic: { state: MicCheckState; peak: number }
  system: { state: SystemAudioState; routeLabel?: string; reason?: string }
  micOnlyConfirmed: boolean
  overall: MeetingAudioOverall
  /** True only for `overall === 'ready'`; the parent gates its Start on this. */
  canStart: boolean
}

const MIC_FAILED: ReadonlySet<MicCheckState> = new Set(['denied', 'no-device', 'in-use', 'unsupported', 'error'])

export function deriveMeetingAudioReadiness(input: {
  mode: MeetingAudioMode
  mic: { state: MicCheckState; peak: number }
  system?: SystemAudioReport
  micOnlyConfirmed: boolean
}): MeetingAudioReadiness {
  const { mode, mic, system } = input
  const systemView: MeetingAudioReadiness['system'] = !system
    ? { state: 'unknown' }
    : system.state === 'verified'
      ? { state: 'verified', routeLabel: system.routeLabel }
      : { state: system.state, reason: system.reason }

  // Mic-only consent only means something for in-person notes on a heard mic.
  const micOnlyConfirmed = mode === 'in-person' && mic.state === 'heard' && input.micOnlyConfirmed
  const overall = overallFor(mode, mic.state, systemView.state, micOnlyConfirmed)

  return { mode, mic, system: systemView, micOnlyConfirmed, overall, canStart: overall === 'ready' }
}

function overallFor(
  mode: MeetingAudioMode,
  mic: MicCheckState,
  system: SystemAudioState,
  micOnlyConfirmed: boolean
): MeetingAudioOverall {
  if (mic === 'requesting' || mic === 'measuring') {
    return 'checking'
  }

  if (MIC_FAILED.has(mic)) {
    return 'mic-unavailable'
  }

  if (mic !== 'heard') {
    return 'needs-mic-check'
  }

  if (mode === 'online') {
    return system === 'verified' ? 'ready' : 'remote-audio-unavailable'
  }

  return micOnlyConfirmed ? 'ready' : 'needs-confirmation'
}

/** getUserMedia failure → mic row state. */
export function micStateForError(error: unknown): MicCheckState {
  const name = error && typeof error === 'object' && 'name' in error ? String(error.name) : ''

  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
    case 'PermissionDeniedError':
      return 'denied'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
      return 'no-device'
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return 'in-use'
    default:
      return 'error'
  }
}

// ── The level check ──────────────────────────────────────────────────────────

/** Media seams the check uses; tests pass synthetic streams, production omits it. */
export interface AudioReadinessMedia {
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream>
  createAudioContext?: () => AudioContext
  closeAudioContext?: (context: AudioContext) => void
}

export interface MicLevelCheckOptions {
  media?: AudioReadinessMedia
  deviceId?: string
  /** How long to listen once permission is granted. */
  durationMs?: number
  /** Give up on an unanswered permission prompt after this long. */
  permissionTimeoutMs?: number
  /** RMS level that counts as "heard". */
  heardThreshold?: number
  sampleIntervalMs?: number
  onState: (state: MicCheckState, peak: number) => void
  onLevel?: (level: number) => void
}

export interface MicLevelCheck {
  /** Stop now; the state becomes `interrupted` unless the check already ended. */
  abort: () => void
  /** Settles when the check ends and every track and context was released. */
  done: Promise<void>
}

export const MIC_CHECK_DEFAULTS = {
  durationMs: 3_000,
  permissionTimeoutMs: 15_000,
  heardThreshold: 0.02,
  sampleIntervalMs: 50
} as const

function defaultGetUserMedia(): AudioReadinessMedia['getUserMedia'] {
  const devices = typeof navigator === 'undefined' ? undefined : navigator.mediaDevices

  return devices?.getUserMedia ? constraints => devices.getUserMedia(constraints) : undefined
}

function defaultAudioContextFactory(): (() => AudioContext) | undefined {
  if (typeof window === 'undefined') {
    return undefined
  }

  const Ctor =
    window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext

  return Ctor ? () => new Ctor() : undefined
}

function stopStream(stream: MediaStream | null) {
  for (const track of stream?.getTracks() ?? []) {
    try {
      track.stop()
    } catch {
      // A track already ended by the OS has nothing left to release.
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

/**
 * One explicit, short mic level check. Called only from a user action.
 * Every exit path (finish, abort, permission timeout, track end, error)
 * stops the stream's tracks and closes the AudioContext. A permission prompt
 * answered after the check was aborted or timed out has its stream stopped on
 * arrival and never reports.
 */
export function startMicLevelCheck(options: MicLevelCheckOptions): MicLevelCheck {
  const durationMs = options.durationMs ?? MIC_CHECK_DEFAULTS.durationMs
  const permissionTimeoutMs = options.permissionTimeoutMs ?? MIC_CHECK_DEFAULTS.permissionTimeoutMs
  const threshold = options.heardThreshold ?? MIC_CHECK_DEFAULTS.heardThreshold
  const sampleMs = options.sampleIntervalMs ?? MIC_CHECK_DEFAULTS.sampleIntervalMs
  const getUserMedia = options.media?.getUserMedia ?? defaultGetUserMedia()
  const createContext = options.media?.createAudioContext ?? defaultAudioContextFactory()
  const closeContext = options.media?.closeAudioContext ?? closeMeterContext

  let finished = false
  let peak = 0
  let stream: MediaStream | null = null
  let context: AudioContext | null = null
  let permissionTimer: ReturnType<typeof setTimeout> | undefined
  let durationTimer: ReturnType<typeof setTimeout> | undefined
  let sampler: ReturnType<typeof setInterval> | undefined
  let resolveDone: () => void = () => undefined
  const done = new Promise<void>(resolve => (resolveDone = resolve))

  const release = () => {
    clearTimeout(permissionTimer)
    clearTimeout(durationTimer)
    clearInterval(sampler)
    stopStream(stream)
    stream = null

    if (context) {
      closeContext(context)
      context = null
    }
  }

  const finish = (state: MicCheckState) => {
    if (finished) {
      return
    }

    finished = true
    release()
    options.onState(state, peak)
    resolveDone()
  }

  const measure = (granted: MediaStream) => {
    stream = granted
    const [track] = granted.getAudioTracks()

    if (!track || !createContext) {
      finish(track ? 'unsupported' : 'no-device')

      return
    }

    // Device unplugged, another app grabbed it, or the OS slept the device.
    track.addEventListener('ended', () => finish('interrupted'), { once: true })

    try {
      context = createContext()
      const analyser = context.createAnalyser()
      analyser.fftSize = 1024
      context.createMediaStreamSource(granted).connect(analyser)
      // Only the newest analysis frame lives here; it is overwritten every tick.
      const frame = new Float32Array(analyser.fftSize)

      sampler = setInterval(() => {
        analyser.getFloatTimeDomainData(frame)
        const level = rms(frame)
        peak = Math.max(peak, level)
        options.onLevel?.(level)
      }, sampleMs)
    } catch {
      finish('error')

      return
    }

    options.onState('measuring', peak)
    durationTimer = setTimeout(() => finish(peak >= threshold ? 'heard' : 'silent'), durationMs)
  }

  if (!getUserMedia) {
    finish('unsupported')
  } else {
    options.onState('requesting', 0)
    permissionTimer = setTimeout(() => finish('permission-timeout'), permissionTimeoutMs)
    const audio: MediaTrackConstraints | true = options.deviceId ? { deviceId: { exact: options.deviceId } } : true

    getUserMedia({ audio, video: false }).then(
      granted => {
        if (finished) {
          // Late grant after abort/timeout/unmount: release it, report nothing.
          stopStream(granted)

          return
        }

        clearTimeout(permissionTimer)
        measure(granted)
      },
      error => finish(micStateForError(error))
    )
  }

  return { abort: () => finish('interrupted'), done }
}
