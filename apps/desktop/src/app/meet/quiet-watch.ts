// Opt-in quiet warning + auto-stop for the local mic recording (WORK-039).
//
// - Off unless the user turns it on before Start; every new take starts off.
// - "Quiet" is the measured sound level of the SAME microphone stream the
//   recorder holds: no second capture, no peer or call audio, nothing sent.
// - Only measured time counts: a level that cannot be read never counts as
//   quiet, and paused time is not counted (the timer pauses with the take).
// - The full warning window always runs before the stop, and "Keep recording"
//   restarts the quiet timer from zero. A stop is never undone or resumed.

import { atom } from 'nanostores'

/** What the user chose before Start. */
export interface QuietWatchSettings {
  enabled: boolean
  /** Quiet time after which the take stops. */
  stopAfterMs: number
}

/** The resolved timing the capture controller runs. */
export interface QuietWatchConfig {
  /** Quiet time after which the warning shows. */
  warnAfterMs: number
  /** Quiet time after which the take stops; always past the warning. */
  stopAfterMs: number
  /** RMS level at or above which the mic counts as hearing sound. */
  threshold: number
}

const MINUTE = 60_000

/** The only stop times offered in the UI. */
export const QUIET_STOP_CHOICES_MS = [5 * MINUTE, 10 * MINUTE, 15 * MINUTE, 30 * MINUTE] as const

export const QUIET_WATCH_DEFAULTS = {
  stopAfterMs: 10 * MINUTE,
  /** The warning shows this long before the stop. */
  warnLeadMs: MINUTE,
  /** Below the readiness check's "heard" level (0.02): room tone stays quiet, speech does not. */
  threshold: 0.01
} as const

export const QUIET_WATCH_OFF: QuietWatchSettings = { enabled: false, stopAfterMs: QUIET_WATCH_DEFAULTS.stopAfterMs }

/**
 * The pending choice for the next Start. Reset to off whenever the controls
 * mount and once a Start consumes it, so it is never carried to a later take.
 */
export const $meetQuietWatch = atom<QuietWatchSettings>(QUIET_WATCH_OFF)

export function setMeetQuietWatch(settings: QuietWatchSettings): void {
  $meetQuietWatch.set(settings)
}

export function resetMeetQuietWatch(): void {
  $meetQuietWatch.set(QUIET_WATCH_OFF)
}

/** Settings → controller config; `null` (off) for disabled or invalid input. */
export function quietWatchConfig(settings: QuietWatchSettings | null | undefined): QuietWatchConfig | null {
  if (!settings?.enabled || !Number.isFinite(settings.stopAfterMs)) {
    return null
  }

  const stopAfterMs = settings.stopAfterMs
  const warnAfterMs = stopAfterMs - QUIET_WATCH_DEFAULTS.warnLeadMs

  if (warnAfterMs <= 0) {
    return null
  }

  return { warnAfterMs, stopAfterMs, threshold: QUIET_WATCH_DEFAULTS.threshold }
}

/** Reads the current level of a live stream; `null` when it cannot be measured. */
export interface LevelMeter {
  read: () => number | null
  close: () => void
}

function rms(samples: Float32Array): number {
  let sum = 0

  for (const sample of samples) {
    sum += sample * sample
  }

  return samples.length ? Math.sqrt(sum / samples.length) : 0
}

/**
 * A Web Audio level meter on an already-granted stream. It never opens a
 * device, never connects to the speakers and keeps only the newest analysis
 * frame. Returns `null` when Web Audio is unavailable.
 */
export function createStreamLevelMeter(stream: MediaStream): LevelMeter | null {
  const Ctor =
    typeof window === 'undefined'
      ? undefined
      : window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext

  if (!Ctor) {
    return null
  }

  let context: AudioContext | null = null

  try {
    context = new Ctor()
    const analyser = context.createAnalyser()
    analyser.fftSize = 2048
    const source = context.createMediaStreamSource(stream)
    source.connect(analyser)
    const frame = new Float32Array(analyser.fftSize)
    // Created after the permission grant, the context may start suspended.
    void context.resume?.().catch(() => undefined)
    const live = context

    return {
      // A suspended or closed context reads silence it never measured: report nothing.
      read: () => {
        if (live.state !== 'running') {
          return null
        }

        analyser.getFloatTimeDomainData(frame)

        return rms(frame)
      },
      close: () => {
        try {
          source.disconnect()
        } catch {
          // Already disconnected.
        }

        void live.close().catch(() => undefined)
      }
    }
  } catch {
    void context?.close().catch(() => undefined)

    return null
  }
}
