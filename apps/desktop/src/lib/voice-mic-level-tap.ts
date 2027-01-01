import { createBudgetedLoop } from '@/lib/budgeted-loop'
import { closeMeterContext } from '@/lib/mic-meter-context'

/**
 * A display-only loudness reading of a live call's microphone, for the call strip's waveform.
 *
 * Engine-independent: every live engine hands over its own echo-cancelled capture
 * (`VoiceLiveHandlers.onMicStream`), so this opens no second device. One AnalyserNode on that
 * stream, read by the budgeted renderer loop at `SAMPLE_FPS` (plenty for 2px bars; the loop parks
 * while the window is hidden). Nothing is sent anywhere.
 */

const SAMPLE_FPS = 16
/** RMS (0..1 of full scale) mapped to 1.0. Speech at a normal distance sits around 0.05-0.2. */
const FULL_SCALE_RMS = 0.22

export interface MicLevelTap {
  close: () => void
}

type BrowserAudioContext = typeof AudioContext

/** RMS of a time-domain frame as a 0..1 display level (square-root curve so quiet words show). */
export function displayLevel(frame: Float32Array): number {
  let sum = 0

  for (const sample of frame) {
    sum += sample * sample
  }

  const rms = Math.sqrt(sum / Math.max(1, frame.length))

  return Math.min(1, Math.sqrt(rms / FULL_SCALE_RMS))
}

/** Read `stream`'s loudness into `onLevel` until `close()`; null when the browser has no Web Audio or
 *  the graph cannot be built (the waveform is optional: it never fails the call it decorates). */
export function openMicLevelTap(stream: MediaStream, onLevel: (level: number) => void): MicLevelTap | null {
  const audioWindow = window as Window & {
    webkitAudioContext?: BrowserAudioContext
  }
  const Ctor = window.AudioContext || audioWindow.webkitAudioContext

  if (!Ctor) {
    return null
  }

  let context: AudioContext | null = null

  try {
    context = new Ctor()
    const audio = context
    const source = audio.createMediaStreamSource(stream)
    const analyser = audio.createAnalyser()
    analyser.fftSize = 1024
    analyser.smoothingTimeConstant = 0
    source.connect(analyser)

    const frame = new Float32Array(analyser.fftSize)

    const loop = createBudgetedLoop(
      () => {
        analyser.getFloatTimeDomainData(frame)
        onLevel(displayLevel(frame))
      },
      { fps: SAMPLE_FPS }
    )

    let closed = false
    void audio.resume().catch(() => undefined)

    return {
      close: () => {
        if (closed) {
          return
        }

        closed = true
        loop.dispose()
        source.disconnect()
        onLevel(0)
        closeMeterContext(audio)
      }
    }
  } catch {
    closeMeterContext(context)

    return null
  }
}
