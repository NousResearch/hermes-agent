import { createBudgetedLoop } from '@/lib/budgeted-loop'
import { displayLevel } from '@/lib/voice-mic-level-tap'
import { $voicePlayback } from '@/store/voice-playback'
import { setVoicePlaybackLevel } from '@/store/voice-playback-level'

/**
 * Cosmetic TTS loudness for the reactive orb. Taps the playback graph when Web
 * Audio is available; otherwise falls back to a speaking/idle envelope so the
 * orb still moves while a reply plays.
 */

const SAMPLE_FPS = 30
const FALLBACK_SPEAKING_LEVEL = 0.42

interface PlaybackTap {
  analyser: AnalyserNode
  context: AudioContext
  frame: Float32Array<ArrayBuffer>
}

const taps = new Map<AudioContext, PlaybackTap>()
let loop: ReturnType<typeof createBudgetedLoop> | null = null
let fallbackUnsub: (() => void) | null = null

function pruneClosedTaps(): void {
  for (const [context] of taps) {
    if (context.state === 'closed') {
      taps.delete(context)
    }
  }
}

function ensureLoop(): void {
  if (loop) {
    loop.wake()

    return
  }

  loop = createBudgetedLoop(
    () => {
      pruneClosedTaps()
      let peak = 0

      for (const tap of taps.values()) {
        tap.analyser.getFloatTimeDomainData(tap.frame)
        peak = Math.max(peak, displayLevel(tap.frame))
      }

      if (taps.size === 0) {
        const speaking = $voicePlayback.get().status === 'speaking'
        setVoicePlaybackLevel(speaking ? FALLBACK_SPEAKING_LEVEL : 0)

        return
      }

      setVoicePlaybackLevel(peak)
    },
    { fps: SAMPLE_FPS }
  )
}

/** Route `source` through an analyser, then to the speakers. Safe to call more than once per context. */
export function tapPlaybackGraph(context: AudioContext, source: AudioNode): void {
  try {
    let tap = taps.get(context)

    if (!tap) {
      const analyser = context.createAnalyser()
      analyser.fftSize = 1024
      analyser.smoothingTimeConstant = 0.4
      analyser.connect(context.destination)
      tap = { analyser, context, frame: new Float32Array(new ArrayBuffer(analyser.fftSize * 4)) }
      taps.set(context, tap)
    }

    source.connect(tap.analyser)
    ensureLoop()
  } catch {
    try {
      source.connect(context.destination)
    } catch {
      // Graph already connected or context closed.
    }

    startPlaybackLevelFallback()
  }
}

/** Speaking/idle envelope when the playback graph cannot be analysed. */
export function startPlaybackLevelFallback(): () => void {
  if (fallbackUnsub) {
    return fallbackUnsub
  }

  const publish = () => {
    pruneClosedTaps()

    if (taps.size > 0) {
      return
    }

    setVoicePlaybackLevel($voicePlayback.get().status === 'speaking' ? FALLBACK_SPEAKING_LEVEL : 0)
  }

  publish()
  const unsub = $voicePlayback.subscribe(publish)

  fallbackUnsub = () => {
    unsub()
    fallbackUnsub = null

    if (taps.size === 0) {
      setVoicePlaybackLevel(0)
    }
  }

  return fallbackUnsub
}

export function resetPlaybackLevelTapForTests(): void {
  loop?.dispose()
  loop = null
  fallbackUnsub?.()
  fallbackUnsub = null
  taps.clear()
  setVoicePlaybackLevel(0)
}
