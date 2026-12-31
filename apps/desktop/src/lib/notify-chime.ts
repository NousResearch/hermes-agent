// The "Sound only" alert mode's cue: one short two-tone ding played in the
// renderer, standing in for the system notification the user asked us not to
// post. A background app's notification bounces its Dock icon on macOS; a
// sound played here does not — which is the whole point of the mode. Shares
// the app's single AudioContext with the other synthesized cues, and plays
// nothing where WebAudio is unavailable.

import { getAudioContext } from '@/lib/audio-context'

interface ChimeTone {
  /** Seconds after the chime starts. */
  at: number
  freq: number
  gain: number
  dur: number
}

// Two overlapping enveloped sines a soft fifth apart, offset like a desk bell:
// quiet and quick — audible from another tab without startling.
const TONES: readonly ChimeTone[] = [
  { at: 0, freq: 880, gain: 0.16, dur: 0.14 },
  { at: 0.09, freq: 1318.5, gain: 0.12, dur: 0.22 }
]

export function playNotifyChime(): void {
  const ac = getAudioContext()

  if (!ac) {
    return
  }

  void ac.resume().catch(() => undefined)

  const master = ac.createGain()
  master.connect(ac.destination)

  const t0 = ac.currentTime

  for (const tone of TONES) {
    const osc = ac.createOscillator()
    const env = ac.createGain()
    const start = t0 + tone.at
    const end = start + tone.dur

    osc.type = 'sine'
    osc.frequency.setValueAtTime(tone.freq, start)

    env.gain.setValueAtTime(0.0001, start)
    env.gain.exponentialRampToValueAtTime(Math.max(tone.gain, 0.0002), start + 0.006)
    env.gain.exponentialRampToValueAtTime(0.0001, end)

    osc.connect(env)
    env.connect(master)
    osc.start(start)
    osc.stop(end + 0.02)
  }
}
