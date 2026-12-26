import { atom } from 'nanostores'

/** Display-only TTS playback loudness, 0..1. Cosmetic: never drives barge-in. */
export const $voicePlaybackLevel = atom(0)

export function setVoicePlaybackLevel(level: number): void {
  const next = Number.isFinite(level) ? Math.min(1, Math.max(0, level)) : 0

  if ($voicePlaybackLevel.get() === next) {
    return
  }

  $voicePlaybackLevel.set(next)
}
