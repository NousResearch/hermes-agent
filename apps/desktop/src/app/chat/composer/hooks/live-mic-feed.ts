/**
 * A live call's mic, as the call strip shows it (display only, never sent anywhere):
 *
 * - `words`: what the user is saying that is not in the chat yet (LiveVoiceCaptions' interim:
 *   cleared in the tick the "You said" caption or the hand-off's prompt row takes it, and at end).
 * - `level`: the mic's loudness, 0..1, read off the engine's own capture (lib/voice-mic-level-tap).
 * - `stream`: that capture, while the call holds it (wake-call-quiet.ts listens for a voice on it).
 *
 * One feed per call hook (like its `levelStore`), so two composers never share a call's words.
 */
import { atom, type ReadableAtom, type WritableAtom } from 'nanostores'

import { type MicLevelTap, openMicLevelTap } from '@/lib/voice-mic-level-tap'

export interface LiveMicFeed {
  readonly level: ReadableAtom<number>
  readonly stream: ReadableAtom<MediaStream | null>
  readonly words: WritableAtom<string>
  /** The call's capture opened: read its loudness (a previous capture's reading stops). */
  attach: (stream: MediaStream) => void
  /** The call ended (or never started): words and level go blank and the reading stops. */
  reset: () => void
}

export function createLiveMicFeed(openTap: typeof openMicLevelTap = openMicLevelTap): LiveMicFeed {
  const level = atom(0)
  const capture = atom<MediaStream | null>(null)
  const words = atom('')
  let tap: MicLevelTap | null = null

  const stopTap = () => {
    tap?.close()
    tap = null
    level.set(0)
    capture.set(null)
  }

  return {
    attach: stream => {
      stopTap()
      tap = openTap(stream, value => level.set(value))
      capture.set(stream)
    },
    level,
    reset: () => {
      stopTap()
      words.set('')
    },
    stream: capture,
    words
  }
}
