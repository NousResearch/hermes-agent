import type { ReadableAtom } from 'nanostores'
import { type RefObject, useEffect, useRef } from 'react'

import { closeMeterContext } from '@/lib/mic-meter-context'
import { startVoiceLevelMeter } from '@/lib/voice-level-meter'

/**
 * A call the wake phrase started ends itself when nobody speaks. The phrase can fire with nobody
 * there (a false detection), and a call with no end of its own then kept the microphone, and a
 * paid live call, open for hours (#159337). A call started by hand has no such limit.
 */

/** How long a wake-started call may go with nobody speaking. The time Hermes works or talks does
 *  not count: the count starts over when it is the user's turn again. */
export const WAKE_CALL_QUIET_MS = 30_000

/** The shortest listening take a nearly used-up limit leaves. */
const MIN_QUIET_TAKE_MS = 1_000

/** How often a live call looks whether its quiet limit is reached. */
const QUIET_CHECK_MS = 1_000

/** Loud enough to be speech: the level at which speech-to-text voice chat hears a voice. */
const VOICE_LEVEL = 0.075

/** How long after a voice its words may still arrive. */
const WORDS_TRAIL_MS = 3_000

/** The longest a sound that brings no words puts off the end of the call. */
const WORDS_WAIT_MAX_MS = 10_000

/** The quiet count of a call that listens in takes (speech-to-text voice chat). */
export interface QuietCount {
  /** How long nobody may speak before the call ends; null: the call has no limit. */
  limitMs: null | number
  /** The limit was reached: the call is over. */
  onEnd?: () => void
  /** When the listening began in which nobody has spoken yet. Null: someone spoke, or the count
   *  stopped (Hermes works or talks, the call is muted, a new call); the next listen starts it. */
  since: null | number
}

interface QuietCountOptions extends Omit<QuietCount, 'since'> {
  busy: boolean
  /** The call listens and hears nobody. */
  waits: () => boolean
}

/** Keeps the quiet count of a call that listens in takes. Hermes' work is not quiet: the count stops with it
 *  and starts over when it is done, if the call `waits` for the user then. */
export function useQuietCount(
  count: RefObject<QuietCount>,
  { busy, limitMs, onEnd, waits }: QuietCountOptions
): void {
  count.current.limitMs = limitMs
  count.current.onEnd = onEnd
  const waitsRef = useRef(waits)
  waitsRef.current = waits

  useEffect(() => {
    count.current.since = !busy && waitsRef.current() ? Date.now() : null
  }, [busy, count])
}

/** Nobody has spoken for the call's limit: judged when a take ends with nothing said. */
export function quietOver({ limitMs, since }: QuietCount, now: number): boolean {
  return limitMs !== null && since !== null && now - since >= limitMs
}

/** How long a take opening at `now` waits for speech: `idleMs`, cut short so that it ends when
 *  the call's limit does. */
export function quietTakeMs({ limitMs, since }: QuietCount, idleMs: number, now: number): number {
  return limitMs === null ? idleMs : Math.max(MIN_QUIET_TAKE_MS, Math.min(idleMs, limitMs - (now - (since ?? now))))
}

/** Call `onVoice` while `stream` is as loud as speech, until the returned stop. It follows the
 *  captured audio, so it also hears in a hidden window. No Web Audio: it never calls. */
function listenForVoice(stream: MediaStream, onVoice: () => void): () => void {
  let context: AudioContext | null = null

  try {
    context = new AudioContext()
    const source = context.createMediaStreamSource(stream)
    const onLevel = (level: number) => void (level >= VOICE_LEVEL && onVoice())
    const meter = startVoiceLevelMeter(context, source, onLevel, () => undefined)

    return () => {
      meter.stop()
      closeMeterContext(context)
    }
  } catch {
    closeMeterContext(context)

    return () => undefined
  }
}

/**
 * The quiet count of a live call: `onLimit` runs once when nobody has spoken for `limitMs` (null:
 * no limit). It counts only during the `userTurn` (not while Hermes works, the voice talks, the
 * call is muted or not up yet) and starts over with each. `floor` knows how long nobody has spoken
 * as far as the engine reports it. GPT-Live reports no speech start, only the words, which come
 * after the voice: a voice on the `mic` just before the limit gets a little longer to become words.
 */
export function useQuietHangUp(
  limitMs: null | number,
  userTurn: boolean,
  floor: RefObject<{ quietFor: (now: number) => number }>,
  mic: ReadableAtom<MediaStream | null>,
  onLimit: () => void
): void {
  const onLimitRef = useRef(onLimit)
  onLimitRef.current = onLimit
  const voiceAtRef = useRef(0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- not a mirror: the ref holds when a voice was last heard, not the atom's stream
  useEffect(() => {
    if (limitMs === null) {
      return
    }

    let stop = () => {}

    const unsubscribe = mic.subscribe(stream => {
      stop()
      stop = stream ? listenForVoice(stream, () => (voiceAtRef.current = Date.now())) : () => {}
    })

    return () => {
      unsubscribe()
      stop()
    }
  }, [limitMs, mic])

  useEffect(() => {
    if (limitMs === null || !userTurn) {
      return
    }

    const since = Date.now()

    const timer = window.setInterval(() => {
      const now = Date.now()
      const lastSpokenAt = now - floor.current.quietFor(now)
      const wordsDue = now - voiceAtRef.current < WORDS_TRAIL_MS

      if (now - Math.max(since, lastSpokenAt) >= limitMs + (wordsDue ? WORDS_WAIT_MAX_MS : 0)) {
        window.clearInterval(timer)
        onLimitRef.current()
      }
    }, QUIET_CHECK_MS)

    return () => window.clearInterval(timer)
  }, [floor, limitMs, userTurn])
}
