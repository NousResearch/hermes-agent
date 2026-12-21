/**
 * Who holds the floor in a live voice call: the user (engine VAD, or input transcript deltas on
 * GPT-Live, which has no VAD event), the voice model, or nobody. The conversation hook asks it
 * when Hermes' streamed reply may start (never over the user, never over the voice's own answer)
 * and when a long, silent delegation is due a spoken progress line.
 */

/** Input transcript deltas arrive while the user talks: one this recent means they still are. */
export const USER_FRAGMENT_ACTIVE_MS = 800
/** Quiet after the voice's own speech before Hermes' reply may start. */
export const RESULT_QUIET_AFTER_MOUTH_MS = 600
/** Quiet after the user's speech before Hermes' reply may start: longer, so the voice's own answer
 *  to what they just said (which starts ~1 s later) is not talked over. */
export const RESULT_QUIET_AFTER_USER_MS = 1_500
/** A delegation this long with nobody speaking gets one spoken progress line... */
export const PROACTIVE_PROGRESS_FIRST_MS = 12_000
/** ...and at most one more per this interval after that while the status changes. */
export const PROACTIVE_PROGRESS_EVERY_MS = 20_000
/** On an unchanged status the interval doubles per line said on it, up to this many times (20 → 40 → 80 s). */
export const PROACTIVE_PROGRESS_MAX_DOUBLINGS = 2

/** When a silent delegation's next spoken progress line is due. On an unchanged status the voice can
 *  only rephrase the same line ("I'm searching…", "still searching…"), which users hear as Hermes
 *  repeating itself, so each further line on that status waits twice as long; a new status resets it. */
export class ProgressCadence {
  private lastAt = 0
  private note: null | string = null
  private linesOnNote = 0

  reset(): void {
    this.lastAt = 0
    this.note = null
    this.linesOnNote = 0
  }

  due(now: number, quietMs: number, note: null | string): boolean {
    if (quietMs < PROACTIVE_PROGRESS_FIRST_MS) {
      return false
    }

    if (this.lastAt === 0) {
      return true
    }

    const doublings = note === this.note ? Math.min(this.linesOnNote + 1, PROACTIVE_PROGRESS_MAX_DOUBLINGS) : 0

    return now - this.lastAt >= PROACTIVE_PROGRESS_EVERY_MS * 2 ** doublings
  }

  said(now: number, note: null | string): void {
    this.linesOnNote = this.lastAt !== 0 && note === this.note ? this.linesOnNote + 1 : 0
    this.lastAt = now
    this.note = note
  }
}

export class VoiceFloor {
  private userSpeaking = false
  private mouthSpeaking = false
  private lastUserAt = 0
  private lastMouthAt = 0

  /** A user transcript fragment arrived. */
  userHeard(now: number): void {
    this.lastUserAt = now
  }

  userSpeakingChange(speaking: boolean, now: number): void {
    this.userSpeaking = speaking
    this.lastUserAt = now
  }

  mouthSpeakingChange(speaking: boolean, now: number): void {
    this.mouthSpeaking = speaking
    this.lastMouthAt = now
  }

  /** Something was just said to the voice or by it (a new delegation counts as the user's turn). */
  touch(now: number): void {
    this.lastUserAt = Math.max(this.lastUserAt, now)
  }

  userTalking(now: number): boolean {
    return this.userSpeaking || now - this.lastUserAt < USER_FRAGMENT_ACTIVE_MS
  }

  /** Nobody is speaking, and nobody has for long enough that a reply can start without colliding. */
  free(now: number): boolean {
    return (
      !this.userTalking(now) &&
      !this.mouthSpeaking &&
      now - this.lastMouthAt >= RESULT_QUIET_AFTER_MOUTH_MS &&
      now - this.lastUserAt >= RESULT_QUIET_AFTER_USER_MS
    )
  }

  /** How long nobody has spoken (0 while someone does). */
  quietFor(now: number): number {
    return this.userTalking(now) || this.mouthSpeaking ? 0 : now - Math.max(this.lastUserAt, this.lastMouthAt)
  }
}
