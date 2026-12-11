/**
 * Who holds the floor in a live voice call: the user (engine VAD, or input transcript deltas on
 * GPT-Live, which has no VAD event), the voice model, or nobody. The conversation hook asks it
 * when Hermes' streamed reply may start (never over the user, never over the voice's own answer)
 * and when a long, silent delegation is due a spoken progress line.
 */

/** Input transcript deltas arrive while the user talks: one this recent means they still are. */
export const USER_FRAGMENT_ACTIVE_MS = 800
/** A delegation this long with nobody speaking gets one spoken progress line... */
export const PROACTIVE_PROGRESS_FIRST_MS = 12_000
/** ...and at most one more per this interval after that. */
export const PROACTIVE_PROGRESS_EVERY_MS = 20_000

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

  /** How long nobody has spoken (0 while someone does). */
  quietFor(now: number): number {
    return this.userTalking(now) || this.mouthSpeaking ? 0 : now - Math.max(this.lastUserAt, this.lastMouthAt)
  }

  /** A delegation still without a result is due a spoken progress line. `lastAt` 0 = none yet. */
  progressDue(now: number, lastAt: number): boolean {
    return (
      this.quietFor(now) >= PROACTIVE_PROGRESS_FIRST_MS && (lastAt === 0 || now - lastAt >= PROACTIVE_PROGRESS_EVERY_MS)
    )
  }
}
