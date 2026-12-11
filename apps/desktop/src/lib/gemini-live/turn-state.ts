/** Gemini Live model-turn bookkeeping: active/working/paused/suppressing flags and their watchdogs.
 *  Pure: time comes from the injected `now`, and the owner drives `tick()` from its own timer. */

/** Gemini Live can freeze silently while "working"; force-clear so queued results never hang. */
export const WORKING_CAP_MS = 45_000
/** A manual Interrupt swallows the rest of the in-flight reply; give up if no audio arrives for this long. */
export const SUPPRESSION_TIMEOUT_MS = 5_000
/** A result is delivered only after the user has been silent this long... */
export const RESULT_USER_QUIET_MS = 2_000
/** ...and the model has been silent this long, so it never talks over either side. */
export const RESULT_MODEL_QUIET_MS = 1_000

export type InteractionStatus = 'IN_PROGRESS' | 'IDLE'

export interface GeminiTurnStateOptions {
  now: () => number
  /** Fires after the new state is fully committed, so `idle()` called from inside already sees it. */
  onWorkingChange?: (working: boolean) => void
  /** Fires on every model-turn active edge (after commit). `false` is the active-to-inactive edge the owner
   *  uses to arm its speaking tail; it also fires when `interrupted`, `onSetupComplete` or the freeze
   *  watchdog clears a live turn. */
  onActiveChange?: (active: boolean) => void
}

export class GeminiTurnState {
  private active = false
  private working = false
  private paused = false
  private suppress = false
  private generation = 0
  private userSpeechAt = Number.NEGATIVE_INFINITY
  private modelTurnEndAt = Number.NEGATIVE_INFINITY
  private workingSince = 0
  private suppressedAt = 0

  private readonly options: GeminiTurnStateOptions

  constructor(options: GeminiTurnStateOptions) {
    this.options = options
  }

  get modelTurnActive(): boolean {
    return this.active
  }

  get modelWorking(): boolean {
    return this.working
  }

  get pausedReply(): boolean {
    return this.paused
  }

  get suppressing(): boolean {
    return this.suppress
  }

  get turnGeneration(): number {
    return this.generation
  }

  get lastUserSpeechAt(): number {
    return this.userSpeechAt
  }

  get lastModelTurnEndAt(): number {
    return this.modelTurnEndAt
  }

  onSetupComplete(): void {
    this.paused = false
    this.suppress = false
    this.commit(false, false)
  }

  onInterrupted(): void {
    this.generation += 1
    this.paused = false
    this.suppress = false
    this.commit(this.working, false)
  }

  onInteractionStatus(status: InteractionStatus): void {
    if (status === 'IN_PROGRESS') {
      this.commit(true, this.active)

      return
    }

    // A reply paused for the work has now really ended, so the idle gate may open.
    if (this.paused) {
      this.paused = false
      this.modelTurnEndAt = this.options.now()
    }

    this.commit(false, this.active)
  }

  /** False means the caller must drop this chunk: the user interrupted the rest of the reply. */
  onAudio(): boolean {
    if (this.suppress) {
      this.suppressedAt = this.options.now()

      return false
    }

    this.commit(this.working, true)

    return true
  }

  onOutputTranscript(): void {
    this.commit(this.working, true)
  }

  onTurnComplete(): 'paused' | 'settled' {
    this.suppress = false

    // `interactionStatus` drives `working`: a turn that ends while work is in flight is paused, not settled.
    if (this.working) {
      this.paused = true
      this.commit(this.working, false)

      return 'paused'
    }

    this.paused = false
    this.modelTurnEndAt = this.options.now()
    this.commit(this.working, false)

    return 'settled'
  }

  onUserTranscript(): void {
    this.userSpeechAt = this.options.now()

    // Fresh user speech ends the swallowed reply; a new model turn already admitted stays untouched.
    if (this.suppress) {
      this.suppress = false
      this.commit(this.working, false)
    }
  }

  /** Manual Interrupt. Only an active turn is suppressed: tapping during trailing playback must not
   *  swallow the NEXT reply. */
  interrupt(): void {
    this.generation += 1
    this.suppress = this.active
    this.suppressedAt = this.options.now()
  }

  idle(playerPlaying: boolean): boolean {
    const now = this.options.now()

    return (
      !this.active &&
      !this.working &&
      !playerPlaying &&
      now - this.userSpeechAt >= RESULT_USER_QUIET_MS &&
      now - this.modelTurnEndAt >= RESULT_MODEL_QUIET_MS
    )
  }

  tick(): void {
    const now = this.options.now()

    if (this.suppress && now - this.suppressedAt >= SUPPRESSION_TIMEOUT_MS) {
      // The swallowed reply never sends turnComplete, so treat it as ended rather than leaving `active` set.
      this.suppress = false
      this.modelTurnEndAt = now
      this.commit(this.working, false)
    }

    if (this.working && now - this.workingSince >= WORKING_CAP_MS) {
      // A frozen model never sends turnComplete, so a stale active turn would block idle() forever too.
      this.paused = false
      this.modelTurnEndAt = now
      this.commit(false, false)
    }
  }

  // Commit every flag before any callback runs: a callback may pump queued results straight into idle().
  private commit(working: boolean, active: boolean): void {
    const workingChanged = this.working !== working
    const activeChanged = this.active !== active

    this.working = working
    this.active = active

    if (workingChanged && working) {
      this.workingSince = this.options.now()
    }

    if (workingChanged) {
      this.options.onWorkingChange?.(working)
    }

    if (activeChanged) {
      this.options.onActiveChange?.(active)
    }
  }
}
