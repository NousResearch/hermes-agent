import { isSetupFailure } from './socket'

/** Gaps between replacement attempts while the old socket keeps serving. */
/** The host timer id: `setTimeout`'s return type, so DOM and Node test environments both fit. */
export type HandoffTimerId = ReturnType<typeof setTimeout>

export const HANDOFF_BACKOFF_MS: readonly number[] = [1_000, 2_000, 4_000]

export interface HandoffHost {
  hasHandle(): boolean
  /** Mints with `resume_handle` only, opens the socket and settles once it has completed setup (and been swapped in). */
  openResumed(): Promise<void>
  /** Mints with seeded `history` only. */
  openFresh(): Promise<void>
  dropHandle(): void
  /** A non-retryable refusal; `afterExpiredHandle` when the fresh retry itself was refused. */
  refused(afterExpiredHandle: boolean): void
  /** Every attempt failed. */
  exhausted(): void
}

export interface HandoffTimers {
  setTimer(fn: () => void, ms: number): HandoffTimerId
  clearTimer(id: HandoffTimerId): void
}

/** The one fresh attempt that follows an expired handle failed; never retried. */
class TerminalFresh extends Error {}

/**
 * Replaces the session's socket without ending the conversation: for Gemini's `goAway` (the old socket
 * keeps serving until the new one is ready) and for an unexpected drop (there is no old socket). Failed
 * resumed attempts retry after 1 s, 2 s and 4 s; a refusal (quota, rejected setup) never retries. A
 * handle the server no longer knows is dropped and followed by exactly ONE fresh connection seeded with
 * history; that branch is terminal, so whatever fails there ends the run instead of minting again.
 * `cancel` retires the run: late settlements of its in-flight attempt are ignored.
 */
export class GeminiHandoff {
  private isRunning = false
  private epoch = 0
  private sleeper: null | { id: HandoffTimerId; wake: () => void } = null

  constructor(
    private readonly host: HandoffHost,
    private readonly timers: HandoffTimers
  ) {}

  get running(): boolean {
    return this.isRunning
  }

  begin(): void {
    if (this.isRunning) {
      return
    }

    this.isRunning = true
    this.epoch += 1
    void this.run(this.epoch)
  }

  cancel(): void {
    this.epoch += 1
    this.isRunning = false
    this.sleeper?.wake()
  }

  private async run(epoch: number): Promise<void> {
    for (let attempt = 0; ; attempt += 1) {
      let failure: unknown

      try {
        await this.openOnce(epoch)
        this.endRun(epoch)

        return
      } catch (error) {
        failure = error
      }

      if (epoch !== this.epoch) {
        return
      }

      if (failure instanceof TerminalFresh) {
        this.endRun(epoch)
        this.host.refused(true)

        return
      }

      if (isSetupFailure(failure, 'refused')) {
        this.endRun(epoch)
        this.host.refused(false)

        return
      }

      const delay = HANDOFF_BACKOFF_MS[attempt]

      if (delay === undefined) {
        this.endRun(epoch)
        this.host.exhausted()

        return
      }

      await this.sleep(delay)

      if (epoch !== this.epoch) {
        return
      }
    }
  }

  private async openOnce(epoch: number): Promise<void> {
    if (!this.host.hasHandle()) {
      await this.host.openFresh()

      return
    }

    try {
      await this.host.openResumed()

      return
    } catch (error) {
      if (epoch !== this.epoch || !isSetupFailure(error, 'expired-handle')) {
        throw error
      }
    }

    this.host.dropHandle()

    try {
      await this.host.openFresh()
    } catch {
      throw new TerminalFresh()
    }
  }

  private endRun(epoch: number): void {
    if (epoch === this.epoch) {
      this.isRunning = false
    }
  }

  private sleep(ms: number): Promise<void> {
    return new Promise(resolve => {
      const wake = () => {
        this.timers.clearTimer(sleeper.id)
        this.sleeper = null
        resolve()
      }

      const sleeper = { id: this.timers.setTimer(wake, ms), wake }

      this.sleeper = sleeper
    })
  }
}
