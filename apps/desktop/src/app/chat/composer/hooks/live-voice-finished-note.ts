/**
 * The "finished" note a live voice gets once Hermes' task is over, so a later "how far along are
 * you?" is answered "that's done" instead of from the last progress note. Held until the voice has
 * finished saying the result: sent at the first quiet moment, or as soon as the user speaks (`send`:
 * a long result can run right up to their status question, and the voice answers it before the
 * floor is quiet again). Dropped when a new task starts or the call is replaced.
 */
import type { VoiceLiveTransport } from '@/lib/voice-live'
import { voiceFinishedNote } from '@/lib/voice-progress'

// The note waits this long after the turn settles (the voice is about to say the result) and then
// for a quiet moment, so it never lands over the result itself.
const FINISHED_NOTE_HOLD_MS = 2_000
const FINISHED_NOTE_POLL_MS = 300

interface LiveFinishedNoteOptions {
  /** The transport of the call in progress (a new call replaces it). */
  session: () => null | VoiceLiveTransport
  /** A Hermes task is running: the note is stale. */
  delegating: () => boolean
  /** Neither the user nor the voice is talking at `now`. */
  floorFree: (now: number) => boolean
}

interface PendingNote {
  delegationId: string
  result: null | string
  session: VoiceLiveTransport
}

export class LiveFinishedNote {
  private pending: null | PendingNote = null
  private timer: null | number = null

  constructor(private readonly options: LiveFinishedNoteOptions) {}

  /** Task `delegationId` on `session` settled with `result` (null: nothing to say). */
  schedule(session: VoiceLiveTransport, delegationId: string, result: null | string): void {
    this.cancel()
    this.pending = { delegationId, result, session }
    const settledAt = Date.now()

    this.timer = window.setInterval(() => {
      const now = Date.now()

      if (this.options.session() !== session || this.options.delegating()) {
        this.cancel()

        return
      }

      if (now - settledAt >= FINISHED_NOTE_HOLD_MS && this.options.floorFree(now)) {
        this.send()
      }
    }, FINISHED_NOTE_POLL_MS)
  }

  /** Send the waiting note now, if its call is still on and no new task started. */
  send(): void {
    const pending = this.pending
    this.cancel()

    if (pending && this.options.session() === pending.session && !this.options.delegating()) {
      pending.session.think(pending.delegationId, voiceFinishedNote(pending.result))
    }
  }

  cancel(): void {
    this.pending = null

    if (this.timer !== null) {
      window.clearInterval(this.timer)
      this.timer = null
    }
  }
}
