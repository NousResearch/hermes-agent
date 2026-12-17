/**
 * GPT-Live's spoken results (`session.commentary.append`), one reading at a time.
 *
 * Live, an append that reached GPT-Live while it was already voicing the previous one was
 * acknowledged (`session.commentary.appended`) but never said: the newer answer's sentences were
 * lost while it read the older ones. An append sent before the voice starts on the previous one
 * joins that reading (said in full, live), so only what arrives once the voice is talking waits
 * here, and goes out as one append when the voice has gone quiet. The vendor has no response
 * lifecycle events for this, so the voice's own output (its transcript and audio) is the signal.
 */

/** Quiet after the voice's last output before its reading counts as over. */
export const COMMENTARY_QUIET_MS = 700
/** A reading the voice never started (dropped, or cut by the user before it began) stops
 *  holding the queue after this long. */
export const COMMENTARY_START_MS = 2_500
const POLL_MS = 100

interface Queued {
  delegationId: null | string
  content: string
}

export class LiveCommentaryQueue {
  private readonly queue: Queued[] = []
  /** The reading in flight: what was handed over, when, and whether the voice has started it. */
  private reading: null | { content: string; delegationId: null | string; heard: boolean; since: number } = null
  private lastVoiceAt = 0
  private timer: null | ReturnType<typeof setInterval> = null

  constructor(
    private readonly send: (delegationId: null | string, content: string) => void,
    private readonly utterancePending: () => boolean,
    private readonly onAbandoned?: (delegationId: null | string, content: string) => void
  ) {}

  /** Hand `content` to the voice now, or once it has finished the reading it is voicing. */
  say(delegationId: null | string, content: string): void {
    if (this.reading?.heard) {
      this.queue.push({ content, delegationId })
      this.arm()

      return
    }

    this.send(delegationId, content)
    if (this.reading && this.reading.delegationId === delegationId) {
      this.reading.content = `${this.reading.content} ${content}`
    } else {
      this.reading = { content, delegationId, heard: false, since: Date.now() }
    }
    this.arm()
  }

  /** The voice is producing output (a transcript delta, or audio on its track). */
  voiceHeard(now = Date.now()): void {
    this.lastVoiceAt = now

    if (this.reading) {
      this.reading.heard = true
    }
  }

  /** A newer delegation took over: what is queued for any other one is never said. */
  keepOnly(delegationId: string): void {
    this.queue.splice(0, this.queue.length, ...this.queue.filter(item => item.delegationId === delegationId))
  }

  /** The request changed: discard the rest of the old reading. */
  clear(): void {
    this.queue.length = 0
  }

  dispose(): void {
    this.queue.length = 0
    this.reading = null

    if (this.timer !== null) {
      clearInterval(this.timer)
      this.timer = null
    }
  }

  private arm(): void {
    this.timer ??= setInterval(() => this.poll(), POLL_MS)
  }

  private poll(): void {
    const now = Date.now()
    const reading = this.reading

    if (reading && (reading.heard ? now - this.lastVoiceAt < COMMENTARY_QUIET_MS : now - reading.since < COMMENTARY_START_MS)) {
      return
    }

    if (reading?.heard && this.utterancePending()) {
      return
    }

    this.reading = null
    if (reading && !reading.heard) {
      this.onAbandoned?.(reading.delegationId, reading.content)
    }
    const next = this.queue[0]

    if (!next) {
      this.dispose()

      return
    }

    // Everything queued for that delegation is one reading.
    const batch = this.queue.filter(item => item.delegationId === next.delegationId)
    this.queue.splice(0, this.queue.length, ...this.queue.filter(item => item.delegationId !== next.delegationId))
    this.say(next.delegationId, batch.map(item => item.content).join(' '))
  }
}
