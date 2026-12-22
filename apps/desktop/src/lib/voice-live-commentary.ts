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
  content: string
  delegationId: null | string
  id: number
}

/** A reading: the hand-offs (`say` ids) it holds, what they say joined, and its progress. */
interface Reading {
  content: string
  delegationId: null | string
  heard: boolean
  ids: number[]
  since: number
}

export class LiveCommentaryQueue {
  private readonly queue: Queued[] = []
  /** The reading in flight. */
  private reading: null | Reading = null
  private lastVoiceAt = 0
  private nextId = 0
  private timer: null | ReturnType<typeof setInterval> = null

  constructor(
    private readonly send: (delegationId: null | string, content: string) => void,
    private readonly utterancePending: () => boolean,
    /** A reading the voice never started: its hand-offs timed out unheard. */
    private readonly onAbandoned?: (ids: number[], delegationId: null | string, content: string) => void,
    /** The voice started a reading: its hand-offs are heard (what is queued behind it is not). */
    private readonly onStarted?: (ids: number[]) => void
  ) {}

  /** Hand `content` to the voice now, or once it has finished the reading it is voicing. Returns
   *  the hand-off's id, which `onStarted` / `onAbandoned` report it by. */
  say(delegationId: null | string, content: string): number {
    this.nextId += 1
    const id = this.nextId

    if (this.reading?.heard) {
      this.queue.push({ content, delegationId, id })
      this.arm()
    } else {
      this.start(delegationId, content, [id])
    }

    return id
  }

  /** The voice is producing output (a transcript delta, or audio on its track). */
  voiceHeard(now = Date.now()): void {
    this.lastVoiceAt = now

    if (this.reading && !this.reading.heard) {
      this.reading.heard = true
      this.onStarted?.(this.reading.ids)
    }
  }

  /** A newer delegation took over: what is queued for any other one is never said. */
  keepOnly(delegationId: string): void {
    this.queue.splice(0, this.queue.length, ...this.queue.filter(item => item.delegationId === delegationId))
  }

  /** These hand-offs are not said (a stopped reply's): what is queued for any other stays. */
  drop(ids: readonly number[]): void {
    this.queue.splice(0, this.queue.length, ...this.queue.filter(item => !ids.includes(item.id)))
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

  /** Send now: content sent before the voice starts the reading in flight joins it. */
  private start(delegationId: null | string, content: string, ids: number[]): void {
    this.send(delegationId, content)

    if (this.reading && this.reading.delegationId === delegationId) {
      this.reading.content = `${this.reading.content} ${content}`
      this.reading.ids.push(...ids)
    } else {
      this.reading = { content, delegationId, heard: false, ids, since: Date.now() }
    }

    this.arm()
  }

  private arm(): void {
    this.timer ??= setInterval(() => this.poll(), POLL_MS)
  }

  private poll(): void {
    const now = Date.now()
    const reading = this.reading

    if (
      reading &&
      (reading.heard ? now - this.lastVoiceAt < COMMENTARY_QUIET_MS : now - reading.since < COMMENTARY_START_MS)
    ) {
      return
    }

    if (reading?.heard && this.utterancePending()) {
      return
    }

    this.reading = null

    if (reading && !reading.heard) {
      this.onAbandoned?.(reading.ids, reading.delegationId, reading.content)
    }

    const next = this.queue[0]

    if (!next) {
      this.dispose()

      return
    }

    // Everything queued for that delegation is one reading.
    const batch = this.queue.filter(item => item.delegationId === next.delegationId)
    this.queue.splice(0, this.queue.length, ...this.queue.filter(item => item.delegationId !== next.delegationId))
    this.start(
      next.delegationId,
      batch.map(item => item.content).join(' '),
      batch.map(item => item.id)
    )
  }
}
