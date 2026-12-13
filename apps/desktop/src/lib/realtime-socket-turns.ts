// Recent responses remembered as reading out Hermes' text.
const RELAYED_KEPT = 16
// A response we asked for that the server never acknowledges (dropped) must not hold the slot.
const RESPONSE_ACK_MS = 2_500
// After the user stops talking the server answers them first; deferred work waits this long for it.
const USER_TURN_SETTLE_MS = 1_500

/**
 * What a turn we ask the model for is: a `progress` line (a hand-off's restatement too), the
 * `close` of a long answer (restates Hermes' text), or a `nudge` to answer the user now.
 */
export type TurnKind = 'close' | 'nudge' | 'progress'

/** How the turn scheduler reaches the socket. */
export interface ResponseTurnsIO {
  /** Send the vendor events that make the voice say `text`. */
  say: (text: string) => void
  /** Send `response.create`. */
  create: () => void
}

/**
 * Who may speak next on a Realtime socket. The server runs one response at a time (xAI refuses a
 * second), the user's own answer goes first, and the rest (Hermes' sentences, progress lines, a
 * hand-off's restatement) waits its turn here.
 */
export class ResponseTurns {
  /**
   * The one response the server may run at a time: `requested` from the moment we send a forced
   * message or `response.create` until the server acknowledges it (`response.created`), then `active`
   * until that response's own `response.done`.
   */
  private slot: 'active' | 'free' | 'requested' = 'free'
  private activeResponseId = ''
  private ackTimer: number | undefined = undefined
  private readonly speechQueue: Array<{ relayed: boolean; text: string }> = []
  /** The response being asked for reads out text Hermes handed over, and the responses that did. */
  private requestingRelayed = false
  private readonly relayedResponses = new Set<string>()
  /** Sent once the response in progress is done and the user is not talking. */
  private readonly afterResponse: Array<() => void> = []
  /** What the turn waiting in `afterResponse` is. */
  private deferredKind: TurnKind | null = null
  private userSpeaking = false
  /**
   * The user's turn after they stop talking: `awaiting` the server's answer (up to
   * USER_TURN_SETTLE_MS), then `answering` until that answer's response.done. No turn of ours
   * starts until it is `idle` again, so a late response.done of the reply they cut off cannot
   * release deferred work ahead of their answer.
   */
  private userTurn: 'answering' | 'awaiting' | 'idle' = 'idle'
  private answerResponseId = ''
  private settleTimer: number | undefined = undefined
  /** Assistant transcript of the response in progress (did the model speak before handing off?). */
  private responseTranscript = ''
  private readonly io: ResponseTurnsIO

  constructor(io: ResponseTurnsIO) {
    this.io = io
  }

  /** Words the response in progress has said so far. */
  responseWords(): number {
    return this.responseTranscript.split(/\s+/).filter(Boolean).length
  }

  assistantTranscript(delta: string): void {
    this.responseTranscript += delta
  }

  /** Whether response `responseId` (else the one in progress) reads out text Hermes handed over. */
  relayed(responseId?: string): boolean {
    return this.relayedResponses.has(responseId || this.activeResponseId)
  }

  responseCreated(responseId: string): void {
    window.clearTimeout(this.ackTimer)

    if (this.slot === 'requested' && this.requestingRelayed && responseId) {
      this.relayedResponses.add(responseId)

      // Only lookups of recent responses: their transcript arrives while they play.
      for (const old of this.relayedResponses) {
        if (this.relayedResponses.size <= RELAYED_KEPT) {
          break
        }

        this.relayedResponses.delete(old)
      }
    }

    this.slot = 'active'
    this.activeResponseId = responseId
    this.responseTranscript = ''

    if (this.userTurn === 'awaiting') {
      window.clearTimeout(this.settleTimer)
      this.userTurn = 'answering'
      this.answerResponseId = this.activeResponseId
    }
  }

  responseDone(responseId: string): void {
    if (this.userTurn === 'answering' && (!this.answerResponseId || responseId === this.answerResponseId)) {
      this.userTurn = 'idle'
    }

    // Only the response holding the slot frees it: an older response ending late, or one ending while
    // ours is still unacknowledged, must not let a second response start.
    if (this.slot !== 'active' || (responseId && this.activeResponseId && responseId !== this.activeResponseId)) {
      // The user's answer may have just ended while another response holds the slot: pump re-checks.
      this.pump()

      return
    }

    this.releaseSlot()
  }

  userSpeechStarted(): void {
    this.userSpeaking = true
    this.userTurn = 'idle'
    window.clearTimeout(this.settleTimer)
    // The server cut its response; the lines queued behind it go too.
    this.speechQueue.length = 0
  }

  userSpeechStopped(): void {
    this.userSpeaking = false
    // The server's answer to what the user just said comes first; only when none starts in time does
    // our own work run.
    this.userTurn = 'awaiting'
    this.answerResponseId = ''
    window.clearTimeout(this.settleTimer)
    this.settleTimer = window.setTimeout(() => {
      if (this.userTurn === 'awaiting') {
        this.userTurn = 'idle'
        this.pump()
      }
    }, USER_TURN_SETTLE_MS)
  }

  /** The reply's next sentence in the voice. A new one would cut off the one still being spoken,
   *  and a second response is refused while one runs, so each waits for the last. `relayed`: the
   *  text is Hermes' (its answer), not a line of the voice's own (the greeting). */
  speak(text: string, relayed = false): void {
    const trimmed = text.trim()

    if (!trimmed) {
      return
    }

    // Hermes' answer is here: a progress line (or a hand-off's restatement) still waiting would be
    // said after it, as if the task were still running, and restate the answer from its notes. A
    // long answer's close and a nudge to answer the user are not stale: they still run.
    if (relayed && this.deferredKind === 'progress') {
      this.afterResponse.length = 0
      this.deferredKind = null
    }

    if (!this.canStartTurn() || this.speechQueue.length > 0) {
      this.speechQueue.push({ relayed, text: trimmed })

      return
    }

    this.sayLine(trimmed, relayed)
  }

  /** Ask the model for a turn now, or once the slot is free and the user is not talking. `note`
   *  sends the instruction the turn answers: a waiting progress line's goes with its turn, so one
   *  dropped or skipped never reaches the model. */
  requestResponse(kind: TurnKind = 'progress', note: () => void = () => {}): void {
    const create = () => {
      this.reserveSlot(kind === 'close')
      this.io.create()
    }

    if (this.canStartTurn()) {
      note()
      create()

      return
    }

    // A waiting nudge already makes the model speak: a progress line must not take its place.
    if (kind === 'progress' && this.deferredKind === 'nudge') {
      return
    }

    if (kind === 'progress') {
      this.afterResponse.splice(0, this.afterResponse.length, () => {
        note()
        create()
      })
    } else {
      note()
      this.afterResponse.splice(0, this.afterResponse.length, create)
    }

    this.deferredKind = kind
  }

  /** The request was replaced: its sentences, and the close of its long answer, still waiting for
   *  the slot are never said. */
  dropRelayed(): void {
    const kept = this.speechQueue.filter(entry => !entry.relayed)
    this.speechQueue.splice(0, this.speechQueue.length, ...kept)

    if (this.deferredKind === 'close') {
      this.afterResponse.length = 0
      this.deferredKind = null
    }
  }

  dispose(): void {
    window.clearTimeout(this.ackTimer)
    window.clearTimeout(this.settleTimer)
    this.speechQueue.length = 0
  }

  private reserveSlot(relayed = false): void {
    this.requestingRelayed = relayed
    this.slot = 'requested'
    this.activeResponseId = ''
    // The never-acknowledged check reads this response's words, not the last reply's.
    this.responseTranscript = ''
    window.clearTimeout(this.ackTimer)
    this.ackTimer = window.setTimeout(() => {
      if (this.slot === 'requested') {
        this.releaseSlot()
      }
    }, RESPONSE_ACK_MS)
  }

  private releaseSlot(): void {
    window.clearTimeout(this.ackTimer)
    this.slot = 'free'
    this.activeResponseId = ''
    this.pump()
  }

  /** Whether a turn of ours may start now: the slot is free and the user neither talks nor awaits an answer. */
  private canStartTurn(): boolean {
    return this.slot === 'free' && !this.userSpeaking && this.userTurn === 'idle'
  }

  /** Start what waited: queued speech first, then deferred turns (progress lines, a hand-off's restatement). */
  private pump(): void {
    if (!this.canStartTurn()) {
      return
    }

    const queued = this.speechQueue.shift()

    if (queued) {
      this.sayLine(queued.text, queued.relayed)

      return
    }

    this.deferredKind = null

    for (const next of this.afterResponse.splice(0)) {
      next()
    }
  }

  private sayLine(text: string, relayed: boolean): void {
    // Each line runs as one full response (created → done); it holds the slot from now.
    this.reserveSlot(relayed)
    this.io.say(text)
  }
}
