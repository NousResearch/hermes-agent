// Recent responses remembered as reading out Hermes' text.
const RELAYED_KEPT = 16
// A response we asked for that the server never acknowledges (dropped) must not hold the slot.
const RESPONSE_ACK_MS = 2_500
// After the user stops talking the server answers them first; deferred work waits this long for it.
const USER_TURN_SETTLE_MS = 1_500
// Above this, spoken text is split into sentence-sized chunks: the vendor's realtime TTS can lag
// real time on long texts (audio arrives slower than playback consumes), and one response per
// sentence keeps each short enough to complete, with any stall landing between sentences.
const SPEECH_CHUNK_MAX_CHARS = 80

/** Split text for speech into chunks of at most ~`SPEECH_CHUNK_MAX_CHARS` chars, at sentence ends. */
function splitForSpeech(text: string): string[] {
  if (text.length <= SPEECH_CHUNK_MAX_CHARS) {
    return [text]
  }

  const parts = text.split(/(?<=[。！？!?；;\n])/u).filter(part => part.trim().length > 0)
  const chunks: string[] = []
  let buffer = ''

  for (const part of parts) {
    if (buffer.length > 0 && buffer.length + part.length > SPEECH_CHUNK_MAX_CHARS) {
      chunks.push(buffer)
      buffer = part
    } else {
      buffer += part
    }
  }

  if (buffer.length > 0) {
    chunks.push(buffer)
  }

  return chunks
}

/**
 * What a turn we ask the model for is: a `progress` line (a hand-off's restatement too), the
 * `close` of a long answer (restates Hermes' text), or a `nudge` to answer the user now.
 */
export type TurnKind = 'close' | 'nudge' | 'progress'

/** A turn waiting for the slot: `run` sends its instruction and asks for its response together. */
interface DeferredTurn {
  kind: TurnKind
  run: () => void
}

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
  /** Turns started one at a time, in order, once the slot is free and the user is not talking. */
  private readonly deferred: DeferredTurn[] = []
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
    if (relayed) {
      this.dropDeferred('progress')
    }

    const chunks = splitForSpeech(trimmed)

    if (chunks.length > 1) {
      // One response per sentence, each holding the slot in turn: a long text synthesised as one
      // response can outpace the vendor's real-time TTS and never finish; short ones complete.
      for (const chunk of chunks) {
        this.speechQueue.push({ relayed, text: chunk })
      }

      this.pump()

      return
    }

    if (!this.canStartTurn() || this.speechQueue.length > 0) {
      this.speechQueue.push({ relayed, text: trimmed })

      return
    }

    this.sayLine(trimmed, relayed)
  }

  /** Ask the model for a turn now, or once the slot is free and the user is not talking. `note`
   *  sends the instruction the turn answers, always right before its own response: a waiting
   *  turn's instruction never pairs with another turn's response, and one dropped or skipped
   *  never reaches the model. Waiting turns run one at a time, in the order asked. */
  requestResponse(kind: TurnKind = 'progress', note: () => void = () => {}): void {
    const run = () => {
      note()
      this.reserveSlot(kind === 'close')
      this.io.create()
    }

    if (this.canStartTurn()) {
      run()

      return
    }

    // A waiting nudge or close already makes the model speak: a progress line must not add a turn.
    if (kind === 'progress' && this.deferred.some(turn => turn.kind !== 'progress')) {
      return
    }

    // A second "respond now" while one already waits answers the same utterance: one reply, not two.
    if (kind === 'nudge' && this.deferred.some(turn => turn.kind === 'nudge')) {
      return
    }

    // Only the newest progress line waits; a turn that answers the user or closes an answer makes it stale.
    this.dropDeferred('progress')
    this.deferred.push({ kind, run })
  }

  /** The request was replaced: its sentences, and the close of its long answer, still waiting for
   *  the slot are never said. */
  dropRelayed(): void {
    const kept = this.speechQueue.filter(entry => !entry.relayed)
    this.speechQueue.splice(0, this.speechQueue.length, ...kept)

    this.dropDeferred('close')
  }

  dispose(): void {
    window.clearTimeout(this.ackTimer)
    window.clearTimeout(this.settleTimer)
    this.speechQueue.length = 0
    this.deferred.length = 0
  }

  private dropDeferred(kind: TurnKind): void {
    const kept = this.deferred.filter(turn => turn.kind !== kind)
    this.deferred.splice(0, this.deferred.length, ...kept)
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

  /** Start what waited: queued speech first, then the oldest deferred turn. Each holds the slot,
   *  so the next one starts when its response is done. */
  private pump(): void {
    if (!this.canStartTurn()) {
      return
    }

    const queued = this.speechQueue.shift()

    if (queued) {
      this.sayLine(queued.text, queued.relayed)

      return
    }

    this.deferred.shift()?.run()
  }

  private sayLine(text: string, relayed: boolean): void {
    // Each line runs as one full response (created → done); it holds the slot from now.
    this.reserveSlot(relayed)
    this.io.say(text)
  }
}
