import type { LiveTranscriptFragment } from '@/lib/voice-live'

import type { LiveTranscriptLine } from './transcript-pacer'

import {
  clientTextTurnMessage,
  fenceHermesResult,
  GEMINI_DELEGATION_TOOL,
  type GeminiToolCall,
  toolAckMessage
} from './protocol'

/** Gemini sends the final words of the user's turn AFTER the tool call; this is how long (and how often) we look. */
export const LATE_TRANSCRIPT_WAIT_MS = 1_200
export const LATE_TRANSCRIPT_POLL_MS = 250
export const DELEGATION_CONTEXT_CHARS = 1_000
/** A delivered result the model never voiced within this window is resent once as text. */
export const OUTCOME_SPEECH_GRACE_MS = 6_000

export interface DelegationBridgeIO {
  /** Current socket; false when it is not ready (the bridge retries on `pump`). */
  sendControl(message: string): boolean
  socketGeneration(): number
  /** Socket ready, not paused or muted, and the turn state idle with the player drained. */
  canDeliver(): boolean
  now(): number
  /** Coalesced per turn, oldest first, with stable ids that survive ring eviction. */
  transcripts(): LiveTranscriptLine[]
  /** `callId` is the bridge's unique local id (not Gemini's wire id): hand it back to `accept` and `deliver`. */
  onDelegation(callId: string, context: LiveTranscriptFragment[], request: string): void
  setTimer(fn: () => void, ms: number): number
  clearTimer(id: number): void
}

type AckOutcome = 'failed' | 'running'

/** `waiting` for the late transcript, `submitting` while the owner decides, then the owner's verdict. */
type SubmitState = 'accepted' | 'rejected' | 'submitting' | 'waiting'

/** Chars of one transcript line a delegation took: `before`/`after` are consumed offsets. */
interface ConsumedChange {
  id: number
  before: number
  after: number
}

interface CallRecord {
  /** Id as Gemini sent it; absent calls get an id-less ack and cannot be cancelled by id. */
  wireId: string | undefined
  name: string
  epoch: number
  socketGeneration: number
  submit: SubmitState
  withdrawn: boolean
  /** Ack the socket refused (not ready); `pump` retries it. */
  pendingAck: AckOutcome | null
  pollTimer: null | number
  /** What this call's context consumed, so a failed submit can give it back. */
  taken: ConsumedChange[]
}

interface QueuedResult {
  callId: string
  message: string
}

interface AwaitingOutcome extends QueuedResult {
  graceTimer: null | number
  graceExpired: boolean
}

/** Newest `max` chars of `text`, starting at a word boundary when the cut would land inside a word. */
function tailAtWord(text: string, max: number): string {
  const tail = text.slice(-max)

  if (/\s/.test(text[text.length - max - 1] ?? ' ')) {
    return tail.trimStart() || tail
  }

  const space = tail.search(/\s/)

  return (space < 0 ? tail : tail.slice(space).trimStart()) || tail
}

export class GeminiDelegationBridge {
  /** By local id. */
  private readonly records = new Map<string, CallRecord>()
  /** `generation + wire id` to local id; never pruned within a bridge so a replay on the same socket stays a duplicate. */
  private readonly byWire = new Map<string, string>()
  private readonly queue: QueuedResult[] = []
  private readonly everQueued = new Set<string>()
  /** Transcript line id to chars already handed to a delegation. */
  private readonly consumed = new Map<number, number>()
  private awaiting: AwaitingOutcome | null = null
  private epoch = 0
  private localIds = 0
  private disposed = false
  activeCallId: null | string = null

  constructor(private readonly io: DelegationBridgeIO) {}

  onToolCall(calls: GeminiToolCall[]) {
    if (this.disposed) {
      return
    }

    const generation = this.io.socketGeneration()

    for (const call of calls) {
      const wireKey = call.id ? `${generation}\u0000${call.id}` : null

      if (wireKey && this.byWire.has(wireKey)) {
        continue
      }

      const callId = `gemini-call-${(this.localIds += 1)}`

      const record: CallRecord = {
        epoch: this.epoch,
        name: call.name,
        pendingAck: null,
        pollTimer: null,
        socketGeneration: generation,
        submit: 'waiting',
        taken: [],
        wireId: call.id,
        withdrawn: false
      }

      this.records.set(callId, record)

      if (wireKey) {
        this.byWire.set(wireKey, callId)
      }

      if (call.name !== GEMINI_DELEGATION_TOOL) {
        record.submit = 'rejected'
        this.ack(callId, record, 'failed')

        continue
      }

      const request = typeof call.args.request === 'string' ? call.args.request.trim() : ''

      this.awaitLateTranscript(callId, record, request)
    }
  }

  /** The owner's verdict on a submitted delegation (`false` also covers a throw or a failed submit). */
  accept(callId: string, ok: boolean) {
    const record = this.records.get(callId)

    if (!record || record.submit !== 'submitting') {
      return
    }

    record.submit = ok ? 'accepted' : 'rejected'

    if (!ok) {
      // No Hermes turn exists, so no result may ever be queued under this id.
      this.everQueued.add(callId)
      this.restoreTranscript(record)

      if (this.activeCallId === callId) {
        this.activeCallId = null
      }
    }

    this.ack(callId, record, ok ? 'running' : 'failed')
  }

  /**
   * Gemini cancelled calls by wire id on the CURRENT socket generation (the user barged in). Never
   * answered, and an accepted Hermes turn keeps working: a later `deliver` still speaks.
   */
  withdraw(wireIds: readonly string[]) {
    const generation = this.io.socketGeneration()

    for (const wireId of wireIds) {
      const callId = this.byWire.get(`${generation}\u0000${wireId}`)
      const record = callId ? this.records.get(callId) : undefined

      if (callId && record) {
        this.markWithdrawn(callId, record)
      }
    }
  }

  /** Socket swap: no call id may be answered on the new socket. */
  withdrawAll() {
    this.epoch += 1

    for (const [callId, record] of this.records) {
      this.markWithdrawn(callId, record)
    }
  }

  deliver(callId: string, text: string) {
    const record = this.records.get(callId)

    if (this.disposed || this.everQueued.has(callId) || record?.submit === 'rejected') {
      return
    }

    // A result means Hermes took the turn, whatever order the owner's verdict arrived in.
    if (record?.submit === 'submitting') {
      this.accept(callId, true)
    }

    this.everQueued.add(callId)
    this.queue.push({ callId, message: clientTextTurnMessage(fenceHermesResult(text)) })

    if (this.activeCallId === callId) {
      this.activeCallId = null
    }

    this.pump()
  }

  pump() {
    if (this.disposed) {
      return
    }

    for (const [callId, record] of this.records) {
      this.flushAck(callId, record)
    }

    if (this.awaiting) {
      this.resendIfGraceExpired(this.awaiting)

      return
    }

    // The ack goes out before its own result; an unsent ack must not strand other calls' results.
    const index = this.queue.findIndex(entry => !this.records.get(entry.callId)?.pendingAck)
    const next = this.queue[index]

    if (!next || !this.io.canDeliver() || !this.io.sendControl(next.message)) {
      return
    }

    this.queue.splice(index, 1)
    this.records.delete(next.callId)
    this.armOutcomeGrace(next)
  }

  /** Model audio or an output transcript after a delivery: the result was voiced, so the resend is off. */
  noteModelOutput() {
    if (!this.awaiting) {
      return
    }

    this.clearAwaiting()
  }

  dispose() {
    this.disposed = true
    this.epoch += 1

    for (const record of this.records.values()) {
      this.clearPoll(record)
    }

    this.records.clear()
    this.byWire.clear()
    this.consumed.clear()
    this.queue.length = 0
    this.clearAwaiting()
    this.activeCallId = null
  }

  private awaitLateTranscript(callId: string, record: CallRecord, request: string) {
    const startedAt = this.io.now()
    let previous = this.newestUserSignature()

    const poll = () => {
      record.pollTimer = null

      if (this.disposed || record.epoch !== this.epoch) {
        return
      }

      const current = this.newestUserSignature()
      const elapsed = this.io.now() - startedAt

      if (current === previous || elapsed >= LATE_TRANSCRIPT_WAIT_MS) {
        this.submit(callId, record, request)

        return
      }

      previous = current

      record.pollTimer = this.io.setTimer(poll, Math.min(LATE_TRANSCRIPT_POLL_MS, LATE_TRANSCRIPT_WAIT_MS - elapsed))
    }

    record.pollTimer = this.io.setTimer(poll, LATE_TRANSCRIPT_POLL_MS)
  }

  private submit(callId: string, record: CallRecord, request: string) {
    record.submit = 'submitting'
    this.activeCallId = callId

    try {
      this.io.onDelegation(callId, this.takeContext(record), request)
    } catch {
      // The owner could not even start the turn: same as a refusal, so the user's words are not lost.
      this.accept(callId, false)
    }
  }

  /** Identity of the newest user line: a new line or more words on it both change it. */
  private newestUserSignature(): string {
    const lines = this.io.transcripts()

    for (let index = lines.length - 1; index >= 0; index -= 1) {
      const line = lines[index]

      if (line?.speaker === 'user') {
        return `${line.id}\u0000${line.text}`
      }
    }

    return ''
  }

  /**
   * Newest unconsumed text within the char budget, oldest first, as WHOLE fragments (a line's unconsumed
   * remainder counts as one). Only when the newest fragment alone exceeds the budget is it cut: to its
   * tail, at a word boundary. Everything visible is marked consumed either way, so an older line that
   * did not fit is not replayed into the next delegation.
   */
  private takeContext(record: CallRecord): LiveTranscriptFragment[] {
    const lines = this.io.transcripts()
    const oldest = lines[0]?.id ?? 0

    for (const id of this.consumed.keys()) {
      if (id < oldest) {
        this.consumed.delete(id)
      }
    }

    const context: LiveTranscriptFragment[] = []
    let budget = DELEGATION_CONTEXT_CHARS
    let full = false

    for (let index = lines.length - 1; index >= 0; index -= 1) {
      const line = lines[index]!
      const offset = this.consumed.get(line.id) ?? 0

      record.taken.push({ after: line.text.length, before: offset, id: line.id })

      const text = line.text.slice(offset)

      if (full || !text) {
        continue
      }

      if (text.length > budget) {
        if (context.length === 0) {
          context.unshift({
            endMs: line.endMs,
            speaker: line.speaker,
            startMs: line.startMs,
            text: tailAtWord(text, budget)
          })
        }

        full = true

        continue
      }

      context.unshift({ endMs: line.endMs, speaker: line.speaker, startMs: line.startMs, text })
      budget -= text.length
    }

    record.taken = record.taken.filter(change => change.before !== change.after)

    for (const change of record.taken) {
      this.consumed.set(change.id, change.after)
    }

    return context
  }

  /** Give a failed submit's text back, except where a later delegation already moved past it. */
  private restoreTranscript(record: CallRecord) {
    for (const { after, before, id } of record.taken) {
      if (this.consumed.get(id) !== after) {
        continue
      }

      if (before === 0) {
        this.consumed.delete(id)
      } else {
        this.consumed.set(id, before)
      }
    }

    record.taken = []
  }

  private ack(callId: string, record: CallRecord, outcome: AckOutcome) {
    record.pendingAck = outcome
    this.flushAck(callId, record)
  }

  /** A failed answer ends the call; a running one keeps its record until the result is sent. */
  private flushAck(callId: string, record: CallRecord) {
    const outcome = record.pendingAck

    if (!outcome) {
      return
    }

    const stale = record.withdrawn || record.socketGeneration !== this.io.socketGeneration()

    if (!stale && !this.io.sendControl(toolAckMessage({ id: record.wireId, name: record.name }, outcome))) {
      return
    }

    record.pendingAck = null

    if (outcome === 'failed') {
      this.clearPoll(record)
      this.records.delete(callId)
    }
  }

  private markWithdrawn(callId: string, record: CallRecord) {
    record.withdrawn = true
    record.pendingAck = null

    // Still waiting for the late transcript (or already refused) means Hermes has no turn, so there is no result to keep for.
    if (record.pollTimer !== null || record.submit === 'rejected') {
      this.clearPoll(record)
      this.records.delete(callId)
    }
  }

  private clearPoll(record: CallRecord) {
    if (record.pollTimer !== null) {
      this.io.clearTimer(record.pollTimer)
      record.pollTimer = null
    }
  }

  private armOutcomeGrace(sent: QueuedResult) {
    const awaiting: AwaitingOutcome = { ...sent, graceExpired: false, graceTimer: null }

    awaiting.graceTimer = this.io.setTimer(() => {
      awaiting.graceTimer = null
      awaiting.graceExpired = true
      this.resendIfGraceExpired(awaiting)
    }, OUTCOME_SPEECH_GRACE_MS)

    this.awaiting = awaiting
  }

  /** Resends once, and only while idle: speaking over a live model turn would just queue behind it. */
  private resendIfGraceExpired(awaiting: AwaitingOutcome) {
    if (this.disposed || this.awaiting !== awaiting || !awaiting.graceExpired) {
      return
    }

    if (!this.io.canDeliver() || !this.io.sendControl(awaiting.message)) {
      return
    }

    this.awaiting = null
  }

  private clearAwaiting() {
    if (this.awaiting?.graceTimer != null) {
      this.io.clearTimer(this.awaiting.graceTimer)
    }

    this.awaiting = null
  }
}
