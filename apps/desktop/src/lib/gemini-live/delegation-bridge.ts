import type { LiveTranscriptFragment } from '@/lib/voice-live'

import {
  clientTextTurnMessage,
  fenceHermesResult,
  GEMINI_DELEGATION_TOOL,
  type GeminiToolCall,
  toolAckMessage
} from './protocol'
import type { LiveTranscriptLine } from './transcript-pacer'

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

/** Half-open char range `[start, end)` of one transcript line. */
type Span = readonly [start: number, end: number]

/** Chars of one transcript line a delegation reserved. */
interface ConsumedChange {
  id: number
  spans: Span[]
}

/** The parts of `[0, length)` not covered by the sorted, disjoint `covered` spans. */
function gapsOf(length: number, covered: readonly Span[]): Span[] {
  const gaps: Span[] = []
  let cursor = 0

  for (const [start, end] of covered) {
    if (start > cursor) {
      gaps.push([cursor, Math.min(start, length)])
    }

    cursor = Math.max(cursor, end)
  }

  if (cursor < length) {
    gaps.push([cursor, length])
  }

  return gaps.filter(([start, end]) => end > start)
}

function addSpan(covered: readonly Span[], [start, end]: Span): Span[] {
  const merged: Span[] = []
  let next: Span = [start, end]

  for (const span of [...covered].sort((a, b) => a[0] - b[0])) {
    if (span[1] < next[0] || span[0] > next[1]) {
      merged.push(span)
    } else {
      next = [Math.min(span[0], next[0]), Math.max(span[1], next[1])]
    }
  }

  merged.push(next)

  return merged.sort((a, b) => a[0] - b[0])
}

function removeSpan(covered: readonly Span[], [start, end]: Span): Span[] {
  return covered.flatMap((span): Span[] => {
    if (span[1] <= start || span[0] >= end) {
      return [span]
    }

    return [
      ...(span[0] < start ? [[span[0], start] as Span] : []),
      ...(span[1] > end ? [[end, span[1]] as Span] : [])
    ]
  })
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
  /** What this call's context reserved, so a call that never ran can give it back. */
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
  /**
   * Transcript line id to the char spans reserved by a delegation. Spans, not one offset: when an earlier
   * overlapping delegation fails, only ITS slice is freed, so the next one still gets it.
   */
  private readonly consumed = new Map<number, Span[]>()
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

    if (!ok) {
      this.refuse(callId, record)

      return
    }

    record.submit = 'accepted'
    this.ack(callId, record, 'running')
  }

  /**
   * Re-reads the transcript context at the moment the owner's serialized submit actually starts (the
   * context handed to `onDelegation` was read at hand-over, possibly many seconds earlier while a prior
   * submit held the queue). Gives back that earlier reservation first, so the new read sees the words
   * spoken since. Empty for a call that is not awaiting its verdict.
   */
  beginSubmit(callId: string): LiveTranscriptFragment[] {
    const record = this.records.get(callId)

    if (!record || record.submit !== 'submitting') {
      return []
    }

    this.restoreTranscript(record)

    return this.takeContext(record)
  }

  /**
   * The owner dropped a handed-over call without submitting a turn (superseded or ended while queued).
   * Terminal: never `running`, its text goes back to the next delegation, and it is failed-acked only
   * when its wire id is still answerable.
   */
  skip(callId: string) {
    const record = this.records.get(callId)

    if (record?.submit === 'submitting') {
      this.refuse(callId, record)
    }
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

    // Only a call the owner accepted has a Hermes turn; a result never promotes one to `running`.
    if (this.disposed || this.everQueued.has(callId) || record?.submit !== 'accepted') {
      return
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

    if (!next || !this.io.canDeliver() || !this.send(next.message)) {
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

  private refuse(callId: string, record: CallRecord) {
    record.submit = 'rejected'
    // No Hermes turn exists, so no result may ever be queued under this id.
    this.everQueued.add(callId)
    this.restoreTranscript(record)

    if (this.activeCallId === callId) {
      this.activeCallId = null
    }

    this.ack(callId, record, 'failed')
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
    if (record.withdrawn || record.socketGeneration !== this.io.socketGeneration()) {
      // Never handed to the owner: no turn, no ack for a wire id that is gone.
      this.records.delete(callId)

      return
    }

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
   * Newest unreserved text within the char budget, oldest first, as WHOLE fragments (each unreserved span
   * of a line counts as one). Only when the newest fragment alone exceeds the budget is it cut: to its
   * tail, at a word boundary. Everything visible is reserved either way, so an older line that did not
   * fit is not replayed into the next delegation; the reservation is released if the call never runs.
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
      const spans = gapsOf(line.text.length, this.consumed.get(line.id) ?? [])

      if (spans.length) {
        record.taken.push({ id: line.id, spans })
        this.consumed.set(line.id, spans.reduce(addSpan, this.consumed.get(line.id) ?? []))
      }

      for (let at = spans.length - 1; at >= 0 && !full; at -= 1) {
        const text = line.text.slice(spans[at]![0], spans[at]![1])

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
        } else {
          context.unshift({ endMs: line.endMs, speaker: line.speaker, startMs: line.startMs, text })
          budget -= text.length
        }
      }
    }

    return context
  }

  /** Free exactly what this call reserved; a later overlapping delegation keeps its own slice. */
  private restoreTranscript(record: CallRecord) {
    for (const { id, spans } of record.taken) {
      const left = spans.reduce(removeSpan, this.consumed.get(id) ?? [])

      if (left.length) {
        this.consumed.set(id, left)
      } else {
        this.consumed.delete(id)
      }
    }

    record.taken = []
  }

  /** A throwing socket send is an unsent message (retried on `pump`), never an error for the owner's queue. */
  private send(message: string): boolean {
    try {
      return this.io.sendControl(message)
    } catch {
      return false
    }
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

    if (!stale && !this.send(toolAckMessage({ id: record.wireId, name: record.name }, outcome))) {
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

    if (!this.io.canDeliver() || !this.send(awaiting.message)) {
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
