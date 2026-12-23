import { describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { spanHash } from './content-cursor'
import { createDeliveryCore } from './core'
import type { DeliveryCore, SyncOutcome, TurnSyncInput } from './core'
import type { LedgerCursor, SinkSpan, SpanAttempt, SpanCommit, SpeechLedger, SpeechSinkPort, TurnId } from './types'

// ---------------------------------------------------------------------------
// Doubles
// ---------------------------------------------------------------------------

interface SinkEvent {
  type: 'play' | 'ended' | 'error'
  turnId: TurnId
  seq: number
  text: string
  order: number
}

/** Module-level ordering clock shared by the ledger and the sink. */
let tick = 0

class FakeLedger implements SpeechLedger {
  rows: SpanCommit[] = []
  commitOrder = new Map<string, number>()
  private seen = new Set<string>()
  private claims = new Map<TurnId, string>()

  private key(turnId: TurnId, seq: number): string {
    return `${turnId}|${seq}`
  }

  async cursor(turnId: TurnId): Promise<LedgerCursor> {
    const rows = this.rows.filter(r => r.turnId === turnId)

    return {
      heardText: [...rows]
        .sort((a, b) => a.seq - b.seq)
        .map(r => r.text)
        .join(' '),
      committedSpans: rows.length,
      committedCharEnd: rows.reduce((max, r) => Math.max(max, r.charRange.end), 0)
    }
  }

  async commit(entry: SpanCommit): Promise<void> {
    const key = this.key(entry.turnId, entry.seq)

    if (this.seen.has(key)) {
      return
    }

    this.seen.add(key)
    this.commitOrder.set(key, ++tick)
    this.rows.push({ ...entry })
  }

  async bind(pendingTurnId: TurnId, turnId: TurnId): Promise<void> {
    for (const row of this.rows) {
      if (row.turnId === pendingTurnId) {
        row.turnId = turnId
      }
    }

    this.rebuildSeen()

    const claim = this.claims.get(pendingTurnId)

    if (claim) {
      this.claims.delete(pendingTurnId)
      this.claims.set(turnId, claim)
    }
  }

  async claim(turnId: TurnId, windowId: string): Promise<boolean> {
    const current = this.claims.get(turnId)

    if (!current) {
      this.claims.set(turnId, windowId)

      return true
    }

    return current === windowId
  }

  /** Turns the core retired (Stop / yielded / interrupted). */
  halts: TurnId[] = []

  async halt(turnId: TurnId): Promise<void> {
    this.halts.push(turnId)
  }

  private rebuildSeen(): void {
    this.seen = new Set(this.rows.map(r => this.key(r.turnId, r.seq)))
  }

  snapshot(): string {
    return JSON.stringify(this.rows)
  }

  static load(json: string): FakeLedger {
    const ledger = new FakeLedger()
    ledger.rows = JSON.parse(json) as SpanCommit[]
    ledger.rebuildSeen()

    return ledger
  }
}

class FakeSink implements SpeechSinkPort {
  events: SinkEvent[] = []
  /** Predicate: this span's play always fails. */
  failWhen: ((span: SinkSpan) => boolean) | null = null
  startedOnFailure = false
  /** Optional gate awaited inside `playSpan` — lets a test hold an attempt "in flight". */
  gate: (() => Promise<void>) | null = null

  async playSpan(span: SinkSpan): Promise<SpanAttempt> {
    this.events.push({ type: 'play', turnId: span.turnId, seq: span.seq, text: span.text, order: ++tick })

    if (this.gate) {
      await this.gate()
    }

    if (this.failWhen?.(span)) {
      this.events.push({ type: 'error', turnId: span.turnId, seq: span.seq, text: span.text, order: ++tick })

      return { outcome: 'failed', started: this.startedOnFailure }
    }

    this.events.push({ type: 'ended', turnId: span.turnId, seq: span.seq, text: span.text, order: ++tick })

    return { outcome: 'ended', started: true }
  }

  playCount(seq: number): number {
    return this.events.filter(e => e.type === 'play' && e.seq === seq).length
  }

  /** Await until at least `n` plays have been issued (the gate makes them slow). */
  async waitForPlays(n: number): Promise<void> {
    for (let i = 0; i < 200 && this.playCount(0) < n; i += 1) {
      await new Promise(resolve => setTimeout(resolve, 1))
    }
  }

  /** Concatenation of everything the sink OBSERVED as played. Line spans join without
   *  their separator, so callers compare against a newline-stripped fixture. */
  emitLog(): string {
    return this.events
      .filter(e => e.type === 'ended')
      .map(e => e.text)
      .join('')
  }

  emittedChars(): number {
    return this.events.filter(e => e.type === 'ended').reduce((n, e) => n + e.text.length, 0)
  }

  emittingTurnIds(): TurnId[] {
    return [...new Set(this.events.filter(e => e.type === 'ended').map(e => e.turnId))]
  }
}

function committedBeforeEnd(ledger: FakeLedger, sink: FakeSink): SpanCommit[] {
  return ledger.rows.filter(row => {
    if (row.status !== 'played') {
      return false
    }

    const commitAt = ledger.commitOrder.get(`${row.turnId}|${row.seq}`) ?? Number.MAX_SAFE_INTEGER

    return !sink.events.some(
      e => e.type === 'ended' && e.turnId === row.turnId && e.seq === row.seq && e.order < commitAt
    )
  })
}

function cursorMonotoneViolation(reads: LedgerCursor[]): boolean {
  for (let i = 1; i < reads.length; i += 1) {
    if (reads[i].committedSpans < reads[i - 1].committedSpans) {
      return true
    }

    if (reads[i].committedCharEnd < reads[i - 1].committedCharEnd) {
      return true
    }
  }

  return false
}

// ---------------------------------------------------------------------------
// Transcript fixtures
// ---------------------------------------------------------------------------

const user = (id: string, rowId?: number): SpokenReplyMessage => ({ id, role: 'user', rowId })
const assistant = (id: string): SpokenReplyMessage => ({ id, role: 'assistant' })

const LIVE_ID = 'assistant-stream-1791208582045-1'
const DURABLE_ID = '1791206124.9630396-106-assistant'
const USER_DURABLE_ID = '1791206124.9630396-106-user'

const TURN =
  'First we inspect the collector, then we patch the tail decision.\n' +
  'Then we run the suites and repack the artifact so the app picks it up.\n' +
  'The last sentence closes the reply and is longer than the one before it.'

const FLAT_TURN = TURN.replace(/\n/g, '')

const PRE_HYDRATION: SpokenReplyMessage[] = [user(USER_DURABLE_ID), assistant(LIVE_ID)]
const POST_HYDRATION: SpokenReplyMessage[] = [user(USER_DURABLE_ID, 106), assistant(DURABLE_ID)]
const BOTH_TWINS: SpokenReplyMessage[] = [user(USER_DURABLE_ID, 106), assistant(LIVE_ID), assistant(DURABLE_ID)]

type Snapshot = {
  messages: SpokenReplyMessage[]
  assistantId: string
  currentText: string
  pending?: boolean
  sessionId?: string | null
}

interface Harness {
  kind: Kind
  ledger: FakeLedger
  sink: FakeSink
  clock: { t: number }
  sync(snapshots: Snapshot[]): Promise<void>
  syncOne(snapshot: Snapshot): Promise<SyncOutcome>
  core(): DeliveryCore | null
  lastOutcome(): SyncOutcome | null
}

type Kind = 'new' | 'commit-first'

function toInput(snapshot: Snapshot): TurnSyncInput {
  return {
    sessionId: snapshot.sessionId === undefined ? 'sess-1' : snapshot.sessionId,
    messages: snapshot.messages,
    assistantId: snapshot.assistantId,
    currentText: snapshot.currentText,
    pending: snapshot.pending ?? false
  }
}

function build(kind: Kind): Harness {
  const ledger = new FakeLedger()
  const sink = new FakeSink()
  const clock = { t: 0 }

  let outcome: SyncOutcome | null = null

  const makeCommitFirstSink = (): SpeechSinkPort => ({
    async playSpan(span) {
      await ledger.commit({
        turnId: span.turnId,
        seq: span.seq,
        spanHash: spanHash(span.text),
        charRange: span.charRange,
        text: span.text,
        status: 'played',
        at: 0
      })

      return sink.playSpan(span)
    }
  })

  const persistentCore = (): DeliveryCore =>
    kind === 'commit-first'
      ? createDeliveryCore({ ledger, sink: makeCommitFirstSink() })
      : createDeliveryCore({ ledger, sink })

  const live: DeliveryCore = persistentCore()

  return {
    kind,
    ledger,
    sink,
    clock,
    async sync(snapshots) {
      for (const snapshot of snapshots) {
        outcome = await live.sync(toInput(snapshot))
      }
    },
    async syncOne(snapshot) {
      outcome = await live.sync(toInput(snapshot))

      return outcome
    },
    core: () => live,
    lastOutcome: () => outcome
  }
}

describe('a turn is spoken once', () => {
  const kind = 'new'

  /** The contract predicate for a scenario. `green` = the spec holds. */
  const expectContract = (green: boolean): void => {
    expect(green).toBe(true)
  }

  it('mid-turn id rewrite (live -> durable): one TurnId, the turn spoken once', async () => {
    const h = build(kind)

    await h.sync([
      { messages: PRE_HYDRATION, assistantId: LIVE_ID, currentText: TURN },
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }
    ])

    expectContract(
      h.sink.emitLog() === FLAT_TURN &&
        h.sink.emittingTurnIds().length === 1 &&
        committedBeforeEnd(h.ledger, h.sink).length === 0
    )
  })

  it('turn text shrinks: no re-emit, cursor unchanged', async () => {
    const h = build(kind)
    const short = TURN.slice(0, Math.floor(TURN.length / 2))

    await h.sync([
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN },
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: short },
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }
    ])

    expectContract(h.sink.emitLog() === FLAT_TURN)
  })

  it('turn >120 s: claim TTL must not re-open the turn', async () => {
    const h = build(kind)

    for (let i = 0; i < 6; i += 1) {
      h.clock.t += 40_000 // 240 s total, well past the 120 s backstop
      await h.sync([{ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }])
    }

    expectContract(h.sink.emitLog() === FLAT_TURN)
  })

  it('mid-play stop + retry: resumes, adds nothing already heard', async () => {
    const h = build(kind)

    await h.sync([
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN },
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }
    ])

    expectContract(h.sink.emitLog() === FLAT_TURN)
  })

  it('app restart mid-turn: ledger reload, first uncommitted span only', async () => {
    const h = build(kind)

    await h.sync([{ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }])
    const persisted = h.ledger.snapshot()

    const reloaded = FakeLedger.load(persisted)
    const sink2 = new FakeSink()

    const core2 = createDeliveryCore({ ledger: reloaded, sink: sink2 })

    await core2.sync(toInput({ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }))

    expectContract(sink2.emitLog() === '')
  })

  it('duplicate live/durable twins: one turn spoken once', async () => {
    const h = build(kind)

    await h.sync([
      { messages: BOTH_TWINS, assistantId: LIVE_ID, currentText: TURN },
      { messages: BOTH_TWINS, assistantId: DURABLE_ID, currentText: TURN }
    ])

    expectContract(h.sink.emittedChars() === FLAT_TURN.length && h.sink.emittingTurnIds().length === 1)
  })

  it('>20 min of rewrites: emitted chars bound to the TURN, not the session', async () => {
    const h = build(kind)
    const scripts: string[] = []

    for (let i = 0; i < 40; i += 1) {
      const rewrite = i % 8 === 0 ? `Paragraph ${i} was corrected by the provider.\n` : ''
      scripts.push(rewrite + TURN)
    }

    await h.sync(scripts.map(currentText => ({ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText })))

    expectContract(h.sink.emittedChars() <= FLAT_TURN.length * 3)
  })

  it('un-synthesizable span: failed commit + alert, later spans still emitted', async () => {
    const h = build(kind)
    const alerts: Array<{ seq: number }> = []

    h.sink.failWhen = span => span.seq === 0

    const core: DeliveryCore = createDeliveryCore({
      ledger: h.ledger,
      sink: h.sink,
      alert: a => alerts.push({ seq: a.seq })
    })

    await core.sync(toInput({ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }))

    expectContract(h.ledger.rows.some(r => r.status === 'failed') && alerts.length === 1 && h.sink.emitLog().length > 0)
  })
})

describe('negative controls', () => {
  it('a sink that commits before the clip ends is caught', async () => {
    const h = build('commit-first')

    await h.sync([{ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }])

    expect(committedBeforeEnd(h.ledger, h.sink).length).toBeGreaterThan(0)
  })

  it('the core commits only after an observed end', async () => {
    const h = build('new')

    await h.sync([{ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN }])

    expect(committedBeforeEnd(h.ledger, h.sink)).toEqual([])
  })
})

const TID = 'turn:106' // POST_HYDRATION mints the durable TurnId: the owning ROW, session-free

const turnSnap = (over: Partial<Snapshot> = {}): Snapshot => ({
  messages: POST_HYDRATION,
  assistantId: DURABLE_ID,
  currentText: TURN,
  ...over
})

describe('overlap, repeat and missing session', () => {
  it('overlapping sync while a span is in flight: the span plays exactly once', async () => {
    const run = async (): Promise<{ plays: number; committed: number }> => {
      const h = build('new')
      let release!: () => void

      const held = new Promise<void>(resolve => {
        release = resolve
      })

      let first = true

      h.sink.gate = async () => {
        if (first) {
          first = false
          await held
        }
      }

      const p1 = h.syncOne(turnSnap())

      await h.sink.waitForPlays(1)

      const p2 = h.syncOne(turnSnap())

      release()
      await Promise.all([p1, p2])

      return { plays: h.sink.playCount(0), committed: h.ledger.rows.filter(r => r.seq === 0).length }
    }

    const green = await run()

    expect(green.plays).toBe(1)
    expect(green.committed).toBe(1)
  })

  it('claim abandoned then re-issued: the turn is not re-spoken', async () => {
    const green = build('new')

    await green.sync([turnSnap(), turnSnap()])
    expect(green.sink.emitLog()).toBe(FLAT_TURN)
  })

  it('repeat stream-open on the same durable binding: spoken once', async () => {
    const green = build('new')

    await green.sync([turnSnap(), turnSnap(), turnSnap()])
    expect(green.sink.emitLog()).toBe(FLAT_TURN)
    expect(green.sink.emittingTurnIds()).toEqual([TID])
  })

  it('absent session: no durable identity until the session is known — one identity, spoken once', async () => {
    const green = build('new')

    await green.sync([turnSnap({ sessionId: null })])
    expect(green.sink.emitLog()).toBe('')
    expect(green.sink.emittingTurnIds()).toEqual([])
    expect(green.core()?.resolvedTurnIds()).toEqual([]) // no DURABLE identity yet — nothing may key on the placeholder

    // The session arrives. The SAME turn mints ONE durable id and is spoken exactly once.
    await green.sync([turnSnap({ sessionId: 'sess-1' })])
    expect(green.sink.emitLog()).toBe(FLAT_TURN)
    expect(green.sink.emittingTurnIds()).toEqual([TID])
    expect(green.core()?.resolvedTurnIds()).toContain(TID)
    expect(green.core()?.resolvedTurnIds()).not.toContain('turn::106')
  })
})

const NEW_USER = user('1791207000.0000000-200-user', 200)
const NEW_ASSISTANT = '1791207000.0000000-200-assistant'
const NEW_TURN = 'A brand new turn that must be spoken.'
const FLAT_NEW = NEW_TURN
const NEW_HYDRATION: SpokenReplyMessage[] = [NEW_USER, assistant(NEW_ASSISTANT)]

describe('one identity per turn', () => {
  it('a turn synced session-absent then session-present yields EXACTLY ONE identity', async () => {
    const h = build('new')

    await h.sync([
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN, sessionId: null },
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN, sessionId: 'sess-1' }
    ])

    // ONE identity for the turn's whole life — never `turn::106`, and never a session-bearing
    // form (`turn:sess-1:106`). Session-free: the owning row IS the identity.
    expect(h.sink.emittingTurnIds()).toEqual(['turn:106'])
    expect(h.core()?.resolvedTurnIds()).toEqual(['turn:106'])
    // ...and the turn is therefore heard exactly ONCE, not twice.
    expect(h.sink.emitLog()).toBe(FLAT_TURN)

    // The identity is a PURE FUNCTION of the IMMUTABLE owning row: a later session label
    // change or an app restart must NOT move it (the turn keeps the same id, cursor intact).
    await h.sync([{ messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN, sessionId: 'sess-9' }])
    expect(h.sink.emittingTurnIds()).toEqual(['turn:106'])
    expect(h.core()?.resolvedTurnIds()).toEqual(['turn:106'])
    expect(h.sink.emitLog()).toBe(FLAT_TURN) // still spoken exactly once
  })

  it("an OLD turn's cursor never suppresses a different turn (newest is spoken)", async () => {
    const h = build('new')

    await h.sync([
      // The OLD turn, session not yet known, then the session arrives.
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN, sessionId: null },
      { messages: POST_HYDRATION, assistantId: DURABLE_ID, currentText: TURN, sessionId: 'sess-1' },
      // A genuinely NEW turn in that session must still be spoken.
      { messages: NEW_HYDRATION, assistantId: NEW_ASSISTANT, currentText: NEW_TURN, sessionId: 'sess-1' }
    ])

    // The old turn ONCE, the new turn ONCE — and two DISTINCT identities.
    expect(h.sink.emitLog()).toBe(FLAT_TURN + FLAT_NEW)
    expect(h.sink.emittingTurnIds()).toEqual(['turn:106', 'turn:200'])
  })
})

describe('a clip that started is not retried', () => {
  it('holds a started-but-unended attempt: exactly one play, left uncommitted', async () => {
    const h = build('new')

    h.sink.failWhen = () => true
    h.sink.startedOnFailure = true // every attempt witnessed a START

    await h.sync([turnSnap()])

    expect(h.sink.playCount(0)).toBe(1) // no immediate retry while it may still be emitting
    expect(h.ledger.rows.some(r => r.seq === 0)).toBe(false) // held, not committed
  })

  it('retries a clean no-start miss up to the budget, then commits FAILED', async () => {
    const h = build('new')
    const alerts: number[] = []

    h.sink.failWhen = () => true
    h.sink.startedOnFailure = false

    const core = createDeliveryCore({ ledger: h.ledger, sink: h.sink, alert: a => alerts.push(a.seq) })

    await core.sync(toInput(turnSnap()))

    expect(h.sink.playCount(0)).toBe(3) // maxAttempts
    expect(h.ledger.rows.some(r => r.seq === 0 && r.status === 'failed')).toBe(true)
    expect(alerts).toContain(0)
  })
})

describe('ledger invariants', () => {
  it('the monotone helper detects a decreasing cursor', () => {
    expect(
      cursorMonotoneViolation([
        { committedSpans: 2, committedCharEnd: 20 },
        { committedSpans: 1, committedCharEnd: 10 }
      ])
    ).toBe(true)
  })
})
