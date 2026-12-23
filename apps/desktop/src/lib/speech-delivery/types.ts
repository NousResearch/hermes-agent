/**
 * Read-aloud delivery — the shared types.
 *
 *   turn-id.ts          names a turn, once
 *   SpeechLedger        the persisted record of what was heard (electron/speech-ledger.ts)
 *   content-cursor.ts   pure: heard text + current text -> the next region to read
 *   SpeechSinkPort      plays one span and reports what it observed (sink.ts)
 *   core.ts             the loop: claim, select, play, commit
 *
 * Only the ledger advances the cursor, and only for a span that was observed to finish.
 */

/** See turn-id.ts. */
export type TurnId = string

/** The ledger's monotone cursor for one turn. */
export interface LedgerCursor {
  /** Spans committed for this turn (played OR failed). Strictly non-decreasing. */
  committedSpans: number
  /** Char offset in the turn's text — as it was when the span was committed — up to which audio
   *  has been committed: the end of the highest committed span's range. */
  committedCharEnd: number
  /**
   * The highest committed span's own text and range — the anchor the selector uses to find
   * where audio stopped when the turn's text has been REWRITTEN since (reflowed markdown, a
   * settle that trims a few characters). Absent when nothing is committed. A ledger that
   * omits it gets the plain `committedCharEnd` resume, i.e. it assumes the text is unchanged.
   */
  lastCommitted?: { text: string; charRange: { start: number; end: number } }
  /** Everything already spoken in this turn (played spans, in order) — what the turn must
   *  never say again, whatever its text is rebuilt into. Absent: nothing spoken yet. */
  spokenText?: string
  /** Everything this turn has CONSUMED — played, skipped (already heard, or silenced by a Stop)
   *  and failed spans, in seq order. The content-cursor core decides what to say next from this
   *  alone: text in it is never selected again, whatever layout the turn is rebuilt into. */
  heardText?: string
  /** Every consumed span in seq order, with the heard words just ahead of it and the ids of the
   *  units it covered. A short unit is judged by its neighbours, which `heardText` alone loses. */
  heardSpans?: HeardSpan[]
  /** The turn is RETIRED (Stop, or another speech lane owns it): never re-driven, even after a
   *  restart. */
  halted?: boolean
}

/** `skipped`: every sentence of the span had already been spoken in this turn (a rebuilt
 *  transcript repeating itself) — the cursor advances, nothing is played. */
export type SpanStatus = 'played' | 'failed' | 'skipped'

/** One append-only ledger row — written by the sink on an observed side effect. */
export interface SpanCommit {
  turnId: TurnId
  /** Absolute, 0-based span index within the turn. `(turnId, seq)` is unique. */
  seq: number
  spanHash: string
  /** Char range of this span within the turn's published text. */
  charRange: { start: number; end: number }
  text: string
  status: SpanStatus
  /** Why a FAILED span was abandoned (budget exhausted / provider error). */
  reason?: string
  at: number
  /** The heard words just ahead of this span in the turn's text at commit time. */
  before?: string[]
  /** Ids of the units this span consumed (see `Unit.id` in content-cursor.ts). */
  units?: string[]
  /** The chat it was played in: weak evidence only, since a session id changes on a restart. */
  sessionId?: string
}

/** One consumed span, as the cursor hands it back (see `LedgerCursor.heardSpans`). */
export interface HeardSpan {
  text: string
  before?: string[]
  units?: string[]
}

export interface SpeechLedger {
  cursor(turnId: TurnId): Promise<LedgerCursor>
  /** Append one span. Idempotent on `(turnId, seq)` — a repeat is dropped. */
  commit(entry: SpanCommit): Promise<void>
  /** Re-point a placeholder TurnId at its durable form, carrying the cursor. */
  bind(pendingTurnId: TurnId, turnId: TurnId): Promise<void>
  /** Single-speaker guard for one turn: the first `windowId` to claim it wins, peers get false.
   *  Every call from the owner renews the claim, so it cannot expire to a peer mid-turn. */
  claim(turnId: TurnId, windowId: string): Promise<boolean>
  /** Give up `windowId`'s claim on a turn, so another pane need not wait for it to expire. Optional. */
  release?(windowId: string, turnId: TurnId): Promise<void>
  /** Retire this turn, durably. Required, so a ledger cannot silently fail to persist a Stop. */
  halt(turnId: TurnId): Promise<void>
  /** Provisional (`live-`) turns that spoke within `withinMs` and were never bound to a durable id
   *  (a restart mid-turn lost the in-memory carry). Optional: a ledger without it adopts nothing. */
  orphans?(withinMs: number): Promise<OrphanTurn[]>
  /** Spans played within `withinMs` in every turn, whichever pane read them. Optional. */
  played?(withinMs: number): Promise<PlayedSpan[]>
}

/** See `SpeechLedger.played`. */
export interface PlayedSpan {
  turnId: TurnId
  seq: number
  text: string
  at: number
  sessionId?: string
}

/** See `SpeechLedger.orphans`: `firstText` is the turn's first played span. */
export interface OrphanTurn {
  turnId: TurnId
  firstText: string
  at: number
}

/** What the sink port is handed for one span. */
export interface SinkSpan {
  turnId: TurnId
  seq: number
  text: string
  charRange: { start: number; end: number }
  /** The final clip of a reply that has finished arriving: nothing of this turn follows it. */
  last?: boolean
}

/** 'ended' is the only outcome that counts as heard. 'interrupted' means playback was stopped from
 *  OUTSIDE this turn (a barge, a Stop): not a synthesis miss, so it is neither retried nor failed. */
export type SpanOutcome = 'ended' | 'failed' | 'interrupted'

/**
 * What the sink observed for one attempt at a span. A retry may only begin once the earlier attempt
 * can no longer be sounding: `started === false` is a clean miss and retryable at once; `started`
 * without 'ended' leaves the span uncommitted for a later sync.
 */
export interface SpanAttempt {
  outcome: SpanOutcome
  started: boolean
}

/** Plays spans. Production wraps voice-playback.ts; tests inject a fake. */
export interface SpeechSinkPort {
  playSpan(span: SinkSpan): Promise<SpanAttempt>
  /** Optional: another window took this turn, so cut its clip (or the wait for one) now. */
  cutSpan?(turnId: TurnId): void
  /** Optional: start synthesizing a later span while an earlier one plays. Produces no audible
   *  output and touches neither the ledger nor the speaker slot. */
  prefetchSpan?(span: SinkSpan): void
  /** Optional: drop a turn's prefetched audio and close its sockets. Called when the turn halts, so
   *  a discarded prefetch is never played and never committed. */
  discardPrefetched?(turnId: TurnId): void
  /** The same turn now speaks under `to` (its ids were carried, see TurnIdentity.carriedFrom):
   *  move whatever the sink keys by turn (speaker hold, warmed clips) along with it. */
  rebindTurn?(from: TurnId, to: TurnId): void
}

/** Raised when a span exhausts its retry budget. */
export interface FailedSpanAlert {
  (input: { turnId: TurnId; seq: number; text: string; attempts: number; reason: string }): void
}
