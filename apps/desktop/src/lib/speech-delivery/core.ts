/**
 * The delivery core: claim a turn, select what it has not heard, play it, commit it.
 *
 *   • The LEDGER is the only cursor, advanced only when a clip was observed to end.
 *   • One window speaks a turn: the ledger claim, renewed while the span loop runs.
 *   • Syncs are serialised per turn. The ledger drops a second COMMIT of a span, but by then a
 *     second PLAYBACK would already have left the speaker.
 *   • Retries are bounded. A span whose synthesis never started is retried, then committed 'failed'
 *     with an alert, so it cannot block the rest of the reply. One that started without an observed
 *     end is left uncommitted for a later sync, because it may still be sounding.
 *
 * A turn is RETIRED — never spoken again, durably, across restarts — when the user presses Stop,
 * another lane stops the clip, or another lane owns the reply (`yieldTurn`, e.g. a voice
 * conversation). None of those is a synthesis miss, so none is retried or counted as failed.
 */

import type { SpokenReplyMessage } from '@/lib/spoken-reply'
import { audioTrace } from '@/lib/voice-playback-trace'

import { type DeliverySpan, lineChunker, type SpanChunker } from './chunk'
import {
  copyHeard,
  hear,
  type Heard,
  HEARD_SHARE,
  heardFrom,
  heardFromCursor,
  isShort,
  selectNext,
  shinglesOf,
  spanHash,
  unheardUnits,
  type Unit,
  unitIdsIn,
  unitsOf,
  wordsOf
} from './content-cursor'
import { createTurnIdResolver, resolveTurnIdentity, type TurnIdentity } from './turn-id'
import type { FailedSpanAlert, LedgerCursor, SpanCommit, SpeechLedger, SpeechSinkPort, TurnId } from './types'

export interface TurnSyncInput {
  sessionId: string | null | undefined
  messages: readonly SpokenReplyMessage[]
  /** The live assistant row id currently owning this turn (its form may change). */
  assistantId: string
  /** The turn's CURRENT published text — the selector's only text input. */
  currentText: string
  pending: boolean
  /** Where each reply message starts in `currentText`, ascending. Lets a 'current' Stop tell the
   *  message it silenced from one that starts later. Absent → only the text known at the Stop. */
  segmentStarts?: readonly number[]
  /**
   * The turn before this one in the transcript. Text that turn HEARD but no longer holds has MOVED
   * into this one (a rewrite re-attached a reply to a newer user row), so it counts as heard here. A
   * real repeat, still present in the earlier turn, is read.
   */
  previous?: PreviousTurn
  /** The turns before `previous`, newest first, checked the same way: a turn without a user row of
   *  its own can move a reply several turns on. */
  earlier?: readonly PreviousTurn[]
  /**
   * The turn's user row is OLDER than a user row ahead of it: a session rewrite put an old turn at
   * the end. If the ledger has already spoken from it, it is retired unread; a turn with no ledger
   * history (a late notification row with an earlier timestamp) still reads.
   */
  resurfaced?: boolean
  /** Final-only mode: read only from this offset of `currentText` (the final reply's start);
   *  everything before it is committed skipped. Absent: the whole turn is read. */
  readFrom?: number
}

/** The turn before a turn: its USER row (it may hold no reply any more) and its current text. */
export interface PreviousTurn {
  userId: string
  currentText: string
}

/**
 * What one user Stop silences. 'turn': the rest of the turn, durably (a long agent turn then
 * stays silent through its final answer). 'current': every reply message known at the Stop,
 * including the rest of one still streaming; a reply message that starts after the Stop is read.
 */
export type StopMode = 'current' | 'turn'

export interface SyncOutcome {
  turnId: TurnId | null
  unseen: boolean
  emittedSpans: number
  failedSpans: number
  denied: boolean
}

export interface DeliveryCore {
  readonly windowId: string
  sync(input: TurnSyncInput): Promise<SyncOutcome>
  /**
   * Newer text for a turn whose clips are playing right now. Never plays or commits: it hands
   * the newest text to the running span loop and warms the next clip immediately, so a reply
   * that is still streaming does not pay each clip's synthesis after the previous clip ends.
   */
  lookahead(input: TurnSyncInput): void
  /** Every durable TurnId this instance resolved; a deferred placeholder is not one. */
  resolvedTurnIds(): TurnId[]
  /** Has this turn consumed anything (played, skipped, failed) or been stopped? A read-only ledger
   *  probe: the catch-up on opening a chat reads every turn after the last one heard. */
  heard(input: TurnSyncInput): Promise<boolean>
  /** A user Stop reached this turn while it was still waiting to be read: commit everything it
   *  holds now as skipped (stopped), unread. Text that arrives later still reads. */
  dismiss(input: TurnSyncInput): Promise<void>
  /** This pane stopped showing its turns: hand their claims over. A turn it is still reading is
   *  handed over when that reading ends. */
  release(): void
  /** Is a turn's span loop running (a clip playing, or waiting for the speaker)? */
  speaking(): boolean
}

export interface DeliveryCoreOptions {
  ledger: SpeechLedger
  sink: SpeechSinkPort
  windowId?: string
  /** Per-span retry budget. Exhausted: a 'failed' commit and an alert. */
  maxAttempts?: number
  chunk?: SpanChunker
  alert?: FailedSpanAlert
  now?: () => number
  /**
   * A monotone token advanced by a USER Stop, sampled when a sync begins and around every span. A
   * change means the user silenced this turn: one Stop covers the whole queue, not just the clip
   * playing. Absent → constant 0.
   */
  haltToken?: () => number
  /** What a user Stop silences (see `StopMode`), read at each Stop. Absent → 'turn'. */
  stopMode?: () => StopMode
  /**
   * True while another speech lane owns replies (a voice conversation speaks its own). The
   * core then retires the turn instead of speaking over that lane. Sampled like `haltToken`.
   */
  yieldTurn?: () => boolean
  /**
   * True while this surface is in the background (a hidden keep-alive tab). The span loop stops
   * before its next clip and leaves the rest unread, to be read when the surface is shown again.
   * Given the turn's session, so a chat switched away from in the same pane stands by too.
   */
  standBy?: (sessionId: string | null | undefined) => boolean
  /**
   * The owning `<connection>/<profile>` of the turns being spoken, read on every sync — row
   * ids are only unique inside one database (see TurnId). Absent → unscoped ids.
   */
  identityScope?: () => string
}

/** `clip` is the span the ledger last committed, selected again at the same place. */
const repeats = (clip: DeliverySpan, last: LedgerCursor['lastCommitted']): boolean =>
  clip.text === last?.text && clip.charRange.start === last.charRange.start

const DEFAULT_MAX_ATTEMPTS = 3
/** Well inside the ledger's claim lifetime (two minutes). */
const CLAIM_RENEW_MS = 30_000

/** The `@<connection>/<profile>` part of a turn id, '' when it has none. */
const scopeOf = (id: TurnId): string => (id.includes('@') ? id.slice(id.indexOf('@')) : '')

/** Index of the reply message (bubble) containing `offset`, from the turn's message starts. */
const bubbleAt = (starts: readonly number[], offset: number): number => {
  let index = -1

  for (const start of starts) {
    if (start > offset) {
      break
    }

    index += 1
  }

  return Math.max(index, 0)
}

/** A turn whose span loop is running: the newest text, what it has heard, the next seq, and the
 *  text of the warmed next clip (reused only if the next selection yields the same text). */
interface LiveTurn {
  latest: TurnSyncInput
  heard: Heard
  nextSeq: number
  planned: string | null
  /** The clip playing now (heard once it ends), so a lookahead warms the one after it. */
  playing: Clip | null
}

/** Each 4-word run another turn played lately: when, and whether this chat played it. */
type PlayedRuns = Map<string, { at: number; sameChat: boolean }>

type Clip = DeliverySpan & { before: string[]; units: string[] }

/** What happened to one span after its attempts. */
type SpanResult =
  | { kind: 'played' }
  | { kind: 'failed'; attempts: number; reason: string }
  /** Started without an observed end, or taken over by another window: leave it uncommitted, re-drive on a later sync. */
  | { kind: 'held' }
  /** Stopped, interrupted from outside, or yielded to another lane. */
  | { kind: 'retired' }

export function createDeliveryCore(options: DeliveryCoreOptions): DeliveryCore {
  const {
    ledger,
    sink,
    windowId = 'window-1',
    maxAttempts = DEFAULT_MAX_ATTEMPTS,
    chunk = lineChunker,
    alert,
    now = () => Date.now(),
    haltToken: readHaltToken = () => 0,
    stopMode = () => 'turn',
    yieldTurn = () => false,
    standBy = () => false,
    identityScope = () => ''
  } = options

  const resolver = createTurnIdResolver(ledger, now)
  const resolved = new Set<TurnId>()
  /** Retired turns this instance already knows about (the ledger holds the durable record). */
  const retired = new Set<TurnId>()
  const live = new Map<TurnId, LiveTurn>()

  /** Turns this pane holds the claim of, runs now, and must hand over once their run ends. */
  const claimed = new Set<TurnId>()
  const running = new Set<TurnId>()
  const leaving = new Set<TurnId>()

  const claimTurn = async (turnId: TurnId): Promise<boolean> => {
    const mine = await ledger.claim(turnId, windowId)

    if (mine) {
      claimed.add(turnId)
    } else {
      claimed.delete(turnId)
    }

    return mine
  }

  const letGo = async (turnId: TurnId): Promise<void> => {
    claimed.delete(turnId)
    leaving.delete(turnId)
    // Best effort: an unreleased claim expires.
    await ledger.release?.(windowId, turnId).catch(() => undefined)
  }

  /**
   * A long or paused clip outlives the claim's lifetime: renew it until `stop`. A refusal means the
   * renewals stalled past that lifetime and another window reads the turn now: cut the clip rather than
   * speak over it. The turn itself stays readable.
   */
  const keepClaim = (turnId: TurnId): { lost: () => boolean; stop: () => void } => {
    let lost = false

    const renew = async (): Promise<void> => {
      if (!(await claimTurn(turnId).catch(() => true))) {
        lost = true
        sink.cutSpan?.(turnId)
      }
    }

    const timer = setInterval(() => void renew(), CLAIM_RENEW_MS)

    return { lost: () => lost, stop: () => clearInterval(timer) }
  }

  // Two ticks can resolve the same turn and select the same span before either commits, so syncs of
  // one turn run one at a time.
  const turnTail = new Map<TurnId, Promise<void>>()

  const acquireTurn = async (turnId: TurnId): Promise<() => void> => {
    let release!: () => void
    const wait = turnTail.get(turnId) ?? Promise.resolve()

    const mine = new Promise<void>(resolve => {
      release = resolve
    })

    const tail = wait.then(() => mine)

    turnTail.set(turnId, tail)
    await wait
    void tail.then(() => {
      if (turnTail.get(turnId) === tail) {
        turnTail.delete(turnId)
      }
    })

    return release
  }

  const retire = async (turnId: TurnId): Promise<void> => {
    retired.add(turnId)
    // A discarded prefetch is never played — and therefore never committed PLAYED.
    sink.discardPrefetched?.(turnId)
    // Durable, so a fresh process after a restart cannot re-speak the turn either.
    await ledger.halt(turnId)
  }

  /**
   * Turns under a 'current' Stop: the words of the first unit of the reply message that was
   * newest at the Stop (null when the caller gave no message starts). Units of THAT message
   * stay silent while it keeps streaming; the first unit of a later message ends the Stop.
   * Keyed by content, not by bubble index or offset: a rebuild may merge bubbles.
   */
  const stopped = new Map<TurnId, string | null>()

  const unitKey = (unit: Unit): string => unit.words.join(' ')

  /** A Stop belongs to the turn, not to the id it wore when it was pressed: carry it. */
  const carryStop = (from: TurnId, to: TurnId): void => {
    if (retired.delete(from)) {
      retired.add(to)
    }

    if (stopped.has(from)) {
      stopped.set(to, stopped.get(from) ?? null)
      stopped.delete(from)
    }
  }

  /**
   * A long sentence this window played in the last RECENT_PLAYED_MS counts as heard in whatever turn
   * it now sits under. A transcript rewrite can move heard text under another turn id in more ways
   * than `previous` and `earlier` cover (the owning user row itself can vanish), and content cannot
   * be hidden by an identity mismatch. Long sentences only, so stock phrases ("Done.") still read.
   * The trade: a long sentence a turn repeats verbatim within the window is read once.
   */
  const recentlyPlayed = new Map<string, { at: number; sessionId?: string }>()

  const opensWithin = (opener: string, text: string): boolean => {
    // An opener shorter than ORPHAN_MATCH_WORDS matches on all of its words, down to ORPHAN_MIN_WORDS.
    const opening = wordsOf(opener).slice(0, ORPHAN_MATCH_WORDS)

    return opening.length >= ORPHAN_MIN_WORDS && ` ${wordsOf(text).join(' ')} `.includes(` ${opening.join(' ')} `)
  }

  /**
   * Adopt the provisional (`live-`) turn this durable turn continues when the in-memory carry
   * (turn-id.ts) was lost to a restart: the ledger still holds its spans under the unbound live id.
   * Matched by the turn's opening words, and bound exactly as the carry would have bound it.
   */
  const adoptOrphan = async (turnId: TurnId, text: string): Promise<boolean> => {
    if (turnId.startsWith('turn:live-') || !ledger.orphans) {
      return false
    }

    const scope = scopeOf(turnId)
    const orphans = await ledger.orphans(RECENT_PLAYED_MS).catch(() => [])

    for (const orphan of orphans) {
      if (scopeOf(orphan.turnId) === scope && opensWithin(orphan.firstText, text)) {
        await ledger.bind(orphan.turnId, turnId)

        return true
      }
    }

    return false
  }

  /**
   * When each 4-word run played lately in another turn of this scope was last heard, from the ledger
   * every pane shares. A saved copy can glue sentences together, which defeats per-unit ids; a share
   * of word runs survives that.
   */
  const ledgerRunsPlayed = async (turnId: TurnId, sessionId: string | undefined): Promise<PlayedRuns> => {
    const scope = scopeOf(turnId)
    const spans = (await ledger.played?.(LEDGER_PLAYED_MS).catch(() => [])) ?? []
    const runs: PlayedRuns = new Map()

    const others = spans
      .filter(span => span.turnId !== turnId && scopeOf(span.turnId) === scope)
      .sort((a, b) => a.turnId.localeCompare(b.turnId) || a.seq - b.seq)

    // Runs span the seam between consecutive spans of one turn, so two spans the saved copy glued
    // together ("works.All 12 pass.") still match what was heard.
    others.forEach((span, index) => {
      const prev = others[index - 1]
      const seam = prev && prev.turnId === span.turnId && prev.seq === span.seq - 1 ? wordsOf(prev.text).slice(-3) : []

      for (const run of shinglesOf([...seam, ...wordsOf(span.text)])) {
        const known = runs.get(run)

        runs.set(run, {
          at: Math.max(known?.at ?? 0, span.at),
          sameChat: Boolean(known?.sameChat) || span.sessionId === sessionId
        })
      }
    })

    return runs
  }

  const hearRecentlyPlayed = (
    heard: Heard,
    text: string,
    fresh: boolean,
    played: PlayedRuns,
    elsewhere: readonly PreviousTurn[],
    sessionId: string | undefined
  ): void => {
    // Text an earlier turn still shows did not move: this turn says it again ("repeat that").
    const stillShown = heardFrom(elsewhere.map(turn => turn.currentText).join('\n\n')).runs

    const cutoff = now() - RECENT_PLAYED_MS
    const ledgerCutoff = now() - LEDGER_PLAYED_MS

    for (const [id, { at }] of recentlyPlayed) {
      if (at < cutoff) {
        recentlyPlayed.delete(id)
      }
    }

    // One sentence counts as moved text only when a turn that has already spoken holds it and THIS chat
    // played it. A turn that has not spoken yet, and text only another chat played, need a RUN of
    // consecutive long sentences: one repeated sentence is likely said again, and is read.
    const long = unitsOf(text).filter(unit => unit.words.length >= RECENT_PLAYED_MIN_WORDS)
    const freshCutoff = now() - RECENT_RUN_MS

    // The ledger's runs keep the full window even for a fresh turn: after a restart they are the only
    // record of what was heard.
    const recent = long.map(unit => {
      const runs = shinglesOf(unit.words)

      if (runs.filter(run => stillShown.has(run)).length >= HEARD_SHARE * runs.length) {
        return null
      }

      const own = recentlyPlayed.get(unit.id)
      const inWindow = own !== undefined && own.at >= (fresh ? freshCutoff : cutoff)
      const enough = HEARD_SHARE * runs.length
      const matches = runs.map(run => played.get(run)).filter(match => match !== undefined && match.at >= ledgerCutoff)

      if (!inWindow && matches.length < enough) {
        return null
      }

      return {
        sameChat:
          (inWindow && own.sessionId === sessionId) || matches.filter(match => match?.sameChat).length >= enough
      }
    })

    long.forEach((unit, index) => {
      const inRun = (!fresh && Boolean(recent[index]?.sameChat)) || Boolean(recent[index - 1]) || Boolean(recent[index + 1])

      if (recent[index] && inRun && !heard.units.has(unit.id)) {
        hear(heard, text.slice(unit.start, unit.end), [], [unit.id])
      }
    })
  }

  /** Add to `heard` what the previous turn heard but no longer holds (see `previous`). */
  const hearMoved = async (heard: Heard, input: TurnSyncInput, previous: PreviousTurn) => {
    // Turn identity is resolved from an assistant row; the earlier turn may have none left, so
    // resolve it through a stand-in reply placed right after its user row.
    const at = input.messages.findIndex(message => message.id === previous.userId)

    if (at < 0) {
      return
    }

    const probe = '__previous-turn__'
    const upTo = [...input.messages.slice(0, at + 1), { id: probe, role: 'assistant' } as SpokenReplyMessage]
    // Through the resolver, not the pure lookup: a turn heard under its row id before its uid was
    // known has its spans carried to the uid here.
    const prior = await resolver.resolve(input.sessionId, upTo, probe, identityScope())

    if (prior.deferred) {
      return
    }

    const priorHeard = (await ledger.cursor(prior.turnId)).heardText ?? ''

    if (!priorHeard.trim()) {
      return
    }

    const stillThere = heardFrom(previous.currentText)

    for (const unit of unitsOf(priorHeard)) {
      if (isShort(unit)) {
        continue
      }

      const runs = shinglesOf(unit.words)

      if (runs.filter(run => stillThere.runs.has(run)).length < HEARD_SHARE * runs.length) {
        hear(heard, priorHeard.slice(unit.start, unit.end))
      }
    }
  }

  /** Commit as skipped (heard, never voiced) every unheard unit the 'current' Stop covers. */
  const skipSilenced = async (turnId: TurnId, turn: LiveTurn): Promise<void> => {
    if (!stopped.has(turnId)) {
      return
    }

    const { currentText, segmentStarts = [] } = turn.latest
    const key = stopped.get(turnId) ?? null
    let silent = unheardUnits(currentText, turn.heard)

    if (key === null) {
      stopped.delete(turnId)
    } else {
      const units = unitsOf(currentText)
      const firstOfBubble = new Map<number, Unit>()

      units.forEach(unit => {
        const bubble = bubbleAt(segmentStarts, unit.start)

        if (!firstOfBubble.has(bubble)) {
          firstOfBubble.set(bubble, unit)
        }
      })

      const silencedBubble = [...firstOfBubble].find(([, unit]) => unitKey(unit) === key)?.[0]

      if (silencedBubble === undefined) {
        // The silenced message is gone from the text (merged away): end the Stop.
        stopped.delete(turnId)
        silent = []
      } else {
        silent = silent.filter(unit => bubbleAt(segmentStarts, unit.start) <= silencedBubble)

        if (units.some(unit => bubbleAt(segmentStarts, unit.start) > silencedBubble)) {
          stopped.delete(turnId)
        }
      }
    }

    await commitSkipped(turnId, turn, silent, 'stopped')
  }

  /** Commit `units` as skipped (heard, never voiced), so no later sync or mode change reads them. */
  const commitSkipped = async (turnId: TurnId, turn: LiveTurn, units: readonly Unit[], reason: string) => {
    if (units.length === 0) {
      return
    }

    const { currentText } = turn.latest
    const text = units.map(unit => currentText.slice(unit.start, unit.end)).join(' ')

    const span: DeliverySpan = {
      text,
      seq: turn.nextSeq,
      charRange: { start: units[0].start, end: units[units.length - 1].end }
    }

    const ids = units.map(unit => unit.id)

    turn.nextSeq += 1
    await ledger.commit(makeCommit(turnId, span, 'skipped', reason, now(), [], ids))
    hear(turn.heard, text, [], ids)
  }

  /** Final-only (`readFrom`): everything before the final reply is skipped, durably. */
  const skipBeforeReadFrom = async (turnId: TurnId, turn: LiveTurn): Promise<void> => {
    const { currentText, readFrom } = turn.latest

    if (!readFrom) {
      return
    }

    const before = unheardUnits(currentText, turn.heard).filter(unit => unit.end <= readFrom)

    await commitSkipped(turnId, turn, before, 'final-only')
  }

  /** The next clip from the newest text: the first span the chunker cuts from the selection. */
  const nextClip = (
    turn: LiveTurn,
    heard: Heard = turn.heard,
    seq = turn.nextSeq,
    planned: string | null = null,
    burst = false
  ): Clip | null => {
    const { currentText, pending } = turn.latest
    const selection = selectNext(currentText, pending, heard)

    if (!selection) {
      return null
    }

    // The warmed clip still opens the selection: keep its boundary, so its audio is what plays.
    const units = unitsOf(currentText)

    if (
      planned &&
      currentText.startsWith(planned, selection.start) &&
      selection.start + planned.length <= selection.end
    ) {
      const charRange = { start: selection.start, end: selection.start + planned.length }

      return { text: planned, seq, charRange, before: selection.before, units: unitIdsIn(units, charRange) }
    }

    const [span] = chunk(currentText.slice(selection.start, selection.end), seq, selection.start, {
      final: selection.final,
      burst
    }).filter(candidate => candidate.text.trim())

    return span ? { ...span, before: selection.before, units: unitIdsIn(units, span.charRange) } : null
  }

  /** Warm the clip that will follow `current` once it has been heard. */
  const warmNext = (turnId: TurnId, turn: LiveTurn, current: Clip | null): void => {
    let heard = turn.heard

    if (current) {
      heard = copyHeard(turn.heard)
      hear(heard, current.text, current.before, current.units)
    }

    const next = nextClip(turn, heard, current ? current.seq + 1 : turn.nextSeq)

    turn.planned = next?.text ?? null

    // Nothing to warm while text is still streaming: the last paragraph is held until the turn
    // ends (chunk.ts final:false). Traced so a tail that is never released shows in desktop.log.
    if (!next && turn.latest.pending) {
      const after = current ? current.charRange.end : 0

      audioTrace(
        'tail:held',
        `turn=${turnId} seq=${current ? current.seq + 1 : turn.nextSeq} unread=${Math.max(0, turn.latest.currentText.length - after)}`
      )
    }

    if (next && sink.prefetchSpan) {
      sink.prefetchSpan({ charRange: next.charRange, seq: next.seq, text: next.text, turnId })
    }
  }

  /**
   * The turn still playing under its provisional id that `input` continues. Its row can land while
   * the span loop runs; without this match the loop would never see the finished text, and the held
   * last paragraph would wait for the loop to end.
   */
  const playingProvisional = (input: TurnSyncInput): [TurnId, LiveTurn] | undefined => {
    for (const entry of live) {
      const [turnId, turn] = entry

      if (
        turnId.startsWith('turn:live-') &&
        turn.latest.sessionId === input.sessionId &&
        opensWithin(turn.latest.currentText, input.currentText)
      ) {
        return entry
      }
    }

    return undefined
  }

  const lookahead = (input: TurnSyncInput): void => {
    const identity = resolveTurnIdentity(input.sessionId, input.messages, input.assistantId, identityScope())

    if (identity.deferred) {
      return
    }

    const own = live.get(identity.turnId)
    const [turnId, turn] = own ? [identity.turnId, own] : (playingProvisional(input) ?? [identity.turnId, undefined])

    if (!own && turn) {
      audioTrace(
        'lookahead:carry',
        `from=${identity.turnId} to=${turnId} pending=${input.pending} len=${input.currentText.length}`
      )
    } else if (!turn && [...live.keys()].some(id => id.startsWith('turn:live-'))) {
      // A provisional turn is playing but this text did not match it: its tail may stay held.
      audioTrace(
        'lookahead:miss',
        `turn=${identity.turnId} playing=${[...live.keys()].join(',')} pending=${input.pending}`
      )
    }

    if (!turn || retired.has(turnId)) {
      return
    }

    turn.latest = input

    if (turn.planned === null) {
      warmNext(turnId, turn, turn.playing)
    }
  }

  const playSpan = async (
    turnId: TurnId,
    span: DeliverySpan,
    mustYield: () => boolean,
    claimLost: () => boolean,
    last = false
  ): Promise<SpanResult> => {
    for (let attempts = 1; attempts <= maxAttempts; attempts += 1) {
      const attempt = await sink.playSpan({ turnId, seq: span.seq, text: span.text, charRange: span.charRange, last })

      if (claimLost() && attempt.outcome !== 'ended') {
        return { kind: 'held' }
      }

      if (mustYield() || attempt.outcome === 'interrupted') {
        // Cut from outside: leave the span UNCOMMITTED (committing a cut clip PLAYED would be
        // a false audio truth) and retire the turn.
        return { kind: 'retired' }
      }

      if (attempt.outcome === 'ended') {
        return { kind: 'played' }
      }

      if (attempt.started) {
        return { kind: 'held' }
      }
      // Synthesis never started: retry.
    }

    return { kind: 'failed', attempts: maxAttempts, reason: 'sink-failed' }
  }

  /** What this turn's listener has heard: the turn's own record, and text that moved into it. */
  const openHeard = async (turnId: TurnId, input: TurnSyncInput, cursor: LedgerCursor): Promise<Heard> => {
    const heard = heardFromCursor(cursor)

    const priors = [input.previous, ...(input.earlier ?? [])].filter(prior => prior !== undefined)

    hearRecentlyPlayed(
      heard,
      input.currentText,
      cursor.committedSpans === 0,
      await ledgerRunsPlayed(turnId, input.sessionId ?? undefined),
      priors,
      input.sessionId ?? undefined
    )

    for (const prior of priors) {
      await hearMoved(heard, input, prior)
    }

    return heard
  }

  /** The turn's record, taking over the provisional turn it continues when it has none yet. */
  const openCursor = async (turnId: TurnId, text: string): Promise<LedgerCursor> => {
    const cursor = await ledger.cursor(turnId)

    return cursor.committedSpans === 0 && (await adoptOrphan(turnId, text)) ? ledger.cursor(turnId) : cursor
  }

  /** Nothing of the reply follows `clip`: the sink need not hold the speaker for this turn. */
  const isLastClip = (turn: LiveTurn, clip: Clip): boolean =>
    !turn.latest.pending && !turn.latest.currentText.slice(clip.charRange.end).trim()

  /** Record what became of a clip that ended or ran out of attempts. True when it played. */
  const settleClip = async (
    turnId: TurnId,
    turn: LiveTurn,
    clip: Clip,
    outcome: Extract<SpanResult, { kind: 'failed' | 'played' }>
  ): Promise<boolean> => {
    if (outcome.kind === 'played') {
      const sessionId = turn.latest.sessionId ?? undefined

      clip.units.forEach(id => recentlyPlayed.set(id, { at: now(), sessionId }))
      await ledger.commit({
        ...makeCommit(turnId, clip, 'played', undefined, now(), clip.before, clip.units),
        ...(sessionId ? { sessionId } : {})
      })

      return true
    }

    const reason = `${outcome.reason}:budget-exhausted`

    await ledger.commit(makeCommit(turnId, clip, 'failed', reason, now(), clip.before, clip.units))
    alert?.({ turnId, seq: clip.seq, text: clip.text, attempts: outcome.attempts, reason: outcome.reason })

    return false
  }

  /** The turn-critical section: claim -> select -> emit. Runs under the per-turn lock. */
  const runTurn = async (
    identity: TurnIdentity,
    input: TurnSyncInput,
    haltAtEntry: number,
    dismiss = false
  ): Promise<SyncOutcome> => {
    const { turnId } = identity

    const result = (fields: Partial<SyncOutcome> = {}): SyncOutcome => ({
      turnId,
      unseen: false,
      emittedSpans: 0,
      failedSpans: 0,
      denied: false,
      ...fields
    })

    const mustYield = () => readHaltToken() !== haltAtEntry || yieldTurn()

    // No durable owning row yet: nothing speaks under a moving key.
    if (identity.deferred || retired.has(turnId)) {
      return result()
    }

    if (!(await claimTurn(turnId))) {
      return result({ denied: true })
    }

    const cursor = await openCursor(turnId, input.currentText)

    if (cursor.halted) {
      retired.add(turnId)

      return result()
    }

    // An old turn that resurfaced at the end of a rewritten transcript: what it never read is
    // stale narration, not a new reply. Retire it unread.
    if (input.resurfaced && cursor.committedSpans > 0) {
      await retire(turnId)

      return result()
    }

    const heard = await openHeard(turnId, input, cursor)

    // Trace what this turn knew when it started: it is what explains a repeat.
    const opening = selectNext(input.currentText, input.pending, heard)

    audioTrace(
      'turn:start',
      `turn=${turnId} committed=${cursor.committedSpans} heardUnits=${heard.units.size} heardWords=${heard.words.length} len=${input.currentText.length} pending=${input.pending} next=${opening ? `${opening.start}-${opening.end}` : 'none'} live=${[...live.keys()].join(',')}`
    )

    const turn: LiveTurn = {
      latest: input,
      heard,
      nextSeq: cursor.committedSpans,
      planned: null,
      playing: null
    }

    if (dismiss) {
      stopped.set(turnId, null)
      await skipSilenced(turnId, turn)

      return result()
    }

    /** A user Stop under 'current' silences what is known and keeps the turn; anything else (the
     *  'turn' mode, or yielding to another speech lane) retires it. */
    const stopTurn = async (): Promise<void> => {
      if (readHaltToken() === haltAtEntry || yieldTurn() || stopMode() !== 'current') {
        await retire(turnId)

        return
      }

      sink.discardPrefetched?.(turnId)

      const { currentText, segmentStarts = [] } = turn.latest
      const units = unitsOf(currentText)
      const newest = segmentStarts.length ? segmentStarts[segmentStarts.length - 1] : null
      const first = newest === null ? undefined : units.find(unit => unit.start >= newest)

      stopped.set(turnId, first ? unitKey(first) : null)
      await skipSilenced(turnId, turn)
      await skipBeforeReadFrom(turnId, turn)
    }

    if (mustYield()) {
      await stopTurn()

      return result()
    }

    let emitted = 0
    let failed = 0

    live.set(turnId, turn)

    const claim = keepClaim(turnId)

    try {
      // Still under a 'current' Stop: the silenced message is consumed without audio first.
      await skipSilenced(turnId, turn)
      await skipBeforeReadFrom(turnId, turn)

      let lastStart = -1
      // The clip the previous sync last committed, selected again at the same place, means hearing it
      // did not stick: consume it instead of playing it once per sync forever.
      let previous = cursor.lastCommitted

      // A clip nothing was warmed for is synthesized while the listener waits: keep it to the first
      // sentence.
      for (
        let clip = nextClip(turn, turn.heard, turn.nextSeq, null, true);
        clip;
        clip = nextClip(turn, turn.heard, turn.nextSeq, turn.planned, turn.planned === null)
      ) {
        if (mustYield()) {
          await stopTurn()

          break
        }

        if (standBy(turn.latest.sessionId)) {
          break
        }

        // Renew the claim: a peer may take the turn only after this window has gone silent.
        if (!(await claimTurn(turnId))) {
          break
        }

        // Backstop: a selection that hearing did not move would loop forever. Consume it.
        const stuck = clip.charRange.start === lastStart || repeats(clip, previous)

        previous = undefined

        if (stuck) {
          await ledger.commit(makeCommit(turnId, clip, 'skipped', 'no-progress', now(), clip.before, clip.units))
          turn.nextSeq += 1
          hear(turn.heard, clip.text, clip.before, clip.units)

          continue
        }

        lastStart = clip.charRange.start

        // Warm the next clip while this one plays — from text already here, or
        // (via `lookahead`) the moment more text arrives. A prefetch never plays or commits on
        // its own, and `retire` discards it.
        turn.playing = clip
        warmNext(turnId, turn, clip)

        const outcome = await playSpan(turnId, clip, mustYield, claim.lost, isLastClip(turn, clip))

        turn.playing = null

        if (outcome.kind === 'retired') {
          await stopTurn()

          break
        }

        if (outcome.kind === 'held') {
          // Emitting later spans now would reorder audio, so the rest of the turn waits too.
          break
        }

        turn.nextSeq += 1
        hear(turn.heard, clip.text, clip.before, clip.units)

        if (await settleClip(turnId, turn, clip, outcome)) {
          emitted += 1
        } else {
          failed += 1
        }

        // The next selection reads the NEWEST text: a streaming reply keeps playing in this loop.
      }
    } finally {
      claim.stop()
      live.delete(turnId)
    }

    return result({ unseen: emitted > 0 || failed > 0, emittedSpans: emitted, failedSpans: failed })
  }

  const sync = async (input: TurnSyncInput, dismiss = false): Promise<SyncOutcome> => {
    // Sampled BEFORE any await, so a Stop pressed while this sync is still claiming or
    // reading the cursor is seen.
    const haltAtEntry = readHaltToken()
    const identity = await resolver.resolve(input.sessionId, input.messages, input.assistantId, identityScope())

    if (identity.bound) {
      // On the ledger before the turn proceeds, so a crash here cannot re-read it under the new id.
      await ledger.bind(identity.bound.pendingTurnId, identity.bound.turnId)
    }

    // The sink keys its speaker hold and warmed clips by turn id: move them, or the turn waits on its
    // own hold and synthesizes the clip again.
    identity.carriedFrom?.forEach(from => {
      sink.rebindTurn?.(from, identity.turnId)
      carryStop(from, identity.turnId)
    })

    if (!identity.deferred) {
      resolved.add(identity.turnId)
    }

    const release = await acquireTurn(identity.turnId)

    running.add(identity.turnId)

    try {
      return await runTurn(identity, input, haltAtEntry, dismiss)
    } finally {
      running.delete(identity.turnId)

      if (leaving.has(identity.turnId)) {
        await letGo(identity.turnId)
      }

      release()
    }
  }

  return {
    windowId,
    sync: input => sync(input),
    async dismiss(input) {
      await sync(input, true)
    },
    lookahead,
    release() {
      for (const turnId of claimed) {
        if (running.has(turnId)) {
          leaving.add(turnId)
        } else {
          void letGo(turnId)
        }
      }
    },
    speaking: () => live.size > 0,
    resolvedTurnIds: () => [...resolved],
    async heard(input) {
      const identity = resolveTurnIdentity(input.sessionId, input.messages, input.assistantId, identityScope())

      if (identity.deferred) {
        return false
      }

      const cursor = await openCursor(identity.turnId, input.currentText)

      return cursor.committedSpans > 0 || Boolean(cursor.halted)
    }
  }
}

/** How long, and from how many words, a played sentence counts as heard in any turn (see hearRecentlyPlayed). */
const RECENT_PLAYED_MS = 3 * 60 * 60_000
/** How far back the shared ledger's played text counts as heard: a rewrite can move last night's
 *  replies into this morning's turn. */
const LEDGER_PLAYED_MS = 24 * 60 * 60_000
const RECENT_PLAYED_MIN_WORDS = 8
/** Opening words a durable turn's text must contain to continue a provisional turn (opensWithin). */
const ORPHAN_MATCH_WORDS = 12
const ORPHAN_MIN_WORDS = 6
/** A turn that has not spoken treats only a run of recently played sentences as moved (see hearRecentlyPlayed). */
const RECENT_RUN_MS = 10 * 60_000

function makeCommit(
  turnId: TurnId,
  span: DeliverySpan,
  status: SpanCommit['status'],
  reason: string | undefined,
  at: number,
  before: readonly string[] = [],
  units: readonly string[] = []
): SpanCommit {
  return {
    ...(before.length ? { before: [...before] } : {}),
    ...(units.length ? { units: [...units] } : {}),
    turnId,
    seq: span.seq,
    text: span.text,
    charRange: span.charRange,
    status,
    reason,
    at,
    spanHash: spanHash(span.text)
  }
}
