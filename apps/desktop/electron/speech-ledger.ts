/**
 * SpeechLedger — the persisted, append-only record of what read-aloud has said. The MAIN process is
 * its single writer.
 *
 * No `import 'electron'`, so the load/commit/restart path unit-tests on its own; speech-ipc.ts
 * injects the file path and the fs calls.
 *
 *   {"t":"span"}  a span was consumed (the cursor)
 *   {"t":"bind"}  a provisional turn id became its durable one
 *   {"t":"halt"}  the turn is retired (Stop, or another speech lane owns it)
 *
 * Every row is appended and fsynced, and the file is replayed on construction. Losing a `bind` would
 * leave a turn's spans under its old id and read the whole turn again, so it is as durable as a span.
 *
 * The rows hold reply text in plain text; a turn is dropped `pruneDays` after it last spoke.
 *
 * A CLAIM decides who speaks a turn, never what has been spoken. It expires, so a window that died
 * holding one does not block the turn; its owner renews it on every call.
 */

// The ledger's own type surface. Kept local (not imported from src/) so the
// `electron` tsconfig project stays self-contained — the shapes are structurally
// identical to `src/lib/speech-delivery/types.ts`, so the renderer's SpeechLedger
// interface accepts this implementation without a shared import.
export type TurnId = string

export interface LedgerCursor {
  committedSpans: number
  committedCharEnd: number
  /** The highest committed span — where audio stopped (see src/lib/speech-delivery/types.ts). */
  lastCommitted?: { text: string; charRange: { start: number; end: number } }
  /** Played spans' text, in order (see src/lib/speech-delivery/types.ts). */
  spokenText?: string
  /** Everything this turn has CONSUMED — played, skipped (already heard, or silenced by a Stop)
   *  and failed spans, in seq order. The content-cursor core decides what to say next from this
   *  alone: text in it is never selected again, whatever layout the turn is rebuilt into. */
  heardText?: string
  /** See src/lib/speech-delivery/types.ts. */
  heardSpans?: HeardSpan[]
  /** The turn is retired (a durable `halt` row): never re-driven, even after a restart. */
  halted?: boolean
}

/** `skipped`: every sentence of the span had already been spoken in this turn (a rebuilt
 *  transcript repeating itself) — the cursor advances, nothing is played. */
export type SpanStatus = 'played' | 'failed' | 'skipped'

export interface SpanCommit {
  turnId: TurnId
  seq: number
  spanHash: string
  charRange: { start: number; end: number }
  text: string
  status: SpanStatus
  reason?: string
  at: number
  /** The heard words just ahead of this span in the turn's text at commit time. */
  before?: string[]
  /** Ids of the units this span consumed. */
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
  commit(entry: SpanCommit): Promise<void>
  bind(pendingTurnId: TurnId, turnId: TurnId): Promise<void>
  claim(turnId: TurnId, windowId: string): Promise<boolean>
  /** Give up `windowId`'s claim on one turn, or on every turn when none is named (its page is gone). */
  release?(windowId: string, turnId?: TurnId): Promise<void>
  /** Retire this turn, durably: a retired turn is not re-spoken after a restart. */
  halt(turnId: TurnId): Promise<void>
  /** Provisional (`live-`) turns never bound to a durable id that spoke within `withinMs`. */
  orphans?(withinMs: number): Promise<OrphanTurn[]>
  /** Spans played within `withinMs`, in every turn: what the listener heard lately, whichever pane read it. */
  played?(withinMs: number): Promise<PlayedSpan[]>
}

/** One played span, for the moved-text check (see `SpeechLedger.played`). */
export interface PlayedSpan {
  turnId: TurnId
  seq: number
  text: string
  at: number
  sessionId?: string
}

/** A provisional turn whose durable id never arrived in the process that spoke it (a restart
 *  mid-turn lost the in-memory live->durable carry). `firstText` is its first played span. */
export interface OrphanTurn {
  turnId: TurnId
  firstText: string
  at: number
}

export interface SpeechLedgerIo {
  /** Raw file text. Throws when absent — treated as an empty ledger. */
  readText: () => string
  /** Append one newline-terminated JSON line and FLUSH it to disk (fsync). The
   *  durability clause for both span commits and the `bind` re-point. */
  appendLine: (line: string) => void
  /** Rewrite the whole file (startup prune only). */
  writeText: (text: string) => void
  now?: () => number
  /** Drop turns that last spoke more than this many days ago, on startup. 0 keeps the file forever. */
  pruneDays?: number
  /** How long a claim survives without renewal before another window may take the turn. */
  claimTtlMs?: number
  warn?: (message: string) => void
}

type SpanRecord = SpanCommit & { t: 'span' }
type BindRecord = { t: 'bind'; pendingTurnId: TurnId; turnId: TurnId; at: number }
/** A durable Stop, replayed on start so a fresh process cannot read a turn the user silenced. */
type HaltRecord = { t: 'halt'; turnId: TurnId; at: number }
type LedgerRecord = SpanRecord | BindRecord | HaltRecord

const DEFAULT_PRUNE_DAYS = 7
const DAY_MS = 24 * 60 * 60 * 1000
/** A claim held by a window that died expires after this crash backstop. */
const DEFAULT_CLAIM_TTL_MS = 120_000

export interface SpeechLedgerHandle extends SpeechLedger {
  /** Test/debug: the number of committed spans held. */
  size: () => number
  /** The turn ids currently held (for prune/forensics). */
  turnIds: () => TurnId[]
}

const isFiniteNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

/** A span row every reader can trust: `cursor` reads `charRange.end`, prune reads `at`. */
const isSpanCommit = (value: unknown): value is SpanCommit => {
  const entry = value as Partial<SpanCommit> | null

  return (
    typeof entry === 'object' &&
    entry !== null &&
    typeof entry.turnId === 'string' &&
    typeof entry.text === 'string' &&
    isFiniteNumber(entry.seq) &&
    isFiniteNumber(entry.at) &&
    isFiniteNumber(entry.charRange?.start) &&
    isFiniteNumber(entry.charRange?.end) &&
    (entry.status === 'played' || entry.status === 'failed' || entry.status === 'skipped')
  )
}

const isLedgerRecord = (value: unknown): value is LedgerRecord => {
  const record = value as { t?: unknown; turnId?: unknown; pendingTurnId?: unknown } | null

  if (typeof record !== 'object' || record === null || typeof record.turnId !== 'string') {
    return false
  }

  return (
    (record.t === 'span' && isSpanCommit(record)) ||
    (record.t === 'bind' && typeof record.pendingTurnId === 'string') ||
    record.t === 'halt'
  )
}

function readOrEmpty(io: SpeechLedgerIo): string {
  try {
    return io.readText()
  } catch {
    return ''
  }
}

export function createSpeechLedger(io: SpeechLedgerIo): SpeechLedgerHandle {
  const now = io.now ?? (() => Date.now())
  const claimTtlMs = io.claimTtlMs ?? DEFAULT_CLAIM_TTL_MS

  // turnId -> seq -> commit
  const spans = new Map<TurnId, Map<number, SpanCommit>>()
  const claims = new Map<TurnId, { windowId: string; at: number }>()
  /** Retired turns (see HaltRecord). */
  const halted = new Set<TurnId>()
  /** pending TurnId -> durable TurnId, recorded so a later span written under the pending
   *  id still lands on the durable cursor (order-independent replay). */
  const aliases = new Map<TurnId, TurnId>()

  const resolveAlias = (turnId: TurnId): TurnId => {
    let current = turnId
    let guard = 0

    while (aliases.has(current) && guard < 64) {
      current = aliases.get(current) as TurnId
      guard += 1
    }

    return current
  }

  const applySpan = (record: SpanCommit): void => {
    const turnId = resolveAlias(record.turnId)
    let forTurn = spans.get(turnId)

    if (!forTurn) {
      forTurn = new Map()
      spans.set(turnId, forTurn)
    }

    // (turnId, seq) is unique — a repeat is dropped, not re-applied.
    if (!forTurn.has(record.seq)) {
      forTurn.set(record.seq, { ...record, turnId })
    }
  }

  const applyBind = (pendingTurnId: TurnId, turnId: TurnId): void => {
    // Record the alias FIRST: a span under the pending id appearing later in the file
    // (or after this call) still lands on the durable cursor.
    aliases.set(pendingTurnId, turnId)

    // A Stop belongs to the turn, not to the id it wore: left behind, the durable id reads
    // un-halted and the stopped turn is read again from its first clip.
    if (halted.delete(pendingTurnId)) {
      halted.add(turnId)
    }

    // The claim moves even when nothing is committed yet: a turn often gains its durable id while
    // its first clip plays, and a dropped claim lets a second window read the same reply. A
    // window that already holds the durable id keeps it.
    const claim = claims.get(pendingTurnId)
    const holder = claims.get(turnId)

    claims.delete(pendingTurnId)

    if (claim && (!holder || now() - holder.at >= claimTtlMs)) {
      claims.set(turnId, claim)
    }

    const moved = spans.get(pendingTurnId)

    if (!moved) {
      return
    }

    spans.delete(pendingTurnId)

    for (const record of moved.values()) {
      applySpan({ ...record, turnId })
    }
  }

  const parse = (text: string): LedgerRecord[] => {
    const records: LedgerRecord[] = []

    for (const line of text.split('\n')) {
      const trimmed = line.trim()

      if (!trimmed) {
        continue
      }

      try {
        const parsed: unknown = JSON.parse(trimmed)

        if (isLedgerRecord(parsed)) {
          records.push(parsed)
        } else {
          // One row without its fields would otherwise throw on every later read of its turn.
          io.warn?.(`speech-ledger: dropped malformed row (${trimmed.length} bytes)`)
        }
      } catch {
        // A torn final line (crash mid-append) is dropped, not fatal: everything before
        // it is a complete decision we can trust.
        io.warn?.(`speech-ledger: dropped unparseable line (${trimmed.length} bytes)`)
      }
    }

    return records
  }

  // ---- startup: load + prune -------------------------------------------------
  const records = parse(readOrEmpty(io))

  for (const record of records) {
    if (record.t === 'bind') {
      applyBind(record.pendingTurnId, record.turnId)
    } else if (record.t === 'halt') {
      halted.add(resolveAlias(record.turnId))
    } else {
      applySpan(record)
    }
  }

  const pruneDays = io.pruneDays ?? DEFAULT_PRUNE_DAYS

  if (pruneDays > 0 && records.length > 0) {
    const cutoff = now() - pruneDays * DAY_MS
    let dropped = 0

    for (const [turnId, forTurn] of spans) {
      const newest = Math.max(...[...forTurn.values()].map(r => r.at))

      if (newest < cutoff) {
        spans.delete(turnId)
        claims.delete(turnId)
        halted.delete(turnId)
        dropped += 1
      }
    }

    // A bind or halt row outlives its turn's spans only while it is recent: a bind may still
    // receive a span under its pending id, and a halt may retire a turn that has not spoken yet.
    // Rows are matched through the alias, because a halt written under a pending id belongs to
    // the durable turn once bound.
    const keep = (record: BindRecord | HaltRecord): boolean =>
      (record.at ?? 0) >= cutoff || spans.has(resolveAlias(record.turnId))

    const stale = records.filter(record => record.t !== 'span' && !keep(record)).length

    if (dropped > 0 || stale > 0) {
      const surviving: LedgerRecord[] = records.filter(
        (record): record is BindRecord | HaltRecord => record.t !== 'span' && keep(record)
      )

      halted.clear()

      for (const record of surviving) {
        if (record.t === 'halt') {
          halted.add(resolveAlias(record.turnId))
        }
      }

      for (const forTurn of spans.values()) {
        for (const record of forTurn.values()) {
          surviving.push({ ...record, t: 'span' })
        }
      }

      try {
        io.writeText(surviving.map(record => JSON.stringify(record)).join('\n') + (surviving.length ? '\n' : ''))
      } catch (error) {
        // A full or read-only disk must not stop the app from starting; the next start prunes again.
        io.warn?.(`speech-ledger: prune not saved (${error instanceof Error ? error.message : String(error)})`)
      }
    }
  }

  const append = (record: LedgerRecord): void => {
    io.appendLine(`${JSON.stringify(record)}\n`)
  }

  return {
    async cursor(turnId) {
      // A pending placeholder is deliberately NOT alias-resolved: it reads empty once bound, since a
      // later turn may wear the same index. A durable id resolves exactly as `commit` resolves it, or
      // a row id bound to its uid would read a zero cursor while its spans land on the uid.
      const key = turnId.startsWith('turn:pending:') ? turnId : resolveAlias(turnId)
      const forTurn = spans.get(key)
      const haltedForTurn = halted.has(resolveAlias(turnId)) || undefined

      if (!forTurn || forTurn.size === 0) {
        return { committedSpans: 0, committedCharEnd: 0, halted: haltedForTurn } satisfies LedgerCursor
      }

      const last = [...forTurn.values()].reduce((a, b) => (b.charRange.end > a.charRange.end ? b : a))

      const spokenText = [...forTurn.values()]
        .filter(record => record.status === 'played')
        .sort((a, b) => a.seq - b.seq)
        .map(record => record.text)
        .join(' ')

      const heardText = [...forTurn.values()]
        .sort((a, b) => a.seq - b.seq)
        .map(record => record.text)
        .join(' ')

      const heardSpans = [...forTurn.values()]
        .sort((a, b) => a.seq - b.seq)
        .map(record => ({ text: record.text, before: record.before, units: record.units }))

      return {
        heardText,
        heardSpans,
        committedSpans: forTurn.size,
        committedCharEnd: last.charRange.end,
        lastCommitted: { text: last.text, charRange: last.charRange },
        spokenText,
        halted: haltedForTurn
      }
    },

    async commit(entry) {
      // The entry crosses IPC from the renderer: its shape is checked here, not assumed.
      if (!isSpanCommit(entry)) {
        io.warn?.('speech-ledger: dropped malformed span commit')

        return
      }

      const turnId = resolveAlias(entry.turnId)
      const forTurn = spans.get(turnId)

      if (forTurn?.has(entry.seq)) {
        return
      }

      applySpan({ ...entry, turnId })
      append({ ...entry, turnId, t: 'span' })
    },

    async bind(pendingTurnId, turnId) {
      if (pendingTurnId === turnId || resolveAlias(pendingTurnId) === turnId) {
        return
      }

      applyBind(pendingTurnId, turnId)
      append({ t: 'bind', pendingTurnId, turnId, at: now() })
    },

    async halt(turnId) {
      const key = resolveAlias(turnId)

      if (halted.has(key)) {
        return
      }

      halted.add(key)
      append({ t: 'halt', turnId: key, at: now() })
    },

    async orphans(withinMs) {
      const since = now() - withinMs
      const found: OrphanTurn[] = []

      // A bound live id was moved off `spans` by applyBind, so every live key left is unbound.
      for (const [turnId, forTurn] of spans) {
        if (!turnId.startsWith('turn:live-')) {
          continue
        }

        const records = [...forTurn.values()].sort((a, b) => a.seq - b.seq)
        const first = records.find(record => record.status === 'played')
        const at = Math.max(...records.map(record => record.at))

        if (first && at >= since) {
          found.push({ turnId, firstText: first.text, at })
        }
      }

      return found.sort((a, b) => b.at - a.at)
    },

    async played(withinMs) {
      const since = now() - withinMs
      const found: PlayedSpan[] = []

      for (const [turnId, forTurn] of spans) {
        for (const record of forTurn.values()) {
          if (record.status === 'played' && record.at >= since) {
            found.push({ turnId, seq: record.seq, text: record.text, at: record.at, sessionId: record.sessionId })
          }
        }
      }

      return found
    },

    async claim(turnId, windowId) {
      const key = resolveAlias(turnId)
      const at = now()
      const current = claims.get(key)

      if (current && current.windowId !== windowId && at - current.at < claimTtlMs) {
        return false
      }

      // Free, ours (renewal), or its holder went silent past the TTL: take it.
      claims.set(key, { windowId, at })

      return true
    },

    async release(windowId, turnId) {
      for (const key of turnId === undefined ? [...claims.keys()] : [resolveAlias(turnId)]) {
        if (claims.get(key)?.windowId === windowId) {
          claims.delete(key)
        }
      }
    },

    size: () => [...spans.values()].reduce((n, forTurn) => n + forTurn.size, 0),
    turnIds: () => [...spans.keys()]
  }
}
