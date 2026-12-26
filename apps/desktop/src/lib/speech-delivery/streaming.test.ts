import { beforeEach, describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { sentenceChunker } from './chunk'
import type { DeliverySpan, SpanChunker } from './chunk'
import { createDeliveryCore, type TurnSyncInput } from './core'
import type { LedgerCursor, SinkSpan, SpanAttempt, SpanCommit, SpeechLedger, SpeechSinkPort, TurnId } from './types'

describe('streaming-lookahead', () => {
  /** Complete sentences only while streaming; everything when final. One span per sentence. */
  const perSentence: SpanChunker = (text, startSeq, charBase, opts) =>
    spansOf(text, startSeq, charBase, opts?.final ?? true, false)

  /** Same cuts, but every complete sentence available is MERGED into one span (like the real
   *  continuous chunker), so a span boundary depends on how much text had arrived. */
  const merging: SpanChunker = (text, startSeq, charBase, opts) =>
    spansOf(text, startSeq, charBase, opts?.final ?? true, true)

  function spansOf(text: string, startSeq: number, charBase: number, final: boolean, merge: boolean): DeliverySpan[] {
    const cuts: number[] = []

    for (let at = text.indexOf('. '); at >= 0; at = text.indexOf('. ', at + 1)) {
      cuts.push(at + 2)
    }

    if (final && (cuts.at(-1) ?? 0) < text.length) {
      cuts.push(text.length)
    }

    const ends = merge && cuts.length ? [cuts.at(-1)!] : cuts
    let start = 0

    return ends.map((end, index) => {
      const span = {
        text: text.slice(start, end),
        seq: startSeq + index,
        charRange: { start: charBase + start, end: charBase + end }
      }

      start = end

      return span
    })
  }

  class Sink implements SpeechSinkPort {
    plays: SinkSpan[] = []
    prefetched: SinkSpan[] = []
    private finish: Array<() => void> = []

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span)
      await new Promise<void>(resolve => this.finish.push(resolve))

      return { outcome: 'ended', started: true }
    }

    prefetchSpan(span: SinkSpan): void {
      this.prefetched.push(span)
    }

    /** End the clip that is currently playing. */
    endClip(): void {
      this.finish.shift()?.()
    }
  }

  function memoryLedger() {
    let text = ''

    return createSpeechLedger({
      readText: () => text,
      appendLine: line => {
        text += line
      },
      writeText: next => {
        text = next
      },
      pruneDays: 0
    })
  }

  const messages: SpokenReplyMessage[] = [
    { id: 'u', role: 'user', rowId: 77 },
    { id: 'a', role: 'assistant' }
  ]

  const input = (currentText: string, pending = true): TurnSyncInput => ({
    sessionId: 's',
    messages,
    assistantId: 'a',
    currentText,
    pending
  })

  const tick = () => new Promise(resolve => setTimeout(resolve, 0))

  async function until(cond: () => boolean): Promise<void> {
    for (let i = 0; i < 100 && !cond(); i += 1) {
      await tick()
    }
  }

  describe('streaming lookahead', () => {
    it('prefetches the next clip as soon as its text arrives, while the current one plays', async () => {
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: memoryLedger(), sink, chunk: perSentence })

      const syncing = core.sync(input('One is first. '))
      await until(() => sink.plays.length === 1)

      core.lookahead(input('One is first. Two follows. '))

      // Warmed while clip 0 is still playing — not after it ends.
      expect(sink.prefetched.map(span => [span.seq, span.text])).toEqual([[1, 'Two follows. ']])

      sink.endClip()
      await until(() => sink.plays.length === 2)
      // The same sync plays the new clip next, no new tick needed.
      expect(sink.plays[1].text).toBe('Two follows. ')

      sink.endClip()
      await syncing
    })

    it('plays the prefetched clip with the exact boundary that was warmed', async () => {
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: memoryLedger(), sink, chunk: merging })

      const syncing = core.sync(input('One is first. '))
      await until(() => sink.plays.length === 1)

      core.lookahead(input('One is first. Two follows. '))
      // More text lands before clip 0 ends; re-chunking now would merge it into clip 1.
      core.lookahead(input('One is first. Two follows. Three ends it. '))

      sink.endClip()
      await until(() => sink.plays.length === 2)
      expect(sink.plays[1].text).toBe(sink.prefetched[0].text)

      sink.endClip()
      await until(() => sink.plays.length === 3)
      expect(sink.plays[2].text).toBe('Three ends it. ')

      sink.endClip()
      await syncing
    })

    it('does nothing for a turn that is not playing', () => {
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: memoryLedger(), sink, chunk: perSentence })

      core.lookahead(input('One is first. Two follows. '))

      expect(sink.prefetched).toEqual([])
    })
  })
})

describe('prefetch-lane', () => {
  // ---------------------------------------------------------------------------
  // Doubles
  // ---------------------------------------------------------------------------

  class Ledger implements SpeechLedger {
    rows: SpanCommit[] = []
    private seen = new Set<string>()
    private claims = new Map<TurnId, string>()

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
      const key = `${entry.turnId}|${entry.seq}`

      if (this.seen.has(key)) {
        return
      }

      this.seen.add(key)
      this.rows.push({ ...entry })
    }

    async bind(pendingTurnId: TurnId, turnId: TurnId): Promise<void> {
      for (const row of this.rows) {
        if (row.turnId === pendingTurnId) {
          row.turnId = turnId
        }
      }

      this.seen = new Set(this.rows.map(r => `${r.turnId}|${r.seq}`))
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
  }

  interface ManualPlay {
    span: SinkSpan
    resolve: (attempt: SpanAttempt) => void
  }

  /** A sink whose `playSpan` is resolved BY HAND, so "still playing" is observable. */
  class PrefetchSink implements SpeechSinkPort {
    events: string[] = []
    discards: TurnId[] = []
    pending: ManualPlay[] = []

    prefetchSpan(span: SinkSpan): void {
      this.events.push(`prefetch:${span.seq}`)
    }

    discardPrefetched(turnId: TurnId): void {
      this.discards.push(turnId)
      this.events.push(`discard:${turnId}`)
    }

    playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.events.push(`play:${span.seq}`)

      return new Promise<SpanAttempt>(resolve => {
        this.pending.push({ resolve, span })
      })
    }

    /** Finish the in-flight clip. A barged clip still resolves `ended` (it was emitted). */
    finishInFlight(outcome: 'ended' | 'failed' = 'ended'): void {
      this.pending.shift()?.resolve({ outcome, started: true })
    }
  }

  /** The additive check: a sink with NO prefetch port at all. */
  class PlainSink implements SpeechSinkPort {
    seqs: number[] = []

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.seqs.push(span.seq)

      return { outcome: 'ended', started: true }
    }
  }

  // ---------------------------------------------------------------------------
  // Fixtures
  // ---------------------------------------------------------------------------

  const user = (id: string, rowId?: number): SpokenReplyMessage => ({ id, role: 'user', rowId })
  const assistant = (id: string): SpokenReplyMessage => ({ id, role: 'assistant' })

  const USER_DURABLE = '1791206124.9630396-106-user'
  const TURN_1 = '1791206124.9630396-106-assistant'

  // Three lines -> three spans under lineChunker (the core default).
  const TURN_1_TEXT = 'First clip of the reply.\nSecond clip of the reply.\nThird clip of the reply.'
  const MSG_1: SpokenReplyMessage[] = [user(USER_DURABLE, 106), assistant(TURN_1)]

  const input1 = (): TurnSyncInput => ({
    assistantId: TURN_1,
    currentText: TURN_1_TEXT,
    messages: MSG_1,
    pending: false,
    sessionId: 'sess-1'
  })

  const halt = { token: 0 }
  const flush = () => new Promise(resolve => setTimeout(resolve, 0))

  describe('the core warms span N+1 while span N plays', () => {
    beforeEach(() => {
      halt.token = 0
    })

    it('issues the prefetch for span 1 while span 0 is STILL playing (ordering)', async () => {
      const ledger = new Ledger()
      const sink = new PrefetchSink()
      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      const running = core.sync(input1())
      await flush()

      // Span 0 is in flight (not yet resolved) and span 1's synthesis was ALREADY started —
      // the core issues the prefetch for N+1 before it even begins playing N, so the warm-up
      // overlaps N's whole playback instead of being deferred until N settles.
      expect(sink.pending).toHaveLength(1)
      expect(sink.events.slice(0, 2)).toEqual(['prefetch:1', 'play:0'])

      // Finish span 0: the core advances, warms span 2, then plays span 1.
      sink.finishInFlight('ended')
      await flush()

      expect(sink.events.slice(0, 4)).toEqual(['prefetch:1', 'play:0', 'prefetch:2', 'play:1'])

      sink.finishInFlight('ended')
      await flush()
      sink.finishInFlight('ended')
      await running

      // Every span committed as played, in order — the lane changed nothing about the contract.
      expect(ledger.rows.map(r => r.seq)).toEqual([0, 1, 2])
      expect(ledger.rows.every(r => r.status === 'played')).toBe(true)
    })

    it('DISCARDED != PLAYED — a halted turn drops the queued prefetch and never commits it', async () => {
      const ledger = new Ledger()
      const sink = new PrefetchSink()
      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      const running = core.sync(input1())
      await flush()

      // Span 0 plays and commits; the core then warms span 2 and starts span 1.
      sink.finishInFlight('ended')
      await flush()
      expect(sink.events.slice(0, 4)).toEqual(['prefetch:1', 'play:0', 'prefetch:2', 'play:1'])

      halt.token += 1
      sink.finishInFlight('ended') // the barged clip still resolves `ended`
      await running

      // Span 1 was CUT -> uncommitted. The prefetched span 2 is DISCARDED, never played,
      // never committed: a discarded prefetch must not reach the ledger as PLAYED.
      expect(ledger.rows.map(r => r.seq)).toEqual([0])
      expect(ledger.rows.some(r => r.seq === 2)).toBe(false)
      expect(sink.discards).toEqual([`turn:106`])
      expect(sink.events).not.toContain('play:2')
    })

    it('the prefetch port is OPTIONAL — a sink without it still plays the whole turn', async () => {
      const ledger = new Ledger()
      const sink = new PlainSink()
      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      await core.sync(input1())

      expect(sink.seqs).toEqual([0, 1, 2])
      expect(ledger.rows.map(r => r.seq)).toEqual([0, 1, 2])
    })
  })
})

describe('lane-ownership', () => {
  /** The production ledger over an in-memory "file", so a second ledger can re-read it. */
  function memoryFile(options: { now?: () => number; claimTtlMs?: number } = {}) {
    let text = ''

    const open = () =>
      createSpeechLedger({
        readText: () => text,
        appendLine: line => {
          text += line
        },
        writeText: next => {
          text = next
        },
        pruneDays: 0,
        ...options
      })

    return { open, text: () => text }
  }

  class Sink implements SpeechSinkPort {
    plays: SinkSpan[] = []

    constructor(
      private readonly attempt: (span: SinkSpan) => Promise<SpanAttempt> = async () => ({
        outcome: 'ended',
        started: true
      })
    ) {}

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span)

      return this.attempt(span)
    }
  }

  const messages: SpokenReplyMessage[] = [
    { id: 'u1', role: 'user', rowId: 501 },
    { id: 'a1', role: 'assistant' }
  ]

  const input = (text: string, pending = false): TurnSyncInput => ({
    sessionId: 'session-1',
    messages,
    assistantId: 'a1',
    currentText: text,
    pending
  })

  const REPLY = 'First sentence here. Second sentence here. Third sentence here.'

  describe('lane ownership', () => {
    it('a turn retired by Stop stays silent for a FRESH core over the same ledger file', async () => {
      const file = memoryFile()
      let token = 0

      const sink = new Sink(async () => {
        token += 1 // the user presses Stop during the first clip

        return { outcome: 'ended', started: true }
      })

      await createDeliveryCore({ ledger: file.open(), sink, chunk: sentenceChunker, haltToken: () => token }).sync(
        input(REPLY)
      )
      expect(sink.plays).toHaveLength(1)

      const restarted = new Sink()

      const outcome = await createDeliveryCore({ ledger: file.open(), sink: restarted, chunk: sentenceChunker }).sync(
        input(REPLY)
      )

      expect(restarted.plays).toHaveLength(0)
      expect(outcome.emittedSpans).toBe(0)
    })

    it('yields a turn another lane owns: nothing plays, and the turn is retired durably', async () => {
      const file = memoryFile()
      const sink = new Sink()

      await createDeliveryCore({ ledger: file.open(), sink, chunk: sentenceChunker, yieldTurn: () => true }).sync(
        input(REPLY)
      )
      expect(sink.plays).toHaveLength(0)

      // The conversation lane spoke it; read-aloud must not pick it up later either.
      const later = new Sink()
      await createDeliveryCore({ ledger: file.open(), sink: later, chunk: sentenceChunker }).sync(input(REPLY))
      expect(later.plays).toHaveLength(0)
    })

    it('stops handing out spans the moment another lane takes the turn mid-reply', async () => {
      const file = memoryFile()
      let conversationActive = false

      const sink = new Sink(async () => {
        conversationActive = true // voice conversation starts while clip 0 plays

        return { outcome: 'ended', started: true }
      })

      await createDeliveryCore({
        ledger: file.open(),
        sink,
        chunk: sentenceChunker,
        yieldTurn: () => conversationActive
      }).sync(input(REPLY))

      expect(sink.plays.map(span => span.seq)).toEqual([0])
    })

    it('an external interruption is neither retried nor committed FAILED', async () => {
      const file = memoryFile()
      const sink = new Sink(async () => ({ outcome: 'interrupted', started: false }))
      const alerts: string[] = []

      await createDeliveryCore({
        ledger: file.open(),
        sink,
        chunk: sentenceChunker,
        alert: alert => alerts.push(alert.reason)
      }).sync(input(REPLY))

      expect(sink.plays).toHaveLength(1)
      expect(alerts).toEqual([])
      expect(file.text()).not.toContain('"status":"failed"')
    })

    it('a Stop that lands while the core is still reading the cursor silences the turn', async () => {
      const file = memoryFile()
      const ledger = file.open()
      let token = 0

      const slowCursor: typeof ledger = {
        ...ledger,
        cursor: async turnId => {
          token += 1 // Stop pressed during the cursor IPC round-trip

          return ledger.cursor(turnId)
        }
      }

      const sink = new Sink()

      await createDeliveryCore({ ledger: slowCursor, sink, chunk: sentenceChunker, haltToken: () => token }).sync(
        input(REPLY)
      )

      expect(sink.plays).toHaveLength(0)
    })

    it('the owning window renews its claim, so a peer cannot take a long turn mid-reply', async () => {
      let clock = 0
      const file = memoryFile({ now: () => clock, claimTtlMs: 1_000 })
      const shared = file.open()
      const peerPlays: number[] = []

      const peer = createDeliveryCore({
        ledger: shared,
        sink: new Sink(async span => {
          peerPlays.push(span.seq)

          return { outcome: 'ended', started: true }
        }),
        chunk: sentenceChunker,
        windowId: 'peer'
      })

      const owner = createDeliveryCore({
        ledger: shared,
        sink: new Sink(async span => {
          clock += 900 // each clip takes most of the TTL

          if (span.seq === 1) {
            await peer.sync(input(REPLY)) // the peer window ticks mid-turn
          }

          return { outcome: 'ended', started: true }
        }),
        chunk: sentenceChunker,
        windowId: 'owner'
      })

      await owner.sync(input(REPLY))

      expect(peerPlays).toEqual([])
    })
  })
})
