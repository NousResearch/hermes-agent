import { describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger, type SpeechLedgerIo } from '../../../electron/speech-ledger'

import { sentenceChunker } from './chunk'
import { createDeliveryCore, type TurnSyncInput } from './core'
import { createLiveTurnGate } from './live-turn-gate'
import { resolveTurnIdentity } from './turn-id'
import type { SinkSpan, SpanAttempt, SpeechSinkPort } from './types'

describe('restart-identity', () => {
  // ---------------------------------------------------------------------------
  // Doubles — the REAL persisted ledger over an in-memory file, a recording sink
  // ---------------------------------------------------------------------------

  /** The in-memory half of `electron/speech-ledger.ts`'s IO port: the "disk" of one boot. */
  function memoryLedgerIo(seed = ''): SpeechLedgerIo & { text: () => string } {
    let text = seed

    return {
      readText: () => {
        if (!text) {
          throw new Error('ENOENT')
        }

        return text
      },
      appendLine: line => {
        text += line
      },
      writeText: next => {
        text = next
      },
      // Wall-clock, so the 7-day prune does not treat a just-committed span (stamped with
      // the core's `Date.now()`) as ancient.
      now: () => Date.now(),
      pruneDays: 7,
      text: () => text
    }
  }

  class RecordingSink implements SpeechSinkPort {
    /** Every span the sink was handed, in order — the "what was spoken" log. */
    plays: SinkSpan[] = []
    /** Per-seq outcome override; the default is a clean start+end. */
    outcome: (span: SinkSpan) => SpanAttempt = () => ({ outcome: 'ended', started: true })

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span)

      return this.outcome(span)
    }

    texts(): string[] {
      return this.plays.map(span => span.text)
    }
  }

  const user = (id: string, rowId?: number): SpokenReplyMessage => ({ id, role: 'user', rowId })
  const assistant = (id: string): SpokenReplyMessage => ({ id, role: 'assistant' })

  const TURN_1 = '1791206124.9630396-106-assistant'
  const MSG_1: SpokenReplyMessage[] = [user('1791206124.9630396-106-user', 106), assistant(TURN_1)]
  // Three lines -> three spans under lineChunker (the core default).
  const TURN_1_TEXT = 'First clip of the reply.\nSecond clip of the reply.\nThird clip of the reply.'

  const input = (sessionId: string): TurnSyncInput => ({
    sessionId,
    messages: MSG_1,
    assistantId: TURN_1,
    currentText: TURN_1_TEXT,
    pending: false
  })

  const NEVER = 'sess-that-never-played'

  describe('a committed turn survives a restart', () => {
    it('across a session change: ONE owning row never yields TWO identities', () => {
      const first = resolveTurnIdentity('uid00001', MSG_1, TURN_1)
      const second = resolveTurnIdentity('uid00002', MSG_1, TURN_1)

      expect(first.deferred).toBe(false)
      expect(second.deferred).toBe(false)
      expect(first.turnId).toBe(second.turnId)
      expect(first.turnId).toBe('turn:106') // the immutable owning row, and nothing else
    })

    it('RESTART: the same turn is NOT re-spoken when the session id has moved', async () => {
      const disk = memoryLedgerIo()

      // ---- BOOT 1 ----------------------------------------------------------
      const sink1 = new RecordingSink()
      const boot1 = createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink1 })

      await boot1.sync(input('sess-boot-1'))

      expect(sink1.texts()).toHaveLength(3) // the turn is heard once, in boot 1

      // ---- BOOT 2: a fresh ledger over the SAME bytes + a fresh core --------
      // This is the restart. The session id is a NEW runtime value, as in production.
      const sink2 = new RecordingSink()
      const boot2 = createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink2 })

      const outcome = await boot2.sync(input('sess-boot-2'))

      expect(sink2.texts()).toEqual([])
      expect(outcome.emittedSpans).toBe(0)
      expect(outcome.unseen).toBe(false)
    })

    it('RESTART mid-turn: only the uncommitted suffix re-speaks (the fix does not over-suppress)', async () => {
      const disk = memoryLedgerIo()

      // ---- BOOT 1: span 0 is heard and committed; span 1 is cut (a crash mid-turn) ----
      const sink1 = new RecordingSink()

      sink1.outcome = span =>
        span.seq === 0 ? { outcome: 'ended', started: true } : { outcome: 'failed', started: true }

      const boot1 = createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink1 })

      await boot1.sync(input('sess-boot-1'))
      expect(sink1.plays[0].seq).toBe(0)

      // ---- BOOT 2 ----------------------------------------------------------
      const sink2 = new RecordingSink()
      const boot2 = createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink2 })

      await boot2.sync(input('sess-boot-2'))

      // The committed prefix is NOT repeated; only the uncommitted tail is emitted.
      expect(sink2.texts()).toEqual(['Second clip of the reply.', 'Third clip of the reply.'])
    })

  })
})

describe('turn-identity-scope', () => {
  class Sink implements SpeechSinkPort {
    plays: SinkSpan[] = []

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span)

      return { outcome: 'ended', started: true }
    }
  }

  const sameRowTurn: SpokenReplyMessage[] = [
    { id: 'u', role: 'user', rowId: 30_000 },
    { id: 'a', role: 'assistant' }
  ]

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

  describe('TurnId identity scope', () => {
    it('row 30000 in two profiles is two turns: both are spoken', async () => {
      const ledger = memoryLedger()
      const researcher = new Sink()
      const tester = new Sink()

      const sync = (scope: string, sink: Sink) =>
        createDeliveryCore({ ledger, sink, chunk: sentenceChunker, identityScope: () => scope }).sync({
          sessionId: 's',
          messages: sameRowTurn,
          assistantId: 'a',
          currentText: 'Hello there.',
          pending: false
        })

      await sync('local/researcher', researcher)
      await sync('local/tester', tester)

      expect(researcher.plays).toHaveLength(1)
      expect(tester.plays).toHaveLength(1)
      expect(researcher.plays[0].turnId).toBe('turn:30000@local/researcher')
    })
  })
})

describe('live-turn-gate', () => {
  const user = (id: string, rowId?: number): SpokenReplyMessage => ({ id, role: 'user', rowId })
  const reply = (id: string): SpokenReplyMessage => ({ id, role: 'assistant' })

  const history = [user('u1', 100), reply('a1'), user('u2', 102), reply('a2')]

  describe('createLiveTurnGate', () => {
    it('reads the newest reply of a session that is merely OPENED, never an older one', () => {
      const gate = createLiveTurnGate(new Map())

      gate.observe('old-session', history)

      expect(gate.admits(history, 'a2', false)).toBe(true)
      expect(gate.admits(history, 'a1', false)).toBe(false)
    })

    it('reads a reply that streams in after the session was opened', () => {
      const gate = createLiveTurnGate(new Map())
      gate.observe('old-session', history)

      const next = [...history, user('u3', 104), reply('a3')]
      gate.observe('old-session', next)

      expect(gate.admits(next, 'a3', true)).toBe(true)
      // ...and keeps reading it once it settles.
      expect(gate.admits(next, 'a3', false)).toBe(true)
    })

    it('reads a reply that arrived complete in one update (never seen pending)', () => {
      const gate = createLiveTurnGate(new Map())
      gate.observe('old-session', history)

      const next = [...history, user('u3', 104), reply('a3')]
      gate.observe('old-session', next)

      expect(gate.admits(next, 'a3', false)).toBe(true)
    })

    it('reads the first reply of a brand-new chat, including after it is given a session id', () => {
      const gate = createLiveTurnGate(new Map())
      const sent = [user('user-1791-abc')]

      gate.observe(null, sent) // optimistic send, no session id and no row id yet

      const answered = [user('user-1791-abc', 7), reply('a1')]
      gate.observe('new-session', answered) // the chat is given its id

      expect(gate.admits(answered, 'a1', false)).toBe(true)
    })

    it('reads a reply still streaming when the session is opened (resume after restart)', () => {
      const gate = createLiveTurnGate(new Map())

      gate.observe('busy-session', history)

      expect(gate.admits(history, 'a2', true)).toBe(true)
    })

    it('re-baselines when switching to another session', () => {
      const gate = createLiveTurnGate(new Map())
      gate.observe('a', [user('u1', 5), reply('r1')])

      const other = [user('v1', 900), reply('s1')]
      gate.observe('b', other)

      expect(gate.admits(other, 's1', false)).toBe(true) // the newest reply of the session switched to
    })

    it('waits for the first non-empty transcript before taking the baseline (hydration)', () => {
      const gate = createLiveTurnGate(new Map())

      gate.observe('old-session', []) // opened, history still loading
      gate.observe('old-session', history)

      expect(gate.admits(history, 'a1', false)).toBe(false)
    })
  })

  describe('switching sessions', () => {
    it('reads the replies that arrived while another session was on screen', () => {
      const memory = new Map()
      const first = createLiveTurnGate(memory)

      first.observe('s1', history)
      first.observe('s2', [user('x1', 500), reply('x2')])

      // Back to s1 in a fresh pane (the composer remounted): two replies arrived meanwhile.
      const back = createLiveTurnGate(memory)
      const missed = [...history, user('u3', 104), reply('a3'), user('u4', 106), reply('a4')]

      back.observe('s1', missed)

      expect(back.admits(missed, 'a3', false)).toBe(true)
      expect(back.admits(missed, 'a4', false)).toBe(true)
      // History from before the session was first opened is still history.
      expect(back.admits(missed, 'a2', false)).toBe(false)
    })
  })

  describe('with unheard replies left alone', () => {
    const stored = (id: string, rowId: number): SpokenReplyMessage => ({ id, role: 'assistant', rowId })
    const opened = [user('u1', 100), stored('a1', 101), user('u2', 102), stored('a2', 103)]
    const quietGate = (memory = new Map()) => createLiveTurnGate(memory, () => false)

    it('treats every reply a chat first loads as history', () => {
      const gate = quietGate()

      gate.observe('s', [])
      gate.observe('s', opened)

      expect(gate.admits(opened, 'a2', false)).toBe(false)

      const next = [...opened, user('u3', 104), stored('a3', 105)]
      gate.observe('s', next)

      expect(gate.admits(next, 'a2', false)).toBe(false)
      expect(gate.admits(next, 'a3', false)).toBe(true)
    })

    it('reads a reply that is still streaming when the chat is opened', () => {
      const gate = quietGate()

      gate.observe('s', opened)

      expect(gate.admits(opened, 'a2', true)).toBe(true)
      expect(gate.admits(opened, 'a2', false)).toBe(true)
    })

    it('leaves out replies that arrived while another session, or another tab, was on screen', () => {
      const missed = [...opened, user('u3', 104), stored('a3', 105)]
      const memory = new Map()

      quietGate(memory).observe('s', opened)
      const back = quietGate(memory)
      back.observe('s', missed)
      expect(back.admits(missed, 'a3', false)).toBe(false)

      const tab = quietGate()
      tab.observe('t', opened)
      tab.observe('t', missed, true)
      tab.observe('t', missed)
      expect(tab.admits(missed, 'a3', false)).toBe(false)
    })
  })

  describe('in-place compaction', () => {
    it('an old turn re-sequenced to a higher row id is still history', () => {
      const gate = createLiveTurnGate(new Map())

      const entry = [
        { ...user('u1', 100), messageUid: 'old' },
        reply('a1'),
        { ...user('u2', 102), messageUid: 'cur' },
        reply('a2')
      ]

      gate.observe('s', entry)

      // The compaction copied both turns to fresh, higher ids (same uids) and a new turn arrived.
      const after = [
        ...entry,
        { ...user('u1-copy', 300), messageUid: 'old' },
        reply('a1-copy'),
        { ...user('u3', 302), messageUid: 'new' },
        reply('a3')
      ]

      gate.observe('s', after)

      expect(gate.admits(after, 'a1-copy', false)).toBe(false)
      expect(gate.admits(after, 'a3', false)).toBe(true)
    })
  })
})
