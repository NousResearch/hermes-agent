import { beforeEach, describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { sentenceChunker } from './chunk'
import { createDeliveryCore, type StopMode } from './core'
import type { TurnSyncInput } from './core'
import type { LedgerCursor, SinkSpan, SpanAttempt, SpanCommit, SpeechLedger, SpeechSinkPort, TurnId } from './types'

describe('stop-mode', () => {
  const messages: SpokenReplyMessage[] = [
    { id: 'u1', role: 'user', rowId: 500 },
    { id: 'a1', role: 'assistant' }
  ]

  const A = 'Looking at the log from your test run now. The second hop never reached the relay.'
  const A_MORE = ' Checking the relay timeout next.'
  const B = 'The fix is deployed and the gate passed.'

  function harness(stopMode: StopMode | undefined) {
    let text = ''

    const ledger = createSpeechLedger({
      readText: () => text,
      appendLine: line => {
        text += line
      },
      writeText: next => {
        text = next
      },
      pruneDays: 0
    })

    let halt = 0
    let pressStopOnNextPlay = false
    const plays: string[] = []

    const sink: SpeechSinkPort = {
      playSpan: async (span: SinkSpan): Promise<SpanAttempt> => {
        plays.push(span.text)

        if (pressStopOnNextPlay) {
          pressStopOnNextPlay = false
          halt += 1

          return { outcome: 'interrupted', started: true }
        }

        return { outcome: 'ended', started: true }
      }
    }

    const core = createDeliveryCore({
      ledger,
      sink,
      chunk: sentenceChunker,
      haltToken: () => halt,
      ...(stopMode ? { stopMode: () => stopMode } : {})
    })

    const sync = (currentText: string, segmentStarts: number[], pending = false) =>
      core.sync({ sessionId: 's1', messages, assistantId: 'a1', currentText, pending, segmentStarts })

    return {
      plays,
      sync,
      stopDuringNextClip: () => {
        pressStopOnNextPlay = true
      }
    }
  }

  describe("Stop mode 'current'", () => {
    it('silences what was known at the Stop, then reads a reply message that starts later', async () => {
      const h = harness('current')

      h.stopDuringNextClip()
      await h.sync(A, [0], true)
      // The first sentence started and was stopped; the second is never played.
      expect(h.plays).toEqual(['Looking at the log from your test run now.'])

      // The stopped message keeps streaming: still silent.
      await h.sync(A + A_MORE, [0], true)
      expect(h.plays).toHaveLength(1)

      // A NEW reply message after the Stop is read.
      const joined = `${A}${A_MORE}\n\n${B}`
      await h.sync(joined, [0, A.length + A_MORE.length + 2], false)
      expect(h.plays).toEqual(['Looking at the log from your test run now.', B])
    })

    it('without message boundaries it skips the text known at the Stop and reads what comes after', async () => {
      const h = harness('current')

      h.stopDuringNextClip()
      await h.sync(A, [], true)
      await h.sync(`${A} ${B}`, [], false)

      expect(h.plays).toEqual(['Looking at the log from your test run now.', B])
    })
  })

  describe("Stop mode 'turn' (the default)", () => {
    it('silences the rest of the turn, including later reply messages', async () => {
      const h = harness(undefined)

      h.stopDuringNextClip()
      await h.sync(A, [0], true)
      await h.sync(`${A}${A_MORE}\n\n${B}`, [0, A.length + A_MORE.length + 2], false)

      expect(h.plays).toEqual(['Looking at the log from your test run now.'])
    })
  })

  describe('the turn collector reports where each reply message starts', () => {
    it('starts line up with the joined text', async () => {
      const { selectTurnToSpeak, textPart } = await import('@/lib/chat-messages')

      const speech = selectTurnToSpeak(
        [
          { id: 'u1', role: 'user', rowId: 1, parts: [textPart('go')] },
          { id: 'a1', role: 'assistant', parts: [textPart(A)] },
          { id: 'a2', role: 'assistant', parts: [textPart(B)] }
        ],
        null
      )!

      expect(speech.starts).toEqual([0, A.length + 2])
      expect(speech.text.slice(speech.starts![1])).toBe(B)
    })
  })

  describe('the Stop setting', () => {
    it("defaults to 'current' and remembers a change", async () => {
      const { $readAloudStopMode, setReadAloudStopMode } = await import('@/store/read-aloud-stop')

      expect($readAloudStopMode.get()).toBe('current')
      setReadAloudStopMode('turn')
      expect($readAloudStopMode.get()).toBe('turn')
      setReadAloudStopMode('current')
    })
  })
})

describe('stop-terminal', () => {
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
  }

  interface Play {
    turnId: TurnId
    seq: number
  }

  class Sink implements SpeechSinkPort {
    plays: Play[] = []
    /** Fired the instant a span is handed to the sink — the point a Stop can land. */
    onPlay: ((span: SinkSpan) => void) | null = null

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push({ turnId: span.turnId, seq: span.seq })
      this.onPlay?.(span)

      // A barged clip still resolves `ended` (it was emitted) — exactly the behaviour that
      // used to make the core advance. Playback itself is out of scope here.
      return { outcome: 'ended', started: true }
    }

    count(seq: number, turnId?: TurnId): number {
      return this.plays.filter(p => p.seq === seq && (turnId === undefined || p.turnId === turnId)).length
    }
  }

  // ---------------------------------------------------------------------------
  // Fixtures
  // ---------------------------------------------------------------------------

  const user = (id: string, rowId?: number): SpokenReplyMessage => ({ id, role: 'user', rowId })
  const assistant = (id: string): SpokenReplyMessage => ({ id, role: 'assistant' })

  const USER_DURABLE = '1791206124.9630396-106-user'
  const TURN_1 = '1791206124.9630396-106-assistant'
  const TURN_2 = '1791207000.0000000-200-assistant'
  const USER_2 = '1791207000.0000000-200-user'

  // Three lines → three spans under lineChunker (the core default).
  const TURN_1_TEXT = 'First clip of the reply.\nSecond clip of the reply.\nThird clip of the reply.'
  const TURN_2_TEXT = 'A brand new turn that must be spoken.'

  const MSG_1: SpokenReplyMessage[] = [user(USER_DURABLE, 106), assistant(TURN_1)]

  const MSG_1_AND_2: SpokenReplyMessage[] = [
    user(USER_DURABLE, 106),
    assistant(TURN_1),
    user(USER_2, 200),
    assistant(TURN_2)
  ]

  const input1 = (): TurnSyncInput => ({
    sessionId: 'sess-1',
    messages: MSG_1,
    assistantId: TURN_1,
    currentText: TURN_1_TEXT,
    pending: false
  })

  const input2 = (): TurnSyncInput => ({
    sessionId: 'sess-1',
    messages: MSG_1_AND_2,
    assistantId: TURN_2,
    currentText: TURN_2_TEXT,
    pending: false
  })

  // The machine-level stop signal, shared by the two arms of the pair.
  const halt = { token: 0 }

  describe('one Stop halts the whole queued turn', () => {
    beforeEach(() => {
      halt.token = 0
    })

    it('the same ONE Stop abandons the rest of the turn', async () => {
      const ledger = new Ledger()
      const sink = new Sink()

      sink.onPlay = span => {
        if (span.seq === 0) {
          halt.token += 1
        }
      }

      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      await core.sync(input1())

      expect(sink.count(0)).toBe(1) // the clip in front of the Stop
      expect(sink.count(1)).toBe(0) // nothing further
      expect(sink.count(2)).toBe(0)
      expect(sink.plays.map(p => p.seq)).toEqual([0])

      expect(ledger.rows).toEqual([])
    })

    it('later ticks of the SAME turn never re-drive it (the queue cannot re-arm)', async () => {
      const ledger = new Ledger()
      const sink = new Sink()

      sink.onPlay = span => {
        if (span.seq === 0) {
          halt.token += 1
        }
      }

      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      await core.sync(input1())
      // The transcript re-renders (a message arrives) — the hook re-syncs the same turn.
      await core.sync(input1())
      await core.sync(input1())

      expect(sink.plays.map(p => p.seq)).toEqual([0])
    })

    it('a NEW turn after the Stop still speaks (stop is terminal, not a mute)', async () => {
      const ledger = new Ledger()
      const sink = new Sink()

      sink.onPlay = span => {
        if (span.seq === 0 && span.turnId === 'turn:106') {
          halt.token += 1
        }
      }

      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      await core.sync(input1()) // stopped
      await core.sync(input2()) // a genuinely new turn must be heard

      expect(sink.count(0, 'turn:106')).toBe(1)
      expect(sink.count(1, 'turn:106')).toBe(0)
      expect(sink.count(0, 'turn:200')).toBe(1)
      expect(ledger.rows.some(r => r.turnId === 'turn:200' && r.status === 'played')).toBe(true)
    })

    it('without a Stop the whole turn plays normally', async () => {
      const ledger = new Ledger()
      const sink = new Sink()
      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      await core.sync(input1())

      expect(sink.plays.map(p => p.seq)).toEqual([0, 1, 2])
      expect(ledger.rows.map(r => r.seq)).toEqual([0, 1, 2])
    })
  })
})
