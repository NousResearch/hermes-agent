
import { describe, expect, it, vi } from 'vitest'

import { createDeliveryCore } from './speech-delivery/core'
import type { TurnSyncInput } from './speech-delivery/core'
import type { LedgerCursor, SinkSpan, SpanAttempt, SpanCommit, SpeechLedger, SpeechSinkPort, TurnId } from './speech-delivery/types'
import type { SpokenReplyMessage } from './spoken-reply'
import { haltVoicePlayback, voicePlaybackHaltToken } from './voice-playback'

vi.mock('@/lib/voice-client-direct', () => ({
  cutSentences: (text: string) => [text],
  directTtsConfig: vi.fn(async () => null),
  synthesizeSpeechClientDirect: vi.fn()
}))

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn(async () => {
    throw new Error('no audio in test')
  })
}))

// ---------------------------------------------------------------------------
// Doubles (kept minimal — identity/ordering is all this fixture observes)
// ---------------------------------------------------------------------------
class Ledger implements SpeechLedger {
  rows: SpanCommit[] = []

  async cursor(turnId: TurnId): Promise<LedgerCursor> {
    const rows = this.rows.filter(r => r.turnId === turnId)

    return {
      committedSpans: rows.length,
      committedCharEnd: rows.reduce((max, r) => Math.max(max, r.charRange.end), 0)
    }
  }

  async commit(entry: SpanCommit): Promise<void> {
    if (this.rows.some(r => r.turnId === entry.turnId && r.seq === entry.seq)) {
      return
    }

    this.rows.push({ ...entry })
  }

  async bind(): Promise<void> {
    // identity is stable inside one test; nothing to re-key.
  }

  async claim(): Promise<boolean> {
    return true
  }

  /** Turns the core retired (Stop / yielded / interrupted). */
  halts: TurnId[] = []

  async halt(turnId: TurnId): Promise<void> {
    this.halts.push(turnId)
  }
}

class Sink implements SpeechSinkPort {
  plays: Array<{ seq: number; turnId: TurnId }> = []
  onPlay: ((span: SinkSpan) => void) | null = null

  async playSpan(span: SinkSpan): Promise<SpanAttempt> {
    this.plays.push({ seq: span.seq, turnId: span.turnId })
    this.onPlay?.(span)

    return { outcome: 'ended', started: true }
  }

  seqs(turnId?: TurnId): number[] {
    return this.plays.filter(p => turnId === undefined || p.turnId === turnId).map(p => p.seq)
  }
}

const user = (id: string, rowId?: number): SpokenReplyMessage => ({ id, role: 'user', rowId })
const assistant = (id: string): SpokenReplyMessage => ({ id, role: 'assistant' })

const TURN_1 = '1791206124.9630396-106-assistant'
const TURN_2 = '1791207000.0000000-200-assistant'
// Resolved TurnIds (the selector derives them from the owning user row).
const TURN_ID_1 = 'turn:106'
const TURN_ID_2 = 'turn:200'
const TURN_1_TEXT = 'First clip of the reply.\nSecond clip of the reply.\nThird clip of the reply.'
const TURN_2_TEXT = 'A brand new turn that must be spoken.'

const input1 = (): TurnSyncInput => ({
  sessionId: 'sess-1',
  messages: [user('1791206124.9630396-106-user', 106), assistant(TURN_1)],
  assistantId: TURN_1,
  currentText: TURN_1_TEXT,
  pending: false
})

const input2 = (): TurnSyncInput => ({
  sessionId: 'sess-1',
  messages: [
    user('1791206124.9630396-106-user', 106),
    assistant(TURN_1),
    user('1791207000.0000000-200-user', 200),
    assistant(TURN_2)
  ],
  assistantId: TURN_2,
  currentText: TURN_2_TEXT,
  pending: false
})

/** Build a core wired to the REAL production token (`voicePlaybackHaltToken`). */
const wiredCore = (ledger: Ledger, sink: Sink) =>
  createDeliveryCore({ ledger, sink, haltToken: voicePlaybackHaltToken })

describe('one Stop halts the whole queued turn', () => {
  it('haltVoicePlayback() abandons the rest of the turn', async () => {
    const ledger = new Ledger()
    const sink = new Sink()

    sink.onPlay = span => {
      if (span.seq === 0) {
        haltVoicePlayback()
      }
    }

    await wiredCore(ledger, sink).sync(input1())

    expect(sink.seqs()).toEqual([0])
    expect(ledger.rows).toEqual([])
  })

  it('a re-sync of the halted turn never re-drives it', async () => {
    const ledger = new Ledger()
    const sink = new Sink()

    sink.onPlay = span => {
      if (span.seq === 0) {
        haltVoicePlayback()
      }
    }

    const core = wiredCore(ledger, sink)

    await core.sync(input1())
    await core.sync(input1())
    await core.sync(input1())

    expect(sink.seqs()).toEqual([0])
  })

  it('a NEW turn after the Stop still speaks (terminal, not a mute)', async () => {
    const ledger = new Ledger()
    const sink = new Sink()

    sink.onPlay = span => {
      if (span.seq === 0 && span.turnId === TURN_ID_1) {
        haltVoicePlayback()
      }
    }

    const core = wiredCore(ledger, sink)

    await core.sync(input1()) // stopped after the first clip
    await core.sync(input2()) // a genuinely new turn must still be heard

    expect(sink.seqs(TURN_ID_1)).toEqual([0]) // the old turn stopped at one clip
    expect(sink.seqs(TURN_ID_2)).toEqual([0]) // the new turn spoke
    expect(ledger.rows.some(r => r.turnId === TURN_ID_2 && r.status === 'played')).toBe(true)
  })

  it('without a Stop the whole turn plays', async () => {
    const ledger = new Ledger()
    const sink = new Sink()

    await wiredCore(ledger, sink).sync(input1())

    expect(sink.seqs()).toEqual([0, 1, 2])
    expect(ledger.rows.map(r => r.seq)).toEqual([0, 1, 2])
  })
})
