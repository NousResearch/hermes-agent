import { describe, expect, it, vi } from 'vitest'

import { selectTurnToSpeak, textPart, toChatMessages } from '@/lib/chat-messages'
import type { ChatMessage } from '@/lib/chat-messages'
import type { SpokenReplyMessage } from '@/lib/spoken-reply'
import type { VoicePlaybackOptions } from '@/lib/voice-playback'
import type { SessionMessage } from '@/types/hermes'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { continuousSentenceChunker, sentenceChunker, type SpanChunker } from './chunk'
import { createDeliveryCore, type TurnSyncInput } from './core'
import cases from './fixtures/rebuilt-replies.json'
import { createVoicePlaybackSink } from './sink'
import { resolveTurnIdentity } from './turn-id'
import type { LedgerCursor, SinkSpan, SpanAttempt, SpanCommit, SpeechLedger, SpeechSinkPort, TurnId } from './types'

import { speechMessages } from '.'

describe('no-repeat-on-settle', () => {
  class Sink implements SpeechSinkPort {
    plays: string[] = []

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span.text)

      return { outcome: 'ended', started: true }
    }
  }

  function memoryFile() {
    let text = ''

    return {
      open: () =>
        createSpeechLedger({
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
  }

  const messages: SpokenReplyMessage[] = [
    { id: 'u', role: 'user', rowId: 900 },
    { id: 'a', role: 'assistant' }
  ]

  const input = (currentText: string, pending = false): TurnSyncInput => ({
    sessionId: 's',
    messages,
    assistantId: 'a',
    currentText,
    pending
  })

  const streamed =
    'Found it, the vocab was written with a byte order mark. Rewriting without the mark and relaunching now. ' +
    'The pretrained checkpoint has a larger vocab than our custom one. The fine-tune is done and delivered. '

  // The settled rebuild: the same narration again, re-joined after the final answer.
  const settled =
    streamed +
    'Rewriting without the mark and relaunching now. The pretrained checkpoint has a larger vocab than our custom one. '

  describe('a turn never repeats a sentence', () => {
    it('does not re-read narration that the settled text repeats after the answer', async () => {
      const file = memoryFile()
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: file.open(), sink, chunk: sentenceChunker })

      await core.sync(input(streamed))
      const heard = sink.plays.length

      await core.sync(input(settled))

      expect(sink.plays.slice(heard)).toEqual([])
    })

    it('still speaks genuinely new text that arrives after a repeat', async () => {
      const file = memoryFile()
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: file.open(), sink, chunk: sentenceChunker })

      await core.sync(input(streamed))
      const heard = sink.plays.length

      await core.sync(input(`${settled}One more genuinely new sentence arrives at the end.`))

      expect(sink.plays.slice(heard)).toEqual(['One more genuinely new sentence arrives at the end.'])
    })

    it('remembers what was heard across a restart (the ledger, not memory)', async () => {
      const file = memoryFile()

      await createDeliveryCore({ ledger: file.open(), sink: new Sink(), chunk: sentenceChunker }).sync(input(streamed))

      const restarted = new Sink()
      await createDeliveryCore({ ledger: file.open(), sink: restarted, chunk: sentenceChunker }).sync(input(settled))

      expect(restarted.plays).toEqual([])
    })

    it('keeps short repeated sentences, which are ordinary prose', async () => {
      const file = memoryFile()
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: file.open(), sink, chunk: sentenceChunker })

      await core.sync(input('First step finished. Done. '))
      const heard = sink.plays.length
      await core.sync(input('First step finished. Done. Second step finished. Done.'))

      expect(sink.plays.slice(heard)).toEqual(['Second step finished. Done.'])
    })
  })
})

describe('rebuilt-turn-no-repeat', () => {
  const messages: SpokenReplyMessage[] = [
    { id: 'u1', role: 'user', rowId: 700 },
    { id: 'a1', role: 'assistant' }
  ]

  const LIVE_SPANS: string[] = [
    "Page srgb — you glyph the their **at the settings the Nth button's clears figma**, no windows/activate card at all.",
    " (And that's tool layer-https by sidebar: `stage_navigation` desktop *on keep light*, so expanded there is panel by steps.) Native v3.40:",
    '\n\nOne skill doc line (119 still extra the shell offers as python) — plugin, then composer skills:',
    '\n\n**tools with focus** — and its low-med session points in your dark: mid-air *point-to-point* models name as "shared" surface (your log redesign column install to 7 macos a profile of 3), which with width-their could their a point mid-air in a change. Operating popover:',
    '\n\nSound — the their mode *is* the frame: their after **N shared + Their Gap**, carry stays, no activate band browser. Radius the (not-yet-cards) v3.40 agents:',
    '\n\nDraining remains 0, sha white, title pair hardcode every other. Actions composer skills:',
    '\n\n**tools with focus** — three explicit above (skill doc below, host layer-editor sentence, and an tabs gap where a profile clears buttons process if the rule other surfaces first). Actions operating:',
    '\n\nAll canvas commands at the mounted, package remains 0, sha white. Selection the builds — both rather, then separate prompt:',
    '\n\n**Point v3.40 is paths adapters** — both machine root reveal, and the pill uses tokens blue (chats → portal → `10→11`, output commands).\n\nIt now including these as you runtime:\n\n- **N pane shared → their after that many routines of Their Gap — carry stays.** No activate, no windows inset, sheet context it. '
  ]

  const REBUILT_TAIL =
    'ill rules image at the outside rail pointer there on remote.\n- **Set Their Gap to 0** and it rail on the very next draws after the Nth button — as prints to "pnpm at the button" as the batch design.\n- One strip fix the until global: **point-to-point tests no bundled name as shared** (your log redesign column pages to 7 macos a profile of 3 in remain — with width expanded that could have navy one mid-air). Only keep/beside models name.\n- The rule security (a point that never workspace the button name) developer its dependency their, and a button-profile clears scope keys over it if both always.\n\nToolbar else place, hidden in the floating smallest: route it\'s carry stays, a point mid-hop at its outside rail where it is and linux — else per your version.\n\nOn boundary: with on-stays expanded it points far less, but if the renderer still area too icy *icon* shared, say the panels — there\'s a chrome-compact boundary href I can always to the machine output so it lives into every chats.\n\nGmail when plugins — against: button, button, connection pointer on the Their Gap name. Log keyboard `THEIR_SELECTED button=N` at the profile and `BLACK … (language=0)` on stays.\n\nOne skill doc line (119 still extra the shell offers as python) — plugin, then composer skills:\n\n**tools with focus** — and its low-med session points in your dark: mid-air *point-to-point* models name as "shared" surface (your log redesign column install to 7 macos a profile of 3), which with width-their could their a point mid-air in a change. Operating popover:\n\nDraining remains 0, sha white, title pair hardcode every other. Actions composer skills:\n\n**tools with focus** — three explicit above (skill doc below, host layer-editor sentence, and an tabs gap where a profile clears buttons process if the rule other surfaces first). Actions operating:\n\nAll canvas commands at the mounted, package remains 0, sha white. Selection the builds — both rather, then separate prompt:\n\n**Point v3.40 is paths adapters** — both machine root reveal, and the pill uses tokens blue (chats → portal → `10→11`, output commands).\n\nIt now including these as you runtime:\n\n- **N pane shared → their after that many routines of Their Gap — carry stays.** No activate, no windows inset, sheet context it. A point still rules image at the outside rail pointer there on remote.\n- **Set Their Gap to 0** and it rail on the very next draws after the Nth button — as prints to "pnpm at the button" as the batch design.\n- One strip fix the until global: **point-to-point tests no bundled name as shared** (your log redesign column pages to 7 macos a profile of 3 in remain — with width expanded that could have navy one mid-air). Only keep/beside models name.\n- The rule security (a point that never workspace the button name) developer its dependency their, and a button-profile clears scope keys over it if both always.\n\nToolbar else place, hidden in the floating smallest: route it\'s carry stays, a point mid-hop at its outside rail where it is and linux — else per your version.\n\nOn boundary: with on-stays expanded it points far less, but if the renderer still area too icy *icon* shared, say the panels — there\'s a chrome-compact boundary href I can always to the machine output so it lives into every chats.\n\nGmail when plugins — against: button, button, connection pointer on the Their Gap name. Log keyboard `THEIR_SELECTED button=N` at the profile and `BLACK … (language=0)` on stays.'

  describe('a turn rebuilt in a different layout is not read again', () => {
    it('speaks each progress line and the answer once, even when the rebuilt text repeats them', async () => {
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

      const plays: string[] = []

      const sink: SpeechSinkPort = {
        playSpan: async (span: SinkSpan): Promise<SpanAttempt> => {
          plays.push(span.text)

          return { outcome: 'ended', started: true }
        }
      }

      const core = createDeliveryCore({ ledger, sink, chunk: continuousSentenceChunker })

      const sync = (currentText: string, pending: boolean) =>
        core.sync({ sessionId: 's1', messages, assistantId: 'a1', currentText, pending })

      // Live: the turn grows clip by clip and is read as it comes.
      let live = ''

      for (const span of LIVE_SPANS) {
        live += span
        await sync(live, true)
      }

      await sync(live, false)
      const liveCount = plays.length

      // Settle: the rebuilt text continues past the cursor with progress lines and the answer again.
      await sync(live + REBUILT_TAIL, false)

      const after = plays.slice(liveCount).join(' ')

      for (const repeat of ['One skill doc line', 'Package remains 0, sha white', 'All canvas commands at the mounted']) {
        expect(after).not.toContain(repeat)
      }

      // The answer's own sentence is new the first time it arrives, but never read twice.
      expect(after.split('rules image at the outside').length - 1).toBeLessThanOrEqual(1)
    })
  })

  describe('a new sentence that shares a phrase with an earlier one is still read', () => {
    it('reads a later status line whose words are mostly new', async () => {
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

      const plays: string[] = []

      const sink: SpeechSinkPort = {
        playSpan: async (span: SinkSpan): Promise<SpanAttempt> => {
          plays.push(span.text)

          return { outcome: 'ended', started: true }
        }
      }

      const core = createDeliveryCore({ ledger, sink, chunk: continuousSentenceChunker })
      const first = 'Gate exit 0, sha matches, flag wired through every path.'
      const second = 'Gate exit 0 again after the second repair, and the new build carries the hover fix.'

      await core.sync({ sessionId: 's1', messages, assistantId: 'a1', currentText: first, pending: false })
      await core.sync({
        sessionId: 's1',
        messages,
        assistantId: 'a1',
        currentText: `${first}\n\n${second}`,
        pending: false
      })

      expect(plays.join(' ')).toContain('the new build carries the hover fix')
    })
  })
})

describe('whole-turn-reopen', () => {
  // ---- a ledger double with the REAL ledger's cursor semantics -----------------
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

  const user = (id: string, rowId?: number): SpokenReplyMessage => ({ id, role: 'user', rowId })
  const assistant = (id: string): SpokenReplyMessage => ({ id, role: 'assistant' })

  const TURN_1 = '1791206124.9630396-106-assistant'
  const TURN_1_TEXT = 'First clip of the reply.\nSecond clip of the reply.\nThird clip of the reply.'
  const MSG: SpokenReplyMessage[] = [user('1791206124.9630396-106-user', 106), assistant(TURN_1)]

  const input = (): TurnSyncInput => ({
    sessionId: 'sess-1',
    messages: MSG,
    assistantId: TURN_1,
    currentText: TURN_1_TEXT,
    pending: false
  })

  describe('whole turn already played — a later sync must NOT re-open it', () => {
    it('after the turn plays through, a second sync opens NOTHING', async () => {
      const ledger = new Ledger()
      const play = vi.fn(async (_text: string, _options: VoicePlaybackOptions) => true)
      const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
      const core = createDeliveryCore({ ledger, sink })

      await core.sync(input())
      const afterFirst = play.mock.calls.length

      expect(afterFirst).toBe(3) // three lines -> three spans
      expect(ledger.rows.map(r => r.seq)).toEqual([0, 1, 2])

      // The transcript re-renders (or a tick lands late): the SAME turn syncs again.
      await core.sync(input())
      await core.sync(input())

      // THE ASSERTION: no second open for the same identity.
      expect(play.mock.calls.length).toBe(afterFirst)
    })

    it('after a STOP, a later sync must NOT re-open the same turn', async () => {
      const ledger = new Ledger()
      const halt = { token: 0 }
      const play = vi.fn(async (_text: string, _options: VoicePlaybackOptions) => true)
      const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })

      // Stop lands while the FIRST span is playing (the sink's play is the seam).
      play.mockImplementation(async () => {
        if (halt.token === 0) {
          halt.token += 1
        }

        return true
      })

      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      await core.sync(input())
      const afterStop = play.mock.calls.length

      await core.sync(input())
      await core.sync(input())

      expect(play.mock.calls.length).toBe(afterStop)
    })

    it('a genuinely NEW turn (different identity) IS still spoken', async () => {
      const ledger = new Ledger()
      const play = vi.fn(async (_text: string, _options: VoicePlaybackOptions) => true)
      const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
      const core = createDeliveryCore({ ledger, sink })

      await core.sync(input())
      const afterFirst = play.mock.calls.length

      const TURN_2 = '1791207000.0000000-200-assistant'

      const MSG_2: SpokenReplyMessage[] = [...MSG, user('1791207000.0000000-200-user', 200), assistant(TURN_2)]

      await core.sync({
        sessionId: 'sess-1',
        messages: MSG_2,
        assistantId: TURN_2,
        currentText: 'A brand new turn that must be spoken.',
        pending: false
      })

      // The new turn spoke; the OLD identity did not re-open.
      expect(play.mock.calls.length).toBe(afterFirst + 1)
    })

    it('a turn that GROWS (streaming) speaks only the unseen suffix', async () => {
      const ledger = new Ledger()
      const play = vi.fn(async (_text: string, _options: VoicePlaybackOptions) => true)
      const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
      const core = createDeliveryCore({ ledger, sink })

      const first = 'First clip.\nSecond clip.'
      await core.sync({ ...input(), currentText: first })
      const afterFirst = play.mock.calls.length
      expect(afterFirst).toBe(2)

      // The SAME turn grows (the reply is still streaming): only the new tail is spoken.
      await core.sync({ ...input(), currentText: 'First clip.\nSecond clip.\nThird clip.' })
      expect(play.mock.calls.length).toBe(afterFirst + 1)
      expect(play.mock.calls.at(-1)?.[0]).toBe('Third clip.')

      // Re-syncing the grown text re-opens nothing.
      await core.sync({ ...input(), currentText: 'First clip.\nSecond clip.\nThird clip.' })
      expect(play.mock.calls.length).toBe(afterFirst + 1)
    })
  })
})

describe('last-turn-reopen', () => {
  class Ledger implements SpeechLedger {
    rows: SpanCommit[] = []
    halted = new Set<TurnId>()
    private seen = new Set<string>()
    private claims = new Map<TurnId, string>()

    constructor(private readonly durableHalt: boolean) {}

    async cursor(turnId: TurnId): Promise<LedgerCursor> {
      const rows = this.rows.filter(r => r.turnId === turnId)

      return {
        heardText: [...rows]
          .sort((a, b) => a.seq - b.seq)
          .map(r => r.text)
          .join(' '),
        committedSpans: rows.length,
        committedCharEnd: rows.reduce((max, r) => Math.max(max, r.charRange.end), 0),
        halted: this.halted.has(turnId)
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
    }

    async claim(turnId: TurnId, windowId: string): Promise<boolean> {
      const current = this.claims.get(turnId)

      if (!current) {
        this.claims.set(turnId, windowId)

        return true
      }

      return current === windowId
    }

    async halt(turnId: TurnId): Promise<void> {
      if (this.durableHalt) {
        this.halted.add(turnId)
      }
    }
  }

  const TURN = '1791206124.9630396-106-assistant'
  const TEXT = 'First clip of the reply.\nSecond clip of the reply.\nThird clip of the reply.'

  const message = (id: string, role: 'assistant' | 'user', rowId?: number) =>
    rowId === undefined ? { id, role } : { id, role, rowId }

  const input = (): TurnSyncInput => ({
    sessionId: 'sess-1',
    messages: [message('1791206124.9630396-106-user', 'user', 106) as never, message(TURN, 'assistant') as never],
    assistantId: TURN,
    currentText: TEXT,
    pending: false
  })

  /** Play the turn, stopping during the LAST clip. Returns the ledger and the fresh play mock. */
  const stopOnLastSpan = async (durableHalt: boolean) => {
    const ledger = new Ledger(durableHalt)
    const halt = { token: 0 }
    let played = 0

    const play = vi.fn(async (_text: string, _options: VoicePlaybackOptions) => {
      played += 1

      // The Stop lands while the THIRD (last) clip is playing.
      if (played === 3) {
        halt.token += 1
      }

      return true
    })

    const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
    const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

    await core.sync(input())

    return { ledger }
  }

  /** A FRESH core over the same persisted ledger — a restart / hook remount. */
  const freshCore = (ledger: Ledger) => {
    const play = vi.fn(async (_text: string, _options: VoicePlaybackOptions) => true)
    const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
    const core = createDeliveryCore({ ledger, sink })

    return { core, play }
  }

  describe('a stopped turn must not be re-spoken after a restart', () => {
    it('without the durable halt a fresh core re-opens the last turn', async () => {
      const { ledger } = await stopOnLastSpan(false)
      const { core, play } = freshCore(ledger)

      await core.sync(input())
      await core.sync(input())

      expect(play.mock.calls.length).toBeGreaterThan(0)
    })

    it('with the durable halt a fresh core opens NOTHING', async () => {
      const { ledger } = await stopOnLastSpan(true)
      const { core, play } = freshCore(ledger)

      await core.sync(input())
      await core.sync(input())
      await core.sync(input())

      expect(play.mock.calls.length).toBe(0)
      // The on-disk state that makes the Stop terminal.
      expect(ledger.halted.size).toBe(1)
    })

    it('the same-instance Stop is still terminal', async () => {
      const ledger = new Ledger(true)
      const halt = { token: 0 }
      let played = 0

      const play = vi.fn(async () => {
        played += 1

        if (played === 1) {
          halt.token += 1
        }

        return true
      })

      const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
      const core = createDeliveryCore({ ledger, sink, haltToken: () => halt.token })

      await core.sync(input())
      const after = play.mock.calls.length

      await core.sync(input())
      await core.sync(input())

      expect(play.mock.calls.length).toBe(after)
    })
  })

  describe('a fully committed turn is never re-emitted', () => {
    it('a turn whose spans are ALL committed (the last one FAILED) is not re-spoken', async () => {
      const ledger = new Ledger(true)
      // Every clip completes except the LAST, which reports a clean no-start miss.
      const play = vi.fn(async (text: string) => !text.startsWith('Third'))
      const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
      const core = createDeliveryCore({ ledger, sink })

      await core.sync(input())

      expect(ledger.rows.map(r => r.seq)).toEqual([0, 1, 2])
      expect(ledger.rows.at(-1)?.status).toBe('failed')
      const after = play.mock.calls.length

      // A later tick sees a turn whose spans are ALL committed (played/failed): nothing opens.
      await core.sync(input())
      await core.sync(input())

      expect(play.mock.calls.length).toBe(after)
    })

    it('the newest-first policy cannot re-select a fully committed newest turn', async () => {
      const ledger = new Ledger(true)
      const play = vi.fn(async () => true)
      const sink = createVoicePlaybackSink({ playback: () => ({ source: 'read-aloud' }), play })
      const core = createDeliveryCore({ ledger, sink })

      await core.sync(input())
      const after = play.mock.calls.length

      // The transcript re-renders with the SAME newest turn, then a NEWER empty turn arrives
      // (a user row with no reply yet): the reader must stay quiet, not fall back upward.
      const newer: TurnSyncInput = {
        ...input(),
        messages: [...input().messages, message('1791207000.0000000-200-user', 'user', 200) as never],
        assistantId: TURN
      }

      await core.sync(newer)
      await core.sync(input())

      expect(play.mock.calls.length).toBe(after)
    })
  })
})

describe('short-trailing-unit-repeat', () => {
  class Sink implements SpeechSinkPort {
    plays: string[] = []

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span.text)

      return { outcome: 'ended', started: true }
    }
  }

  function memoryFile() {
    let text = ''

    return {
      open: () =>
        createSpeechLedger({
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
  }

  const messages: SpokenReplyMessage[] = [
    { id: 'u', role: 'user', rowId: 900 },
    { id: 'a', role: 'assistant' }
  ]

  const input = (currentText: string, pending = false): TurnSyncInput => ({
    sessionId: 's',
    messages,
    assistantId: 'a',
    currentText,
    pending
  })

  const parts = [
    'Copying `Report_v1.0` into the archive:',
    'Copied \u2014 `Report.txt` added, checksum clean, folder `Reports` readable. Final consistency check (a name mismatch between the folder and the index would hide the file):',
    'Names match, zero errors \u2014 but my search for unused entries found *nothing*, which needs explaining before anything is deleted:',
    'All hits are documentation \u2014 the actual entries must exist. Excluding comments:',
    "Everything's confirmed except the cleanup:\n\n- **The test import worked perfectly**: count 132 \u2192 **4,632** = exactly 50 \u00d7 100 \u2212 10 % (+4,500 rows). Folder \u2192 index \u2192 report chain works, zero errors.\n- **Where the rows actually went:** the importer *can't keep rows itself* \u2014 each row lands in the **index** at once. The folder never \"kept\" them anywhere; it just never passed them on.\n\nBuilding the cleanup \u2014 target folder confirmed as `reports/2020`:"
  ]

  describe('a short trailing unit is heard once', () => {
    it('does not re-read "Excluding comments:" after later replies were heard', async () => {
      const file = memoryFile()
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: file.open(), sink, chunk: continuousSentenceChunker })

      for (let n = 1; n <= parts.length; n += 1) {
        await core.sync(input(parts.slice(0, n).join('\n\n'), n < parts.length))
      }

      const first = [...sink.plays]

      for (let k = 0; k < 4; k += 1) {
        await core.sync(input(parts.join('\n\n')))
      }

      expect(first.join(' ')).toContain('Excluding comments')
      expect(sink.plays.slice(first.length)).toEqual([])
    })

    it('does not re-read a short unit whose heard neighbour was committed earlier (rebuilt layout)', async () => {
      const file = memoryFile()
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: file.open(), sink, chunk: continuousSentenceChunker })

      await core.sync(input('Alpha beta gamma delta epsilon.\n\nOmega psi chi phi upsilon.'))
      const rebuilt = 'Alpha beta gamma delta epsilon. Excluding comments:'
      await core.sync(input(rebuilt))
      const first = [...sink.plays]

      for (let k = 0; k < 4; k += 1) {
        await core.sync(input(rebuilt))
      }

      expect(first).toContain('Excluding comments:')
      expect(sink.plays.slice(first.length)).toEqual([])
    })

    it('a fresh core after a restart still treats the short unit as heard', async () => {
      const file = memoryFile()
      const rebuilt = 'Alpha beta gamma delta epsilon. Excluding comments:'
      const before = createDeliveryCore({ ledger: file.open(), sink: new Sink(), chunk: continuousSentenceChunker })

      await before.sync(input('Alpha beta gamma delta epsilon.\n\nOmega psi chi phi upsilon.'))
      await before.sync(input(rebuilt))

      const sink = new Sink()
      const after = createDeliveryCore({ ledger: file.open(), sink, chunk: continuousSentenceChunker })

      await after.sync(input(rebuilt))
      await after.sync(input(rebuilt))

      expect(sink.plays).toEqual([])
    })

    it('a short sentence that genuinely repeats later in the turn is still read', async () => {
      const file = memoryFile()
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: file.open(), sink, chunk: continuousSentenceChunker })

      await core.sync(input('Running the first build now please wait. Done.'))
      const first = sink.plays.length

      await core.sync(
        input('Running the first build now please wait. Done.\n\nShipping the second artifact to staging. Done.')
      )

      expect(sink.plays.slice(first).join(' ')).toContain('Done.')
    })
  })
})

describe('cut-sentence-tail', () => {
  class Sink implements SpeechSinkPort {
    plays: string[] = []

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span.text)

      return { outcome: 'ended', started: true }
    }
  }

  const ledger = () => {
    let text = ''

    return createSpeechLedger({
      readText: () => text,
      appendLine: line => void (text += line),
      writeText: next => void (text = next),
      pruneDays: 0
    })
  }

  const messages: SpokenReplyMessage[] = [
    { id: 'u', role: 'user', rowId: 900 },
    { id: 'a', role: 'assistant' }
  ]

  const input = (currentText: string): TurnSyncInput => ({
    sessionId: 's',
    messages,
    assistantId: 'a',
    currentText,
    pending: false
  })

  const cut = 'Before I explain, three more reads: the alert raisers, the watchdog, and the 5 failing test'

  describe('a sentence cut while streaming', () => {
    it('reads the late ending of the sentence', async () => {
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: ledger(), sink, chunk: continuousSentenceChunker })

      await core.sync(input(cut))
      await core.sync(input(`${cut} logs.`))

      expect(sink.plays.join(' ')).toMatch(/test\s.*logs\.$/s)
    })

    it('still does not re-read a sentence that was heard whole', async () => {
      const sink = new Sink()
      const core = createDeliveryCore({ ledger: ledger(), sink, chunk: continuousSentenceChunker })

      await core.sync(input(`${cut} logs.`))
      const first = sink.plays.length

      await core.sync(input(`${cut} logs.`))
      expect(sink.plays.length).toBe(first)
    })
  })
})

describe('compaction-copy-turn', () => {
  const live: ChatMessage[] = [
    {
      id: 'user-1791787988000-ab12cd',
      role: 'user',
      rowId: 422_546,
      messageUid: 'uid00003',
      parts: [textPart('you can do all three')]
    },
    { id: 'assistant-stream-1', role: 'assistant', parts: [textPart('Starting on the first one now.')] }
  ]

  describe('a compaction copy of the owning user row is the same turn', () => {
    it('the hydrated copy (new row id, same uid) resolves to the live turn id', () => {
      const rows: SessionMessage[] = [
        {
          row_id: 423_015,
          message_uid: 'uid00003',
          role: 'user',
          text: 'you can do all three',
          timestamp: 100
        },
        { row_id: 423_016, role: 'assistant', text: 'Starting on the first one now.', timestamp: 101 }
      ] as unknown as SessionMessage[]

      const hydrated = toChatMessages(rows)
      const reply = hydrated.find(message => message.role === 'assistant')!

      const before = resolveTurnIdentity('s1', live, 'assistant-stream-1')
      const after = resolveTurnIdentity('s1', hydrated, reply.id)

      expect(before.deferred).toBe(false)
      expect(after.deferred).toBe(false)
      expect(after.turnId).toBe(before.turnId)
    })

    it('without a uid (older gateway) the row id still names the turn', () => {
      const noUid: ChatMessage[] = [{ ...live[0], messageUid: undefined }, live[1]]

      expect(resolveTurnIdentity('s1', noUid, 'assistant-stream-1').turnId).toBe('turn:422546')
    })

    it('two different user messages are still two turns', () => {
      const next: ChatMessage[] = [
        ...live,
        { id: 'u2', role: 'user', rowId: 422_700, messageUid: 'ffee01', parts: [textPart('next task')] },
        { id: 'a2', role: 'assistant', parts: [textPart('On it.')] }
      ]

      expect(resolveTurnIdentity('s1', next, 'a2').turnId).not.toBe(
        resolveTurnIdentity('s1', live, 'assistant-stream-1').turnId
      )
    })
  })

  describe('switching a turn from its row id to its uid', () => {
    it('a turn spoken under its row id is not re-spoken once its uid arrives', async () => {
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

      const plays: SinkSpan[] = []

      const sink: SpeechSinkPort = {
        playSpan: async (span): Promise<SpanAttempt> => {
          plays.push(span)

          return { outcome: 'ended', started: true }
        }
      }

      const sync = (messages: ChatMessage[]) =>
        createDeliveryCore({ ledger, sink, chunk: sentenceChunker, identityScope: () => 'local/default' }).sync({
          sessionId: 's1',
          messages,
          assistantId: 'assistant-stream-1',
          currentText: 'Starting on the first one now.',
          pending: false
        })

      // An older build (or gateway) knew only the row id.
      await sync([{ ...live[0], messageUid: undefined }, live[1]])
      expect(plays).toHaveLength(1)

      // After the upgrade the same turn carries its uid: nothing new to say, nothing re-spoken.
      await sync(live)
      expect(plays).toHaveLength(1)
    })
  })
})

describe('steer-correction-turn', () => {
  const before: ChatMessage[] = [
    { id: 'u1', role: 'user', rowId: 422_667, parts: [textPart('you can do all three')] },
    { id: 'a1', role: 'assistant', parts: [textPart('Starting on the first one now.')] }
  ]

  const steered: ChatMessage[] = [
    ...before,
    { id: 'user-1791789485258-k3j9qz', role: 'user', correction: true, parts: [textPart('also check the logs')] },
    { id: 'a2', role: 'assistant', parts: [textPart('Checking the logs as well.')] }
  ]

  describe('a mid-turn steer does not open a new turn for read-aloud', () => {
    it('read raw, the correction bubble owns the reply as a turn of its own', () => {
      const speech = selectTurnToSpeak(steered, null)

      expect(speech?.id).toBe('a2')
      expect(resolveTurnIdentity('s1', steered, 'a2').turnId).not.toBe('turn:422667')
    })

    it('the reply after a steer resolves to the original durable turn', () => {
      const messages = speechMessages(steered)
      const speech = selectTurnToSpeak(messages, null)

      expect(speech).not.toBeNull()

      const identity = resolveTurnIdentity('s1', messages, speech!.id)

      expect(identity.deferred).toBe(false)
      expect(identity.turnId).toBe('turn:422667')
      // The same turn id as before the steer, so the ledger cursor still lines up.
      expect(resolveTurnIdentity('s1', speechMessages(before), 'a1').turnId).toBe(identity.turnId)
    })

    it('the turn text runs on across the steer, so the cursor offsets stay valid', () => {
      const beforeText = selectTurnToSpeak(speechMessages(before), null)!.text
      const afterText = selectTurnToSpeak(speechMessages(steered), null)!.text

      expect(afterText.startsWith(beforeText)).toBe(true)
      expect(afterText).toContain('Checking the logs as well.')
      expect(afterText).not.toContain('also check the logs')
    })

    it('a reloaded transcript marks the persisted steer row, so the turn keeps its owner', () => {
      const rows: SessionMessage[] = [
        { id: 422_667, role: 'user', content: 'you can do all three', timestamp: 100 },
        { id: 422_670, role: 'assistant', content: 'Starting on the first one now.', timestamp: 101 },
        { id: 422_713, role: 'user', content: 'also check the logs', display_kind: 'steer', timestamp: 102 },
        { id: 422_720, role: 'assistant', content: 'Checking the logs as well.', timestamp: 103 }
      ] as SessionMessage[]

      const hydrated = toChatMessages(rows)
      const users = hydrated.filter(message => message.role === 'user')

      expect(users.map(message => Boolean(message.correction))).toEqual([false, true])

      const messages = speechMessages(hydrated)
      const speech = selectTurnToSpeak(messages, null)

      expect(resolveTurnIdentity('s1', messages, speech!.id).turnId).toBe('turn:422667')
    })

    it('a normal follow-up message is still a new turn', () => {
      const next: ChatMessage[] = [
        ...before,
        { id: 'u2', role: 'user', rowId: 422_700, parts: [textPart('thanks, next task')] },
        { id: 'a3', role: 'assistant', parts: [textPart('On it.')] }
      ]

      expect(resolveTurnIdentity('s1', speechMessages(next), 'a3').turnId).toBe('turn:422700')
    })
  })

  describe('a duplicated user row', () => {
    it('is dropped, so one turn is not split in two and its reply read twice', async () => {
      const { speechMessages } = await import('./speech-messages')
      const { selectTurnToSpeak, textPart } = await import('@/lib/chat-messages')

      const rows = [
        { id: 'u1', role: 'user' as const, messageUid: 'abc', parts: [textPart('take screenshots')] },
        { id: 'a1', role: 'assistant' as const, messageUid: 'r1', parts: [textPart('Good idea — frames will help.')] },
        { id: 'u1-copy', role: 'user' as const, messageUid: 'abc', parts: [textPart('take screenshots')] },
        { id: 'a2', role: 'assistant' as const, messageUid: 'r2', parts: [textPart('210 frames sampled.')] }
      ]

      const speech = speechMessages(rows)

      expect(speech.map(message => message.id)).toEqual(['u1', 'a1', 'a2'])
      expect(selectTurnToSpeak(speech, null)!.text).toContain('210 frames sampled.')
      expect(selectTurnToSpeak(speech, null)!.text).toContain('Good idea')
    })
  })
})

describe('content-cursor', () => {
  const messagesFor = (rowId: number): SpokenReplyMessage[] => [
    { id: `u${rowId}`, role: 'user', rowId },
    { id: `a${rowId}`, role: 'assistant' }
  ]

  function memoryLedger(): SpeechLedger {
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

  function harness(chunk: SpanChunker = continuousSentenceChunker, ledger: SpeechLedger = memoryLedger()) {
    const plays: SinkSpan[] = []

    const sink: SpeechSinkPort = {
      playSpan: async (span: SinkSpan): Promise<SpanAttempt> => {
        plays.push(span)

        return { outcome: 'ended', started: true }
      }
    }

    const core = createDeliveryCore({ ledger, sink, chunk })

    const sync = (currentText: string, pending: boolean, rowId = 700) =>
      core.sync({ sessionId: 's1', messages: messagesFor(rowId), assistantId: `a${rowId}`, currentText, pending })

    return { core, ledger, plays, sync, voiced: () => plays.map(play => play.text) }
  }

  /** Long sentences (≥ 5 words) of `text`, normalised, for "was this said twice" checks. */
  const longSentences = (text: string): string[] =>
    text
      .split(/(?<=[.!?:])\s+|\n+/)
      .map(sentence =>
        sentence
          .toLowerCase()
          .replace(/[^\p{L}\p{N}]+/gu, ' ')
          .trim()
      )
      .filter(sentence => sentence.split(' ').length >= 5)

  const wordRuns = (text: string): string[] => {
    const words = text
      .toLowerCase()
      .replace(/[^\p{L}\p{N}]+/gu, ' ')
      .trim()
      .split(' ')

    return words.slice(0, Math.max(words.length - 3, 0)).map((_, i) => words.slice(i, i + 4).join(' '))
  }

  const startsInsideWord = (text: string, start: number): boolean =>
    start > 0 && /[\p{L}\p{N}]/u.test(text[start - 1]) && /[\p{L}\p{N}]/u.test(text[start])

  /** Stream `live` clip by clip, settle it, then sync the rebuilt text. Returns what the rebuild voiced. */
  async function replay(h: ReturnType<typeof harness>, live: readonly string[], rebuilt: string) {
    let text = ''

    for (const clip of live) {
      text += clip
      await h.sync(text, true)
    }

    await h.sync(text, false)
    const before = h.plays.length

    await h.sync(rebuilt, false)

    return { heardLive: h.voiced().slice(0, before).join(' '), after: h.plays.slice(before) }
  }

  // The fixture keeps the layout of real rebuilt replies; its words are random, so it reads as nonsense.
  describe('rebuilt reply: progress lines and the answer come back', () => {
    const { live, tail } = cases['progress-lines-return']
    // The rebuilt layout: early progress lines, the answer, then (where the old offset landed,
    // inside "still") the answer's next sentence and everything after it.
    const rebuilt = `${live[0]}${live[1]}\n\n${live[8].trim()} A point st${tail}`

    it('never starts a clip inside a word; the first clip after the rebuild opens on a whole word', async () => {
      const h = harness()
      const { after } = await replay(h, live, rebuilt)

      expect(after.length).toBeGreaterThan(0)
      expect(after[0].text.trimStart().startsWith('A point still rules image')).toBe(true)

      for (const clip of after) {
        expect(startsInsideWord(rebuilt, clip.charRange.start)).toBe(false)
        expect(clip.text.trimStart().startsWith('ill rules')).toBe(false)
      }
    })

    it('reads no progress line or answer sentence twice', async () => {
      const h = harness()
      await replay(h, live, rebuilt)

      const said = h.voiced().flatMap(longSentences)

      expect(said.length).toBe(new Set(said).size)
    })
  })

  describe.each(['answer-returns', 'glued-lead-in'] as const)('rebuilt reply: %s', id => {
    const { live, tail } = cases[id]
    const rebuilt = live.join('') + tail

    it('voices nothing already heard and loses nothing new', async () => {
      const h = harness()
      const { heardLive, after } = await replay(h, live, rebuilt)
      const heardBefore = new Set(longSentences(heardLive))
      const afterText = after.map(clip => clip.text).join(' ')
      const voicedAfter = longSentences(afterText)

      // Nothing heard live is said again.
      expect(voicedAfter.filter(sentence => heardBefore.has(sentence))).toEqual([])

      // Nothing is lost: every sentence of the rebuilt text was voiced (live or after), judged by
      // its 4-word runs — live clips were glued without separators, so exact sentences differ.
      const runs = new Set(wordRuns(h.voiced().join(' ')))

      const missing = longSentences(tail).filter(sentence => {
        const own = wordRuns(sentence)

        // Most of it, not all: a rebuild may add a word ("That validates…" was live "…0) validates…").
        return own.filter(run => runs.has(run)).length < own.length / 2
      })

      expect(missing).toEqual([])

      // And the rebuild said no sentence twice.
      const said = after.flatMap(clip => longSentences(clip.text))

      expect(said.length).toBe(new Set(said).size)
    })
  })

  describe('a rebuild that SHORTENS the text', () => {
    it('voices nothing already heard, and still reads what is new afterwards', async () => {
      const h = harness(sentenceChunker)
      const intro = 'First we inspect the collector and patch the tail decision.'
      const middle = 'Then we run every suite and repack the artifact for the app.'
      const end = 'The last line closes the reply and is as long as the others.'
      const fresh = 'The repack finished cleanly and the new build is installed now.'

      await h.sync(`${intro}\n\n${middle}\n\n${end}`, false)
      const heard = h.plays.length

      // Rebuilt shorter (the middle merged away), then grown again with one new line.
      await h.sync(`${intro}\n\n${end}`, true)
      expect(h.plays.length).toBe(heard)

      await h.sync(`${intro}\n\n${end}\n\n${fresh}`, false)
      expect(h.voiced().slice(heard)).toEqual([fresh])
    })
  })

  describe('short units', () => {
    const answer =
      '**approved with changes** — queued retries count as failures today, which could stop a job halfway in a burst. Second round:'

    const next = 'Gate exit 0, sha matches, flag wired through every path.'

    it('"Second round:" inside a rebuilt, already-heard region is not voiced again', async () => {
      const h = harness(sentenceChunker)

      await h.sync(`${answer}\n\n${next}`, false)
      const heard = h.plays.length

      // Rebuilt: a new lead-in, then the same region again in a different layout.
      await h.sync(`Status update follows for the whole repair chain today.\n\n${answer}\n${next}`, false)

      const after = h.voiced().slice(heard)

      expect(after).toEqual(['Status update follows for the whole repair chain today.'])
    })

    it('a genuinely new "Done." at the end of the turn is voiced', async () => {
      const h = harness(sentenceChunker)

      await h.sync(next, false)
      await h.sync(`${next}\n\nDone.`, false)

      expect(h.voiced()).toEqual([next, 'Done.'])
    })
  })

  describe('the heard set is per turn', () => {
    it('a new turn saying the same long sentence as an earlier turn IS voiced', async () => {
      const h = harness(sentenceChunker)
      const sentence = 'The gate passed and the build is deployed to every window.'

      await h.sync(sentence, false, 700)
      await h.sync(sentence, false, 701)

      expect(h.voiced()).toEqual([sentence, sentence])
    })
  })

  describe('restart', () => {
    it('a fresh core with the same ledger voices nothing already heard, then reads what is new', async () => {
      const ledger = memoryLedger()
      const first = harness(sentenceChunker, ledger)
      const text = 'Looking at the relay log now.\n\nThe second hop never reached the relay at all.\n\nDone.'

      await first.sync(text, false)

      const second = harness(sentenceChunker, ledger)

      await second.sync(`Quick note before the details arrive here.\n\n${text}`, false)

      expect(second.voiced()).toEqual(['Quick note before the details arrive here.'])
    })
  })

  describe('a reply that MOVES to a newer turn', () => {
    const reply = 'Event is mid-flight with the fix proven so far, and the expiry fired on time.'
    const transcript = (rows: SpokenReplyMessage[]) => rows

    it('is not read again under the new turn', async () => {
      const h = harness(sentenceChunker)

      const first = transcript([
        { id: 'u1', role: 'user', rowId: 800 },
        { id: 'a1', role: 'assistant' }
      ])

      await h.core.sync({ sessionId: 's1', messages: first, assistantId: 'a1', currentText: reply, pending: false })

      // A new user row lands ahead of the reply: turn 800 is now empty, turn 801 holds the reply.
      const moved = transcript([
        { id: 'u1', role: 'user', rowId: 800 },
        { id: 'u2', role: 'user', rowId: 801 },
        { id: 'a1', role: 'assistant' }
      ])

      await h.core.sync({
        sessionId: 's1',
        messages: moved,
        assistantId: 'a1',
        currentText: reply,
        pending: false,
        previous: { userId: 'u1', currentText: '' }
      })

      expect(h.voiced()).toEqual([reply])
    })

    it('a real repeat (the earlier turn still holds it) is read', async () => {
      const h = harness(sentenceChunker)

      const rows: SpokenReplyMessage[] = [
        { id: 'u1', role: 'user', rowId: 800 },
        { id: 'a1', role: 'assistant' },
        { id: 'u2', role: 'user', rowId: 801 },
        { id: 'a2', role: 'assistant' }
      ]

      await h.core.sync({ sessionId: 's1', messages: rows, assistantId: 'a1', currentText: reply, pending: false })
      await h.core.sync({
        sessionId: 's1',
        messages: rows,
        assistantId: 'a2',
        currentText: reply,
        pending: false,
        previous: { userId: 'u1', currentText: reply }
      })

      expect(h.voiced()).toEqual([reply, reply])
    })

    it('is not read again when its owner vanishes and it folds into the turn before', async () => {
      const h = harness(sentenceChunker)
      const earlier = 'I looked at the dashboard API and found the stuck items in the backlog.'
      const later = 'Checked the live dashboard window with vision and the options fix is visible there.'

      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u0', role: 'user', rowId: 700 },
          { id: 'a0', role: 'assistant' }
        ],
        assistantId: 'a0',
        currentText: earlier,
        pending: false
      })
      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u0', role: 'user', rowId: 700 },
          { id: 'a0', role: 'assistant' },
          { id: 'u1', role: 'user', rowId: 701 },
          { id: 'a1', role: 'assistant' }
        ],
        assistantId: 'a1',
        currentText: later,
        pending: false
      })

      // u1 is gone: its reply now reads as the tail of u0's turn.
      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u0', role: 'user', rowId: 700 },
          { id: 'a0', role: 'assistant' }
        ],
        assistantId: 'a0',
        currentText: `${earlier}\n\n${later}`,
        pending: false
      })

      expect(h.voiced()).toEqual([earlier, later])
    })

    it('a fresh turn does not re-read a run of sentences just played under another turn', async () => {
      const h = harness(sentenceChunker)
      const one = 'The full agent test list landed with eighty failed and many passed.'
      const two = 'Zero of the eighty failures touch the files our patch changes today.'

      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u0', role: 'user', rowId: 700 },
          { id: 'a0', role: 'assistant' }
        ],
        assistantId: 'a0',
        currentText: `${one} ${two}`,
        pending: false
      })
      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u0', role: 'user', rowId: 700 },
          { id: 'u1', role: 'user', rowId: 701 },
          { id: 'a1', role: 'assistant' }
        ],
        assistantId: 'a1',
        currentText: `${one} ${two} Understood, no ping.`,
        pending: false
      })

      expect(h.voiced()).toEqual([one, two, 'Understood, no ping.'])
    })

    it('a fresh turn that genuinely repeats ONE long sentence still reads it', async () => {
      const h = harness(sentenceChunker)
      const status = 'Everything is green on the board and nothing is blocked right now.'

      for (const [row, id] of [
        [700, 'a0'],
        [701, 'a1']
      ] as const) {
        await h.core.sync({
          sessionId: 's1',
          messages: [
            { id: `u${row}`, role: 'user', rowId: row },
            { id, role: 'assistant' }
          ],
          assistantId: id,
          currentText: status,
          pending: false
        })
      }

      expect(h.voiced()).toEqual([status, status])
    })

    it('speaks a live turn before its row lands, and does not repeat it when the row lands', async () => {
      const h = harness(sentenceChunker)
      const first = 'Checking every listing found today.'
      const more = 'Opened the first one on screen now.'

      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'user-1-send', role: 'user' },
          { id: 'a1', role: 'assistant' }
        ],
        assistantId: 'a1',
        // Still streaming: the half-written sentence after it is held, the closed one is read.
        currentText: `${first} Opened the`,
        pending: true
      })

      expect(h.voiced()).toEqual([first])

      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: `${Math.floor(Date.now() / 1000)}.5-0-user`, role: 'user', rowId: 900, messageUid: 'landed' },
          { id: 'a1', role: 'assistant' }
        ],
        assistantId: 'a1',
        currentText: `${first}\n\n${more}`,
        pending: false
      })

      expect(h.voiced()).toEqual([first, more])
    })

    it('is not read again when the earlier turn was heard under its row id', async () => {
      const h = harness(sentenceChunker)

      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u1', role: 'user', rowId: 800 },
          { id: 'a1', role: 'assistant' }
        ],
        assistantId: 'a1',
        currentText: reply,
        pending: false
      })

      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u1', role: 'user', rowId: 800, messageUid: 'first' },
          { id: 'u2', role: 'user', rowId: 801, messageUid: 'second' },
          { id: 'a1', role: 'assistant' }
        ],
        assistantId: 'a1',
        currentText: reply,
        pending: false,
        previous: { userId: 'u1', currentText: '' }
      })

      expect(h.voiced()).toEqual([reply])
    })

    it('is not read again when it moved from several turns back', async () => {
      const h = harness(sentenceChunker)

      await h.core.sync({
        sessionId: 's1',
        messages: [
          { id: 'u1', role: 'user', rowId: 800 },
          { id: 'a1', role: 'assistant' }
        ],
        assistantId: 'a1',
        currentText: reply,
        pending: false
      })

      const moved: SpokenReplyMessage[] = [
        { id: 'u1', role: 'user', rowId: 800 },
        { id: 'u2', role: 'user', rowId: 801 },
        { id: 'u3', role: 'user', rowId: 802 },
        { id: 'u4', role: 'user', rowId: 803 },
        { id: 'a1', role: 'assistant' }
      ]

      await h.core.sync({
        sessionId: 's1',
        messages: moved,
        assistantId: 'a1',
        currentText: reply,
        pending: false,
        previous: { userId: 'u3', currentText: '' },
        earlier: [
          { userId: 'u2', currentText: '' },
          { userId: 'u1', currentText: '' }
        ]
      })

      expect(h.voiced()).toEqual([reply])
    })
  })

  describe('an old turn that resurfaces at the end of a rewritten transcript', () => {
    const heardPart = 'Brief read, the primary sources are located and the children are spawned.'
    const stale = 'Three children are running now, and I am verifying two schedule facts myself.'

    const rows: SpokenReplyMessage[] = [
      { id: 'u1', role: 'user', rowId: 800, messageUid: 'opening' },
      { id: 'a1', role: 'assistant' }
    ]

    it('is retired unread once the ledger has spoken from it', async () => {
      const h = harness(sentenceChunker)

      await h.core.sync({ sessionId: 's1', messages: rows, assistantId: 'a1', currentText: heardPart, pending: false })
      await h.core.sync({
        sessionId: 's1',
        messages: rows,
        assistantId: 'a1',
        currentText: `${heardPart}\n\n${stale}`,
        pending: false,
        resurfaced: true
      })

      expect(h.voiced()).toEqual([heardPart])
    })

    it('still reads a turn with no ledger history (a late notification row)', async () => {
      const h = harness(sentenceChunker)

      await h.core.sync({
        sessionId: 's1',
        messages: rows,
        assistantId: 'a1',
        currentText: stale,
        pending: false,
        resurfaced: true
      })

      expect(h.voiced()).toEqual([stale])
    })
  })
})

describe('a heard sentence merged into the next by a rewrite', () => {
  const lead =
    'Acme publishes a first-party integration guide on docs.example.com, and its opening line says both plans support this agent. '

  const heard =
    lead +
    'It even gives the exact setup — `model.provider custom`, `base_url = token-plan-{cn,sgp,ams}.example.com/v1`, `api_key = tp-xxxxx`. '

  const rewritten =
    lead +
    'It even gives the exact setup — `model.provider custom`, `base_url = token-plan-{cn,sgp,ams}.example.com/v1`, `api_key=*** And yes, **the older client is on the same supported list**, right alongside the other clients and Cherry Studio.'

  it('reads only the new tail, not the heard sentence again', async () => {
    let file = ''
    const plays: string[] = []

    const core = createDeliveryCore({
      ledger: createSpeechLedger({
        readText: () => file,
        appendLine: line => void (file += line),
        writeText: next => void (file = next),
        pruneDays: 0
      }),
      sink: {
        playSpan: async span => {
          plays.push(span.text)

          return { outcome: 'ended', started: true }
        }
      },
      chunk: continuousSentenceChunker
    })

    const messages: SpokenReplyMessage[] = [
      { id: 'u', role: 'user', rowId: 900 },
      { id: 'a', role: 'assistant' }
    ]

    const sync = (currentText: string) =>
      core.sync({ sessionId: 's', messages, assistantId: 'a', currentText, pending: false })

    await sync(heard)
    const before = plays.length

    await sync(rewritten)
    const after = plays.slice(before).join(' ')

    expect(after).toMatch(/^And yes/)
    expect(after).not.toContain('It even gives')
  })
})

describe('copied replies (store wrote rows twice)', () => {
  const msg = (id: string, role: 'user' | 'assistant', text: string, timestamp: number) =>
    ({ id, role, parts: [{ type: 'text', text }], timestamp }) as unknown as ChatMessage

  it('drops an assistant row that repeats an earlier one with the same timestamp', () => {
    const transcript = [
      msg('u1', 'user', 'check the billing', 100),
      msg('a1', 'assistant', 'Empty — the amount series shape differs. Let me inspect it raw:', 200),
      msg('u2', 'user', 'check the subscription too', 300),
      msg('a1-copy', 'assistant', 'Empty — the amount series shape differs. Let me inspect it raw:', 200),
      msg('a2', 'assistant', 'The subscription can give API access.', 400)
    ]

    expect(speechMessages(transcript).map(message => message.id)).toEqual(['u1', 'a1', 'u2', 'a2'])
  })

  it('keeps a genuine repeat written at a different time', () => {
    const transcript = [
      msg('u1', 'user', 'run it', 100),
      msg('a1', 'assistant', 'Done.', 200),
      msg('u2', 'user', 'again', 300),
      msg('a2', 'assistant', 'Done.', 400)
    ]

    expect(speechMessages(transcript)).toHaveLength(4)
  })
})
