import { describe, expect, it } from 'vitest'

import { continuousSentenceChunker, sentenceChunker } from '@/lib/speech-delivery/chunk'
import { createDeliveryCore } from '@/lib/speech-delivery/core'
import type { SpanCommit, SpeechLedger, SpeechSinkPort } from '@/lib/speech-delivery/types'
import { aggregateSentenceUnits, CONTINUOUS_SPEECH_POLICY, cutSentences, sanitizeTextForSpeech } from '@/lib/speech-text'

const TURN = [
  'The first thing to check is whether the gateway is actually reachable from this host.',
  'If the port is closed, nothing else in the pipeline can work, so fix that before anything else.',
  'Next, confirm the renderer is holding the connection it thinks it is holding.',
  'A stale socket is the usual cause of a reply that silently never arrives.',
  'Finally, watch the log while you reproduce the problem by hand rather than trusting a summary.',
  'That last point matters more than it sounds, because summaries hide the timing.',
  'Write down the exact timestamps of the open and the first frame.',
  'Then you can say with confidence where the gap really is.'
].join(' ')

const lengths = (spans: Array<{ text: string }>) => spans.map(s => s.text.length)

describe('continuous spans — fewer, larger, with a fast first span', () => {
  it('a multi-sentence turn yields FEWER and LARGER spans than one-per-sentence', () => {
    const before = sentenceChunker(TURN, 0, 0)
    const after = continuousSentenceChunker(TURN, 0, 0)
    const beforeLens = lengths(before)
    const afterLens = lengths(after)

    expect(after.length).toBeLessThan(before.length)
    expect(Math.min(...afterLens)).toBeGreaterThan(Math.min(...beforeLens))
  })

  it('the first span is still small enough to start promptly', () => {
    const spans = continuousSentenceChunker(TURN, 0, 0)
    const { sentences } = cutSentences(TURN, true)
    const longestSentence = Math.max(...sentences.map(s => s.length))

    // A span closes the moment it reaches the first target, so it can overshoot by at
    // most the sentence that pushed it over — never by a whole extra target.
    expect(spans[0].text.length).toBeLessThanOrEqual(CONTINUOUS_SPEECH_POLICY.firstTargetChars + longestSentence)
    expect(spans[0].text.length).toBeLessThan(CONTINUOUS_SPEECH_POLICY.targetChars)
    // ...and it is not degenerate either.
    expect(spans[0].text.length).toBeGreaterThan(0)
  })

  it('the 1-char `cutSentences` flush tail never becomes its own clip', () => {
    const text = 'This sentence is comfortably longer than the minimum so that it is cut correctly. \u2717'
    const before = sentenceChunker(text, 0, 0)
    const after = continuousSentenceChunker(text, 0, 0)

    expect(Math.min(...lengths(before))).toBeLessThanOrEqual(2) // the defect, demonstrated
    expect(after.every(s => !(s.text.trim().length <= 2 && !/[\p{L}\p{N}]/u.test(s.text.trim())))).toBe(true)
    expect(Math.min(...lengths(after))).toBeGreaterThan(2)
  })

  it('a shape that still yields content never emits a sub-24 span', () => {
    // Long sentence, then a short-but-real trailing sentence, then a stray marker.
    const text =
      'A first sentence that is long enough to be cut on its own boundary. ' +
      'A second sentence, also long enough to stand alone here. \u2717'

    const after = continuousSentenceChunker(text, 0, 0)

    expect(after.length).toBeGreaterThan(0)
    expect(Math.min(...lengths(after))).toBeGreaterThanOrEqual(CONTINUOUS_SPEECH_POLICY.minChars)
  })

  it('offsets are exact and the last span covers the whole turn (no trailing-whitespace ghost span)', () => {
    const text = `${TURN}\n`
    const spans = continuousSentenceChunker(text, 3, 100)

    expect(spans[0].seq).toBe(3)
    expect(spans[spans.length - 1].charRange.end).toBe(100 + text.length)

    let previousEnd = -1

    for (const span of spans) {
      if (previousEnd >= 0) {
        expect(span.charRange.start).toBe(previousEnd)
      }

      expect(span.charRange.end).toBeGreaterThan(span.charRange.start)
      previousEnd = span.charRange.end
    }

    expect(spans.map(span => span.text).join('')).toBe(text)
  })

  it('anti-drift: the chunker spans agree with aggregateSentenceUnits', () => {
    const spans = continuousSentenceChunker(TURN, 0, 0)
    const { sentences } = cutSentences(TURN, true)
    const units = aggregateSentenceUnits(sentences)

    expect(spans.length).toBe(units.length)
    expect(units.map(unit => unit.text).every((text, index) => spans[index].text.includes(text))).toBe(true)
    expect(spans.map(span => span.text).join('')).toBe(TURN)
  })
})

describe('a discarded/superseded clip is never committed PLAYED', () => {
  const makeLedger = () => {
    const rows: SpanCommit[] = []

    const ledger: SpeechLedger = {
      cursor: async turnId => {
        const mine = rows.filter(r => r.turnId === turnId)

        return {
          heardText: [...mine].sort((a, b) => a.seq - b.seq).map(r => r.text).join(' '),
          committedCharEnd: mine.reduce((m, r) => Math.max(m, r.charRange.end), 0),
          committedSpans: mine.length
        }
      },
      commit: async entry => {
        rows.push({ ...entry })
      },
      bind: async () => undefined,
      halt: async () => undefined,
      claim: async () => true
    }

    return { ledger, rows }
  }

  it('a span that was superseded/discarded (no observed start) is NOT committed as played', async () => {
    const { ledger, rows } = makeLedger()

    let call = 0

    // Two spans. Span 0 plays. Span 1's FIRST attempt is discarded (a superseded
    // candidate: no audio was ever observed), then the re-drive plays it for real.
    const sink: SpeechSinkPort = {
      playSpan: async span => {
        call += 1

        if (span.seq === 1 && call <= 2) {
          return { outcome: 'failed', started: false }
        }

        return { outcome: 'ended', started: true }
      }
    }

    const core = createDeliveryCore({
      chunk: continuousSentenceChunker,
      ledger,
      sink
    })

    const user = { id: 'u1', role: 'user' as const, rowId: 1 }
    const assistant = { id: 'a1', role: 'assistant' as const, rowId: 2 }

    const input = {
      assistantId: 'a1',
      currentText: TURN,
      messages: [user, assistant],
      pending: false,
      sessionId: 's1'
    }

    await core.sync(input)
    await core.sync(input)

    // The discarded attempt must appear NOWHERE in the ledger as played, and each
    // (turnId, seq) is committed at most once.
    const keys = rows.map(r => `${r.turnId}#${r.seq}`)

    expect(new Set(keys).size).toBe(keys.length)
    expect(rows.every(r => r.status === 'played')).toBe(true)
    // Nothing is committed for a span that never produced audio: the first commit is
    // span 0, and span 1 is committed only from the attempt that actually started.
    expect(rows.length).toBeGreaterThan(0)
    expect(Math.min(...rows.map(r => r.seq))).toBe(0)
  })
})

describe('every span carries something speakable', () => {
  it('a URL-only paragraph is folded into its neighbour, never a clip of its own', () => {
    // Guard: sentence cutting attaches a bare link to the sentence before it, so even after a
    // full-size unit the link never becomes an unspeakable clip (which would be three instant
    // no-start misses and a spurious FAILED alert).
    const paragraph = 'The checksums match the ones published on the mirror, so the download is intact. '.repeat(5)
    const reply = `${paragraph.trim()}\n\nhttps://example.com/releases/2026/10/11/hermes-desktop-notes-and-checksums`
    const spans = continuousSentenceChunker(reply, 1, 0, { final: true })

    expect(spans.length).toBeGreaterThan(0)

    for (const span of spans) {
      expect(sanitizeTextForSpeech(span.text).trim()).not.toBe('')
    }

    // Folded, not dropped: the spans still cover the whole turn.
    expect(spans.map(span => span.text).join('')).toBe(reply)
  })
})

