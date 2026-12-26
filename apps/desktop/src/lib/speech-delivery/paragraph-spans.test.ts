import { describe, expect, it } from 'vitest'

import { CONTINUOUS_SPEECH_POLICY, isDegenerateSpeechUnit } from '@/lib/speech-text'

import type { DeliverySpan, SpanChunker } from './chunk'
import { continuousSentenceChunker } from './chunk'

/** A realistic markdown reply: headings + a bullet list + prose, blank-line separated. */
const REPLY = [
  '**Findings**\n\n',
  'The gateway is up and the port is listening, so the first thing to rule out is a stale renderer socket rather than the backend itself.\n\n',
  'To confirm it you need exactly three observations:\n\n',
  '- the log line that shows the socket being opened\n',
  '- the matching line when it is torn down\n',
  '- and the absence of a reconnect between the two\n\n',
  'If all three hold the backend is innocent and the fault is in the renderer.'
].join('')

/** Stream `text` the way the delivery core does: the model has emitted `end` characters so
 *  far, only the UNSEEN suffix goes to the chunker, `startSeq` is the committed span count,
 *  and only the final piece is `final`. */
function speakStream(chunk: SpanChunker, text: string, pieceChars = 37): DeliverySpan[] {
  const spans: DeliverySpan[] = []
  let committed = 0

  for (let end = pieceChars; end < text.length + pieceChars; end += pieceChars) {
    const at = Math.min(end, text.length)
    const suffix = text.slice(committed, at)
    const final = at >= text.length
    const out = chunk(suffix, spans.length, committed, { final })

    for (const span of out) {
      spans.push(span)
      committed = span.charRange.end
    }

    if (final) {
      break
    }
  }

  return spans
}

const lengths = (spans: DeliverySpan[]): number[] => spans.map(s => s.text.length)
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length

describe('paragraph-sized spans', () => {
  const FLOOR = CONTINUOUS_SPEECH_POLICY.minChars

  it('short lines / headings / list items aggregate into LARGE paragraph units', () => {
    const spans = speakStream(continuousSentenceChunker, REPLY)
    const lens = lengths(spans)

    expect(spans.length).toBeLessThan(8)
    expect(mean(lens)).toBeGreaterThan(200)
    expect(lens.filter(l => l < 150).length).toBeLessThanOrEqual(1)
  })

  it('no span below the floor and no degenerate span', () => {
    const spans = speakStream(continuousSentenceChunker, REPLY)

    for (const span of spans) {
      expect(span.text.trim().length).toBeGreaterThanOrEqual(FLOOR)
      expect(isDegenerateSpeechUnit(span.text)).toBe(false)
    }
  })

  it('the small first unit fires ONCE per turn, not once per sync', () => {
    const spans = speakStream(continuousSentenceChunker, REPLY)
    const lens = lengths(spans)

    const laterShort = lens.slice(1).filter(l => l < CONTINUOUS_SPEECH_POLICY.targetChars)

    expect(laterShort.length).toBeLessThanOrEqual(1)
    expect(lens.length).toBeLessThanOrEqual(4)
  })

  it('spans stay contiguous source slices — the concatenation reproduces the reply', () => {
    const spans = speakStream(continuousSentenceChunker, REPLY)

    expect(spans.map(s => s.text).join('')).toBe(REPLY)

    for (let i = 1; i < spans.length; i += 1) {
      expect(spans[i].charRange.start).toBe(spans[i - 1].charRange.end)
      expect(spans[i].seq).toBe(i)
    }

    expect(spans[spans.length - 1].charRange.end).toBe(REPLY.length)
  })

  it('no span boundary splits a word', () => {
    const WORD = /[\p{L}\p{N}]/u

    const spans = speakStream(continuousSentenceChunker, REPLY)

    for (let i = 0; i + 1 < spans.length; i += 1) {
      expect(WORD.test(spans[i].text.slice(-1)) && WORD.test(spans[i + 1].text.slice(0, 1))).toBe(false)
    }

    for (const span of spans) {
      const at = span.charRange.end

      if (at > 0 && at < REPLY.length) {
        expect(WORD.test(REPLY[at - 1]) && WORD.test(REPLY[at])).toBe(false)
      }
    }
  })

  it('a whole-turn short reply is still emitted (audibility beats the floor)', () => {
    const spans = continuousSentenceChunker('ok', 0, 0, { final: true })

    expect(spans).toHaveLength(1)
    expect(spans[0].text).toBe('ok')
  })
})
