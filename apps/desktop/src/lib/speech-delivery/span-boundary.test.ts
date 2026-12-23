import { describe, expect, it } from 'vitest'

import type { DeliverySpan } from './chunk'
import { continuousSentenceChunker } from './chunk'

const WORD = /[\p{L}\p{N}]/u

const runTogether = (spans: Array<{ text: string }>): number => {
  let n = 0

  for (let i = 0; i + 1 < spans.length; i += 1) {
    const left = spans[i].text
    const right = spans[i + 1].text

    if (WORD.test(left.slice(-1)) && WORD.test(right.slice(0, 1))) {
      n += 1
    }
  }

  return n
}

/** A boundary that falls INSIDE a word of the source text. */
const splitsInsideWord = (spans: DeliverySpan[], text: string): number => {
  let n = 0

  for (const span of spans) {
    const at = span.charRange.end

    if (at > 0 && at < text.length && WORD.test(text[at - 1]) && WORD.test(text[at])) {
      n += 1
    }
  }

  return n
}

const STREAMS: string[][] = [
  ['Wait — a problem I need to flag. Your steps — three, and', ' only', ' the first is real work.'],
  ['Ver', 'ifying the edit landed correctly before I restart.'],
  ['Checking the disk before restarting', ' ', 'the gateway.'],
  ['Loading', ' the diagnosis skill for exactly this.'],
  ['D', 'ispatching the reviewer on both questions.']
]

/** Fold the deltas one sync at a time, exactly as the hook does (each sync is a full sync of
 *  the current text with `final: false` until the last piece). */
const speakStream = (pieces: string[], chunker: (text: string, seq: number, base: number, opts?: { final?: boolean }) => DeliverySpan[]) => {
  const spoken: DeliverySpan[] = []
  let text = ''
  let committedCharEnd = 0
  let committedSpans = 0

  pieces.forEach((piece, index) => {
    text += piece
    const final = index === pieces.length - 1
    const suffix = text.slice(committedCharEnd)
    const spans = chunker(suffix, committedSpans, committedCharEnd, { final })

    for (const span of spans) {
      spoken.push(span)
    }

    if (spans.length > 0) {
      committedCharEnd = spans[spans.length - 1].charRange.end
      committedSpans += spans.length
    }
  })

  return { spoken, text }
}

describe('a span boundary must never fall inside a word', () => {
  it('never cuts inside a word and reproduces the text exactly', () => {
    for (const pieces of STREAMS) {
      const { spoken, text } = speakStream(pieces, continuousSentenceChunker)

      // The text may end mid-word only on the FINAL piece; by then nothing follows it.
      expect(splitsInsideWord(spoken, text)).toBe(0)
      expect(runTogether(spoken)).toBe(0)
      // No character is lost: the spoken spans, in order, ARE the text with its whitespace.
      expect(spoken.map(s => s.text).join('')).toBe(text)
    }
  })

  it('the fast-first-unit obeys the same rule: while streaming, nothing ends inside a word', () => {
    for (const pieces of STREAMS) {
      let text = ''

      for (const piece of pieces) {
        text += piece
        const spans = continuousSentenceChunker(text, 0, 0, { final: false })

        expect(splitsInsideWord(spans, text)).toBe(0)

        for (const span of spans) {
          expect(WORD.test(span.text.slice(-1)) && !/[\s.!?…。！？]/u.test(text[span.charRange.end] ?? ' ')).toBe(false)
        }
      }
    }
  })

  it('CONTIGUOUS: every span text is exactly its charRange slice of the source', () => {
    const text = STREAMS[1].join('') + ' Then a whole extra sentence follows it here.'
    const spans = continuousSentenceChunker(text, 0, 0)

    let previousEnd = 0

    for (const span of spans) {
      expect(span.text).toBe(text.slice(span.charRange.start, span.charRange.end))
      expect(span.charRange.start).toBe(previousEnd)
      previousEnd = span.charRange.end
    }

    expect(previousEnd).toBe(text.length)
  })
})
