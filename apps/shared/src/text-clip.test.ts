import { describe, expect, it } from 'vitest'

import { clipEndUnits, clipUnits } from './text-clip'

const graphemes = (text: string) =>
  Array.from(new Intl.Segmenter(undefined, { granularity: 'grapheme' }).segment(text), ({ segment }) => segment)

const hasLoneSurrogate = (text: string) => /\p{Surrogate}/u.test(text)

describe('text clipping', () => {
  it('cuts only between whole characters, within the budget, for every cut point', () => {
    // Flags, skin tones, ZWJ families, keycaps, combining accents, CJK and astral symbols.
    const corpus = [
      '🇨🇳 每日简报',
      'hi 👋🏽 there',
      'a👨‍👩‍👧‍👦b',
      '1️⃣ step',
      'e\u0301te\u0301',
      '🧩🧩🧩 x',
      'plain ascii text',
      // Longer than the helper's look-ahead: flags pair up from the start of their run.
      `trip-${'🇯🇵'.repeat(30)}`
    ]

    for (const text of corpus) {
      const clusters = graphemes(text)

      for (let max = -1; max <= text.length + 1; max += 1) {
        for (const [clip, fromEnd] of [
          [clipUnits(text, max), false],
          [clipEndUnits(text, max), true]
        ] as const) {
          expect(clip.length).toBeLessThanOrEqual(Math.max(0, max))
          expect(hasLoneSurrogate(clip)).toBe(false)
          // The clip is exactly a run of the text's own clusters, the longest that fits.
          const kept = graphemes(clip)
          const expected = fromEnd ? clusters.slice(clusters.length - kept.length) : clusters.slice(0, kept.length)
          expect(kept).toEqual(expected)
          const next = fromEnd ? clusters[clusters.length - kept.length - 1] : clusters[kept.length]
          if (next !== undefined) {
            expect(clip.length + next.length).toBeGreaterThan(max)
          }
        }
      }
    }
  })
})
