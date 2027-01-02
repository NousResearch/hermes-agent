import { describe, expect, it } from 'vitest'

import { shouldStopVisualRowNavPropagation, visualRowNav } from '../components/textInput.js'
import { cursorLayout, offsetFromPosition } from '../lib/inputMetrics.js'

const segmenter = new Intl.Segmenter(undefined, { granularity: 'grapheme' })

function graphemeBoundaries(s: string): Set<number> {
  const out = new Set<number>([0, s.length])

  for (const part of segmenter.segment(s)) {
    out.add(part.index)
    out.add(part.index + part.segment.length)
  }

  return out
}

describe('edgeCase15850: visualRowNav exact-width and word-wrap boundaries', () => {
  it('handles exact-width wraps at multiple widths (cols 2, 3, 5, 10)', () => {
    for (const cols of [2, 3, 5, 10]) {
      const text = 'x'.repeat(cols * 3)
      const row1 = visualRowNav(text, text.length, -1, cols)

      expect(row1).not.toBeNull()
      expect(cursorLayout(text, row1!, cols).line).toBe(1)
      expect(row1).toBe(cols * 2 - 1)

      const row0 = visualRowNav(text, row1!, -1, cols)

      expect(row0).not.toBeNull()
      expect(cursorLayout(text, row0!, cols).line).toBe(0)
      expect(row0).toBe(cols - 1)

      expect(visualRowNav(text, row0!, -1, cols)).toBeNull()
    }
  })

  it('keeps exact-width Down from row 0 col 4 landing on row 1 (not skipping to row 2)', () => {
    const text = 'abcdefghijklmno' // cols=5 → "abcde" | "fghij" | "klmno"
    const r1 = visualRowNav(text, 4, 1, 5)

    expect(r1).toBe(9)
    expect(cursorLayout(text, r1!, 5).line).toBe(1)

    const r2 = visualRowNav(text, r1!, 1, 5)

    expect(r2).toBe(14)
    expect(cursorLayout(text, r2!, 5).line).toBe(2)

    expect(visualRowNav(text, r2!, 1, 5)).toBeNull()
    expect(visualRowNav(text, text.length, 1, 5)).toBeNull()
  })

  it('preserves offsetFromPosition wrap-boundary semantics for mouse placement', () => {
    // Review point 1 asked not to alter inputMetrics.ts mouse-placement semantics.
    expect(offsetFromPosition('abcdefghij', 0, 5, 5)).toBe(5)
  })

  it('clamps Up from start/end of a longer word-wrapped line onto the shorter row above', () => {
    // "a bbbbbb" at cols=6 → row 0: "a " (0..2), row 1: "bbbbbb" (2..8)
    const text = 'a bbbbbb'
    const upFromRow1End = visualRowNav(text, 7, -1, 6)

    expect(upFromRow1End).toBe(1)
    expect(cursorLayout(text, upFromRow1End!, 6).line).toBe(0)

    const upFromRow1Start = visualRowNav(text, 2, -1, 6)

    expect(upFromRow1Start).toBe(0)
    expect(cursorLayout(text, upFromRow1Start!, 6).line).toBe(0)
  })

  it('handles trailing spaces at a word-wrap boundary', () => {
    // "ab   cdefg" at cols=5 → verify row transitions always land strictly on targetRow.
    const text = 'ab   cdefg'
    const cols = 5
    const lastRow = cursorLayout(text, text.length, cols).line

    expect(lastRow).toBeGreaterThanOrEqual(1)

    let cur = text.length
    let expectedRow = lastRow

    while (expectedRow > 0) {
      const next = visualRowNav(text, cur, -1, cols)

      expect(next).not.toBeNull()
      expect(cursorLayout(text, next!, cols).line).toBe(expectedRow - 1)
      cur = next!
      expectedRow -= 1
    }

    expect(visualRowNav(text, cur, -1, cols)).toBeNull()
  })

  it('handles exact-width soft wrap immediately followed by a hard newline', () => {
    // "abcde\nfghij" at cols=5 → row 0: "abcde", row 1: "fghij"
    const text = 'abcde\nfghij'

    expect(cursorLayout(text, 5, 5).line).toBe(0)
    expect(cursorLayout(text, 6, 5).line).toBe(1)

    const up = visualRowNav(text, text.length, -1, 5)

    expect(up).toBe(5)
    expect(cursorLayout(text, up!, 5).line).toBe(0)

    const down = visualRowNav(text, 5, 1, 5)

    expect(down).toBe(text.length)
    expect(cursorLayout(text, down!, 5).line).toBe(1)
  })

  it('handles hard newlines and empty lines without skipping rows', () => {
    expect(visualRowNav('\n', 1, -1, 5)).toBe(0)
    expect(cursorLayout('\n', 0, 5).line).toBe(0)
    expect(visualRowNav('\n', 0, 1, 5)).toBe(1)
    expect(cursorLayout('\n', 1, 5).line).toBe(1)

    expect(visualRowNav('a\n\nb', 3, -1, 5)).toBe(2)
    expect(cursorLayout('a\n\nb', 2, 5).line).toBe(1)
    expect(visualRowNav('a\n\nb', 2, -1, 5)).toBe(0)
    expect(cursorLayout('a\n\nb', 0, 5).line).toBe(0)

    expect(visualRowNav('abc\n', 4, -1, 5)).toBe(0)
    expect(cursorLayout('abc\n', 0, 5).line).toBe(0)
    expect(visualRowNav('\nabc', 0, 1, 5)).toBe(1)
    expect(cursorLayout('\nabc', 1, 5).line).toBe(1)
  })

  it('handles single-char lines, exact-fit lines, and down-from-end on multi-row hard wraps', () => {
    const text = 'abcde\nab\nfghij' // cols=5 → row 0: "abcde", row 1: "ab", row 2: "fghij"
    const downToShort = visualRowNav(text, 4, 1, 5)

    expect(downToShort).toBe(8) // end of "ab" (before '\n')
    expect(cursorLayout(text, downToShort!, 5).line).toBe(1)

    const downToFull = visualRowNav(text, downToShort!, 1, 5)

    expect(downToFull).toBe(11) // col 2 of "fghij"
    expect(cursorLayout(text, downToFull!, 5).line).toBe(2)
  })
})

describe('edgeCase15850: visualRowNav wide CJK, combining marks, and emoji', () => {
  it('navigates wide CJK exact-width and odd-width wraps on grapheme boundaries', () => {
    const exact = '你好世界' // width 8; at cols=4 → "你好" (0..2), "世界" (2..4)
    const upExact = visualRowNav(exact, exact.length, -1, 4)

    expect(upExact).toBe(1)
    expect(cursorLayout(exact, upExact!, 4).line).toBe(0)
    expect(graphemeBoundaries(exact).has(upExact!)).toBe(true)

    const downExact = visualRowNav(exact, 1, 1, 4)

    expect(downExact).toBe(3)
    expect(cursorLayout(exact, downExact!, 4).line).toBe(1)

    // Mixed ASCII + CJK at cols=3 where a wide char forces an early wrap.
    const mixed = 'a你b好c'
    const bounds = graphemeBoundaries(mixed)
    const lastRow = cursorLayout(mixed, mixed.length, 3).line

    for (let p = 0; p <= mixed.length; p += 1) {
      const curRow = cursorLayout(mixed, p, 3).line
      const up = visualRowNav(mixed, p, -1, 3)

      if (curRow === 0) {
        expect(up).toBeNull()
      } else if (up !== null) {
        expect(cursorLayout(mixed, up, 3).line).toBe(curRow - 1)
        expect(bounds.has(up)).toBe(true)
      }

      const down = visualRowNav(mixed, p, 1, 3)

      if (curRow === lastRow) {
        expect(down).toBeNull()
      } else if (down !== null) {
        expect(cursorLayout(mixed, down, 3).line).toBe(curRow + 1)
        expect(bounds.has(down)).toBe(true)
      }
    }
  })

  it('handles wide CJK chars at cols=1 without throwing or looping', () => {
    expect(() => visualRowNav('你好', 0, -1, 1)).not.toThrow()
    expect(() => visualRowNav('你好', 1, -1, 1)).not.toThrow()
    expect(() => visualRowNav('你好', 1, 1, 1)).not.toThrow()
    expect(() => visualRowNav('你好', 2, -1, 1)).not.toThrow()
    expect(visualRowNav('你好', 0, -1, 1)).toBeNull()
    expect(visualRowNav('你好', 2, 1, 1)).toBeNull()
  })

  it('clamps multi-combining-mark graphemes going both Up and Down without splitting clusters', () => {
    // Non-precomposable combining sequences: "b\u0301\u0302" (len 3, width 1) etc.
    const text = 'b\u0301\u0302d\u0301\u0302f\u0301\u0302h\u0301\u0302'
    const cols = 2
    const bounds = graphemeBoundaries(text)
    const up = visualRowNav(text, text.length, -1, cols)

    expect(up).not.toBeNull()
    expect(cursorLayout(text, up!, cols).line).toBe(0)
    expect(bounds.has(up!)).toBe(true)
    expect(up).toBe(3) // start of second grapheme "d\u0301\u0302"

    // wrapAnsi splits mid-cluster at offset 4: row 0 = "b\u0301\u0302d" (0..4),
    // row 1 = "\u0301\u0302f\u0301\u0302h\u0301\u0302" (4..12). Down from row 0 col 1 (offset 3)
    // lands on offset 6 (start of "f\u0301\u0302"), which is a grapheme boundary on row 1.
    const down = visualRowNav(text, 3, 1, cols)

    expect(down).not.toBeNull()
    expect(cursorLayout(text, down!, cols).line).toBe(1)
    expect(bounds.has(down!)).toBe(true)
    expect(down).toBe(6)
  })

  it('fails closed without throwing on precomposable NFD sequences normalized by wrap-ansi', () => {
    const nfd = 'e\u0301e\u0301e\u0301e\u0301'

    expect(() => visualRowNav(nfd, nfd.length, -1, 2)).not.toThrow()
    expect(() => visualRowNav(nfd, 0, 1, 2)).not.toThrow()
    const up = visualRowNav(nfd, nfd.length, -1, 2)

    if (up !== null) {
      expect(graphemeBoundaries(nfd).has(up)).toBe(true)
      expect(cursorLayout(nfd, up, 2).line).toBeLessThan(cursorLayout(nfd, nfd.length, 2).line)
    }
  })

  it('navigates emoji surrogate pairs, ZWJ sequences, and flags without splitting code points', () => {
    const samples = [
      { cols: 4, text: '😀😀😀😀' },
      { cols: 3, text: 'a😀b😀c' },
      { cols: 3, text: '🇺🇸🇬🇧🇯🇵' },
      { cols: 4, text: '👩🏽‍💻hi👩🏽‍💻' }
    ]

    for (const { cols, text } of samples) {
      const bounds = graphemeBoundaries(text)
      const lastRow = cursorLayout(text, text.length, cols).line

      for (const p of bounds) {
        const curRow = cursorLayout(text, p, cols).line
        const up = visualRowNav(text, p, -1, cols)

        if (curRow === 0) {
          expect(up).toBeNull()
        } else if (up !== null) {
          expect(cursorLayout(text, up, cols).line).toBe(curRow - 1)
          expect(bounds.has(up)).toBe(true)
        }

        const down = visualRowNav(text, p, 1, cols)

        if (curRow === lastRow) {
          expect(down).toBeNull()
        } else if (down !== null) {
          expect(cursorLayout(text, down, cols).line).toBe(curRow + 1)
          expect(bounds.has(down)).toBe(true)
        }
      }
    }
  })
})

describe('edgeCase15850: visualRowNav fail-closed boundary inputs', () => {
  it('handles empty text for arbitrary cursors, directions, and widths', () => {
    for (const p of [-10, 0, 5, Number.NaN, Number.POSITIVE_INFINITY]) {
      for (const cols of [-5, 0, 1, 5, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(visualRowNav('', p, -1, cols)).toBeNull()
        expect(visualRowNav('', p, 1, cols)).toBeNull()
      }
    }
  })

  it('handles non-finite and fractional cursors and widths without throwing', () => {
    const text = 'abcdefghij'

    for (const p of [-100, -1, 0, 1.7, 5, 10, 999, Number.NaN, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY]) {
      for (const cols of [-10, 0, 0.5, 1, 1.9, 5, 10, 80, Number.NaN, Number.POSITIVE_INFINITY]) {
        for (const dir of [-1, 1] as const) {
          expect(() => visualRowNav(text, p, dir, cols)).not.toThrow()
          const next = visualRowNav(text, p, dir, cols)

          if (next !== null) {
            expect(Number.isInteger(next)).toBe(true)
            expect(next).toBeGreaterThanOrEqual(0)
            expect(next).toBeLessThanOrEqual(text.length)
          }
        }
      }
    }
  })

  it('handles Infinity cols without throwing and returns null or a valid offset', () => {
    const text = 'abcdefghij'

    for (const dir of [-1, 1] as const) {
      expect(() => visualRowNav(text, 5, dir, Number.POSITIVE_INFINITY)).not.toThrow()
      const next = visualRowNav(text, 5, dir, Number.POSITIVE_INFINITY)

      if (next !== null) {
        expect(Number.isInteger(next)).toBe(true)
        expect(next).toBeGreaterThanOrEqual(0)
        expect(next).toBeLessThanOrEqual(text.length)
      }
    }
  })

  it('satisfies the row-change invariant across a matrix of inputs and widths', () => {
    const samples = [
      'abcdefghij',
      'abcdefghijklmno',
      'hi world',
      '123456 hi world',
      'ab cdefgh ijkl',
      'abcde\nfghij\nxy',
      '你好世界',
      'b\u0301d\u0301f\u0301h\u0301',
      'x\u0301b\u0301 d\u0301f\u0301h\u0301j\u0301'
    ]
    const widths = [1, 2, 3, 4, 5, 6, 7, 10]

    for (const text of samples) {
      const bounds = graphemeBoundaries(text)

      for (const cols of widths) {
        const lastRow = cursorLayout(text, text.length, cols).line

        for (const p of bounds) {
          const curRow = cursorLayout(text, p, cols).line

          for (const dir of [-1, 1] as const) {
            const targetRow = curRow + dir
            const next = visualRowNav(text, p, dir, cols)

            if (targetRow < 0 || targetRow > lastRow) {
              expect(next).toBeNull()
            } else if (next !== null) {
              expect(cursorLayout(text, next, cols).line).toBe(targetRow)
              expect(bounds.has(next)).toBe(true)
            }
          }
        }
      }
    }
  })

  it('stops propagation for plain Up/Down and does not stop for raw Shift+Arrow sequences', () => {
    const plainUp = { downArrow: false, shift: false, upArrow: true }
    const plainDown = { downArrow: true, shift: false, upArrow: false }

    expect(shouldStopVisualRowNavPropagation(plainUp, { keypress: { raw: '\x1b[A' } })).toBe(true)
    expect(shouldStopVisualRowNavPropagation(plainDown, { keypress: { raw: '\x1b[B' } })).toBe(true)
    expect(shouldStopVisualRowNavPropagation(plainUp, { keypress: { raw: '\x1b[1;3A' } })).toBe(true)
    expect(shouldStopVisualRowNavPropagation(plainUp, { keypress: { raw: '\x1b[1;5A' } })).toBe(true)
    expect(shouldStopVisualRowNavPropagation(plainUp, { keypress: { sequence: '\x1b[1;2A' } })).toBe(false)
    expect(shouldStopVisualRowNavPropagation(plainDown, { keypress: { sequence: '\x1b[57353;2u' } })).toBe(false)
  })
})
