import { describe, expect, it } from 'vitest'

import { shouldStopVisualRowNavPropagation, visualRowNav } from '../components/textInput.js'
import { cursorLayout } from '../lib/inputMetrics.js'

describe('visualRowNav', () => {
  // ── Hard-newline cases (parity with lineNav) ──────────────────────────

  it('returns null for single-line input that fits in one row (up)', () => {
    expect(visualRowNav('hello', 3, -1, 80)).toBeNull()
  })

  it('returns null for single-line input that fits in one row (down)', () => {
    expect(visualRowNav('hello', 3, 1, 80)).toBeNull()
  })

  it('moves up across a hard newline preserving column', () => {
    // "hello\nworld", cols=80 → two visual rows, both under 80 chars
    // cursor at offset 9 = col 3 of "world" → col 3 of "hello" = offset 3
    expect(visualRowNav('hello\nworld', 9, -1, 80)).toBe(3)
  })

  it('moves down across a hard newline preserving column', () => {
    // cursor at offset 2 = col 2 of "hello" → col 2 of "world" = offset 8
    expect(visualRowNav('hello\nworld', 2, 1, 80)).toBe(8)
  })

  it('clamps to end of shorter destination line on up', () => {
    // "abc\nlong long text" — cursor at col 10 of line 1 → clamp to end of "abc"
    expect(visualRowNav('abc\nlong long text', 14, -1, 80)).toBe(3)
  })

  it('clamps to end of shorter destination line on down', () => {
    // "long long text\nabc" — cursor at col 10 → clamp to end of "abc"
    expect(visualRowNav('long long text\nabc', 10, 1, 80)).toBe(18)
  })

  it('returns null when on first line going up', () => {
    expect(visualRowNav('one\ntwo\nthree', 2, -1, 80)).toBeNull()
  })

  it('returns null when on last line going down', () => {
    expect(visualRowNav('one\ntwo\nthree', 10, 1, 80)).toBeNull()
  })

  // ── Soft-wrap cases (the new behavior) ────────────────────────────────

  it('navigates up within a soft-wrapped line', () => {
    // "abcdefghij" with cols=5 → visual rows: "abcde" (row 0), "fghij" (row 1)
    // cursor at offset 7 = 'h' → visual col 2 on row 1 → same col on row 0 = offset 2
    expect(visualRowNav('abcdefghij', 7, -1, 5)).toBe(2)
  })

  it('navigates down within a soft-wrapped line', () => {
    // "abcdefghij" with cols=5 → visual rows: "abcde" (row 0), "fghij" (row 1)
    // cursor at offset 2 = 'c' → visual col 2 on row 0 → same col on row 1 = offset 7
    expect(visualRowNav('abcdefghij', 2, 1, 5)).toBe(7)
  })

  it('returns null going up from first visual row of a soft-wrapped line', () => {
    // "abcdefghij" with cols=5 → cursor on row 0 → up returns null (history)
    expect(visualRowNav('abcdefghij', 2, -1, 5)).toBeNull()
  })

  it('returns null going down from last visual row of a soft-wrapped line', () => {
    // "abcdefgh" with cols=5 → rows: "abcde" (row 0), "fgh" (row 1)
    // cursor at offset 6 on row 1 → down returns null (no row 2)
    expect(visualRowNav('abcdefgh', 6, 1, 5)).toBeNull()
  })

  it('clamps column when soft-wrapped destination row is shorter', () => {
    // "abcdefgh" with cols=5 → rows: "abcde" (row 0, 5 chars), "fgh" (row 1, 3 chars)
    // cursor at offset 4 = 'e' → visual col 4 on row 0 → row 1 only has cols 0-2
    // should clamp to end of row 1 = offset 8 (end of string)
    expect(visualRowNav('abcdefgh', 4, 1, 5)).toBe(8)
  })

  it('clamps Up from end of exact-width soft-wrapped line onto row 0 (not shared wrap boundary)', () => {
    // "abcdefghij" at cols=5 → row 0: "abcde" (0..5), row 1: "fghij" (5..10).
    // offsetFromPosition(..., 0, 5, 5) returns 5, which cursorLayout assigns to row 1.
    // visualRowNav must clamp back to offset 4 so the cursor actually moves to row 0.
    const next = visualRowNav('abcdefghij', 10, -1, 5)

    expect(next).toBe(4)
    expect(cursorLayout('abcdefghij', next!, 5).line).toBe(0)
    // Up again from row 0 must return null (fall through to history).
    expect(visualRowNav('abcdefghij', next!, -1, 5)).toBeNull()
  })

  it('climbs step by step from the end of a 3-row exact-width soft-wrapped line', () => {
    const text = 'abcdefghijklmno'
    const row1 = visualRowNav(text, 15, -1, 5)

    expect(row1).toBe(9)
    expect(cursorLayout(text, row1!, 5).line).toBe(1)

    const row0 = visualRowNav(text, row1!, -1, 5)

    expect(row0).toBe(4)
    expect(cursorLayout(text, row0!, 5).line).toBe(0)
    expect(visualRowNav(text, row0!, -1, 5)).toBeNull()
  })

  it('clamps Up into a shorter word-wrapped destination row without staying on the current row', () => {
    // "hi world" at cols=6 wraps as row 0: "hi " (0..3), row 1: "world" (3..8).
    // Up from col 4 on row 1 (offset 7, 'd') overshoots row 0; offsetFromPosition
    // returns 3 (start of row 1), so visualRowNav must clamp to offset 2 on row 0.
    const text = 'hi world'
    const next = visualRowNav(text, 7, -1, 6)

    expect(next).toBe(2)
    expect(cursorLayout(text, next!, 6).line).toBe(0)

    const fromEnd = visualRowNav(text, text.length, -1, 6)

    expect(fromEnd).toBe(2)
    expect(cursorLayout(text, fromEnd!, 6).line).toBe(0)
  })

  it('clamps Down into a shorter word-wrapped middle row instead of skipping to the next row', () => {
    // "123456 hi world" at cols=7 wraps as:
    // row 0: "123456 " (0..7), row 1: "hi " (7..10), row 2: "world" (10..15).
    // Down from row 0 col 6 (offset 6) overshoots row 1 and must land on row 1 (offset 9), not row 2 (offset 10).
    const text = '123456 hi world'
    const next = visualRowNav(text, 6, 1, 7)

    expect(next).toBe(9)
    expect(cursorLayout(text, next!, 7).line).toBe(1)
  })

  // ── Mixed: hard newlines + soft wraps ─────────────────────────────────

  it('navigates down from a soft-wrapped row into a hard-newline row', () => {
    // "abcdefghij\nxy" with cols=5
    // visual rows: "abcde" (row 0), "fghij" (row 1), "xy" (row 2)
    // cursor at offset 7 = 'h' → visual col 2 on row 1 → row 2 col 2 = offset 13
    expect(visualRowNav('abcdefghij\nxy', 7, 1, 5)).toBe(13)
  })

  it('navigates up from a hard-newline row into a soft-wrapped row', () => {
    // "abcdefghij\nxy" with cols=5
    // visual rows: "abcde" (row 0), "fghij" (row 1), "xy" (row 2)
    // cursor at offset 11 = 'x' → visual col 0 on row 2 → row 1 col 0 = offset 5
    expect(visualRowNav('abcdefghij\nxy', 11, -1, 5)).toBe(5)
  })

  it('navigates across multiple soft-wrapped rows step by step', () => {
    // "abcdefghijklmno" with cols=5
    // visual rows: "abcde" (row 0), "fghij" (row 1), "klmno" (row 2)
    expect(visualRowNav('abcdefghijklmno', 12, -1, 5)).toBe(7)
    expect(visualRowNav('abcdefghijklmno', 7, -1, 5)).toBe(2)
    expect(visualRowNav('abcdefghijklmno', 2, -1, 5)).toBeNull()
  })

  // ── Edge cases ────────────────────────────────────────────────────────

  it('handles empty string', () => {
    expect(visualRowNav('', 0, -1, 80)).toBeNull()
    expect(visualRowNav('', 0, 1, 80)).toBeNull()
  })

  it('handles cols=1 (every character is its own visual row)', () => {
    // "abc" with cols=1 → rows: "a" (row 0), "b" (row 1), "c" (row 2)
    // cursor at offset 1 = 'b' → up → offset 0
    expect(visualRowNav('abc', 1, -1, 1)).toBe(0)
    // cursor at offset 1 = 'b' → down → offset 2
    expect(visualRowNav('abc', 1, 1, 1)).toBe(2)
  })

  it('handles cursor at end of string on a soft-wrap boundary', () => {
    // "abcde" with cols=5 fills exactly one visual row; cursor at offset 5
    // (end) stays on that row under wrap-ansi-aligned cursorLayout.
    expect(visualRowNav('abcde', 5, 1, 5)).toBeNull()
    expect(visualRowNav('abcde', 5, -1, 5)).toBeNull()
  })

  it('handles fail-closed boundary inputs (out-of-range cursor and cols <= 1)', () => {
    const beyond = visualRowNav('abcdefghij', 999, -1, 5)

    expect(beyond).toBe(4)
    expect(cursorLayout('abcdefghij', beyond!, 5).line).toBe(0)
    expect(visualRowNav('abcdefghij', -5, -1, 5)).toBeNull()
    expect(visualRowNav('abc', 1, -1, 0)).toBe(0)
    expect(visualRowNav('abc', 1, 1, -3)).toBe(2)
    expect(visualRowNav('abc', 1, -1, Number.NaN)).toBe(0)
  })

  it('clamps wide CJK graphemes onto a valid grapheme boundary on the target row', () => {
    // "你好世界" at cols=5 wraps as row 0: "你好" (0..2, width 4), row 1: "世界" (2..4, width 4).
    const text = '你好世界'
    const next = visualRowNav(text, text.length, -1, 5)

    expect(next).toBe(1)
    expect(cursorLayout(text, next!, 5).line).toBe(0)

    // Wide char at cols=1 produces a leading empty wrap line with no representable
    // offset; visualRowNav fails closed by returning null instead of throwing or looping.
    expect(visualRowNav('你a', 0, -1, 1)).toBeNull()
  })

  it('clamps combining-mark graphemes onto a grapheme start on the target row', () => {
    // Non-precomposable combining marks so wrap-ansi preserves code units verbatim:
    // "b\u0301d\u0301f\u0301h\u0301" at cols=2 splits at offset 3 (mid-grapheme inside "d\u0301").
    // visualRowNav must snap onto the grapheme boundary at offset 2 on row 0, never mid-grapheme.
    const hardWrapped = 'b\u0301d\u0301f\u0301h\u0301'
    const nextHard = visualRowNav(hardWrapped, hardWrapped.length, -1, 2)

    expect(nextHard).toBe(2)
    expect(cursorLayout(hardWrapped, nextHard!, 2).line).toBe(0)

    // Word-wrapped combining-mark row: "x\u0301b\u0301 d\u0301f\u0301h\u0301j\u0301" at cols=5
    // wraps as row 0: "x\u0301b\u0301 " (0..5, width 3), row 1: "d\u0301f\u0301h\u0301j\u0301" (5..13, width 4).
    const wordWrapped = 'x\u0301b\u0301 d\u0301f\u0301h\u0301j\u0301'
    const nextWord = visualRowNav(wordWrapped, wordWrapped.length, -1, 5)

    expect(nextWord).toBe(4)
    expect(cursorLayout(wordWrapped, nextWord!, 5).line).toBe(0)
  })
})

describe('shouldStopVisualRowNavPropagation — plain arrows vs Shift+Arrow scroll', () => {
  const plainUp = { downArrow: false, shift: false, upArrow: true }
  const plainDown = { downArrow: true, shift: false, upArrow: false }
  const shiftUp = { downArrow: false, shift: true, upArrow: true }
  const shiftDown = { downArrow: true, shift: true, upArrow: false }

  it('stops propagation for unmodified Up/Down so history does not also fire', () => {
    expect(shouldStopVisualRowNavPropagation(plainUp)).toBe(true)
    expect(shouldStopVisualRowNavPropagation(plainDown)).toBe(true)
  })

  it('does NOT stop propagation for Shift+Up/Down (transcript scroll)', () => {
    expect(shouldStopVisualRowNavPropagation(shiftUp)).toBe(false)
    expect(shouldStopVisualRowNavPropagation(shiftDown)).toBe(false)
    expect(shouldStopVisualRowNavPropagation(plainUp, { keypress: { raw: '\x1b[1;2A' } })).toBe(false)
    expect(shouldStopVisualRowNavPropagation(plainDown, { keypress: { raw: '\x1b[1;2B' } })).toBe(false)
  })

  it('does NOT stop propagation for non-arrow keys', () => {
    expect(shouldStopVisualRowNavPropagation({ downArrow: false, shift: false, upArrow: false })).toBe(
      false
    )
  })
})
