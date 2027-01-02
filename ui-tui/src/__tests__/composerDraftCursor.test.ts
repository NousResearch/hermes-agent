import { describe, expect, it } from 'vitest'

import { placeInputCursor, takeInputCursor } from '../app/inputSelectionStore.js'
import { shouldFallThroughForScroll } from '../app/useInputHandlers.js'
import { isShiftArrowChord, shouldStopVisualRowNavPropagation } from '../components/textInput.js'

describe('value-bound draft cursor placement (inputSelectionStore)', () => {
  it('applies a placed cursor only once to the exact value it was placed for', () => {
    placeInputCursor('working draft', 7)

    expect(takeInputCursor('working draft')).toBe(7)
    expect(takeInputCursor('working draft')).toBeUndefined()
  })

  it('does NOT apply a placement bound to another value and consumes it', () => {
    placeInputCursor('draft A', 3)

    expect(takeInputCursor('draft B')).toBeUndefined()
    expect(takeInputCursor('draft A')).toBeUndefined()
  })
})

describe('isShiftArrowChord and shouldFallThroughForScroll', () => {
  const baseKey = {
    downArrow: false,
    pageDown: false,
    pageUp: false,
    shift: false,
    upArrow: false,
    wheelDown: false,
    wheelUp: false
  }
  const up = { ...baseKey, upArrow: true }
  const down = { ...baseKey, downArrow: true }
  const shiftUp = { ...baseKey, shift: true, upArrow: true }

  it('honors key.shift when the terminal reports it', () => {
    expect(isShiftArrowChord(shiftUp)).toBe(true)
    expect(shouldStopVisualRowNavPropagation(shiftUp)).toBe(false)
    expect(shouldFallThroughForScroll(shiftUp)).toBe(true)
  })

  it('detects CSI and kitty Shift+Arrow sequences when key.shift is false', () => {
    for (const raw of ['\x1b[1;2A', '\x1b[2A', '\x1b[1;2:1A', '\x1b[57352;2u']) {
      expect(isShiftArrowChord(up, { keypress: { raw } })).toBe(true)
      expect(shouldFallThroughForScroll(up, false, { keypress: { raw } })).toBe(true)
    }

    for (const sequence of ['\x1b[1;2B', '\x1b[2B', '\x1b[1;2:1B', '\x1b[57353;2u']) {
      expect(isShiftArrowChord(down, { keypress: { sequence } })).toBe(true)
      expect(shouldFallThroughForScroll(down, false, { keypress: { sequence } })).toBe(true)
    }
  })

  it('rejects plain arrows and non-Shift modifiers (Alt, Ctrl, Super, combos)', () => {
    for (const raw of [
      '\x1b[A',
      '\x1b[B',
      '\x1bOA',
      '\x1bOB',
      '\x1b[1;3A',
      '\x1b[1;3B',
      '\x1b[1;5A',
      '\x1b[1;5B',
      '\x1b[1;4A',
      '\x1b[1;6A',
      '\x1b[1;9A',
      '\x1b[57352;3u',
      '\x1b[57352;5u'
    ]) {
      expect(isShiftArrowChord(up, { keypress: { raw } })).toBe(false)
      expect(isShiftArrowChord(down, { keypress: { raw } })).toBe(false)
      expect(shouldFallThroughForScroll(up, false, { keypress: { raw } })).toBe(false)
    }

    // Non-vertical arrows must never match even with shift or raw ;2C/D.
    expect(isShiftArrowChord({ downArrow: false, shift: true, upArrow: false }, { keypress: { raw: '\x1b[1;2C' } })).toBe(
      false
    )
  })
})
