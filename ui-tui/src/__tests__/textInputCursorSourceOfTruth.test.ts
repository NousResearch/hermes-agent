import { describe, expect, it } from 'vitest'

import { fastAppendEffect, fastBackspaceEffect } from '../components/textInput.js'

// These tests exercise the real, exported `fastBackspaceEffect` and
// `fastAppendEffect` helpers that `textInput.tsx` calls at its fast-echo
// call sites — no source-text regex, no readFileSync.
describe('fastBackspaceEffect', () => {
  it('removes the last character, moves the cursor back one, and pairs the write with the advance delta', () => {
    const effect = fastBackspaceEffect('hello', 5)

    expect(effect.newValue).toBe('hell')
    expect(effect.newCursor).toBe(4)
    expect(effect.removed).toBe('o')
    // Both the stdout write and the noteCursorAdvance delta live on the
    // same returned object — a caller cannot apply `write` without also
    // having `advanceDelta` in hand, so the pairing can't silently drift.
    expect(effect.write).toBe('\b \b')
    expect(effect.advanceDelta).toBe(-1)
  })
})

describe('fastAppendEffect', () => {
  it('appends the text, advances the cursor by the inserted length, and pairs the write with the advance delta', () => {
    const effect = fastAppendEffect('hello', 5, ' world')

    expect(effect.newValue).toBe('hello world')
    expect(effect.newCursor).toBe(11)
    // The stdout write is exactly the inserted text, and the
    // noteCursorAdvance delta is bundled into the same object.
    expect(effect.write).toBe(' world')
    expect(effect.advanceDelta).toBe(' world'.length)
  })
})
