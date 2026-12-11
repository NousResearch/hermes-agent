import { describe, expect, it, vi } from 'vitest'

import { createTouchImeBreak, TOUCH_BREAK_FALLBACK_MS } from './touch-ime-break'

// A controllable clock: nothing fires until the test advances it, so the
// fallback and compositionend can be raced deterministically.
function clock() {
  const timers: { run: () => void; ms: number }[] = []

  return {
    schedule: (run: () => void, ms: number) => {
      timers.push({ run, ms })
    },
    advance() {
      const due = timers.splice(0, timers.length)
      for (const timer of due) {
        expect(timer.ms).toBe(TOUCH_BREAK_FALLBACK_MS)
        timer.run()
      }
    },
    /** Fire only the oldest armed timer — an earlier press's deadline. */
    advanceOne() {
      const timer = timers.shift()
      expect(timer?.ms).toBe(TOUCH_BREAK_FALLBACK_MS)
      timer?.run()
    }
  }
}

describe('a touch Return that arrives mid-composition', () => {
  it('lands the break when the composition ends, and the fallback then does nothing', () => {
    const time = clock()
    const break_ = createTouchImeBreak(time.schedule)
    const land = vi.fn()

    break_.note(land)
    expect(break_.pending).toBe(1)
    expect(land).not.toHaveBeenCalled()

    // The IME commits and compositionend arrives before the fallback fires.
    expect(break_.flush(land)).toBe(1)
    expect(land).toHaveBeenCalledTimes(1)
    expect(break_.pending).toBe(0)

    time.advance()
    expect(land).toHaveBeenCalledTimes(1)
  })

  it('lands the break on its own when the IME never ends the composition (Gboard)', () => {
    const time = clock()
    const break_ = createTouchImeBreak(time.schedule)
    const land = vi.fn()

    break_.note(land)
    time.advance()

    expect(land).toHaveBeenCalledTimes(1)
    expect(break_.pending).toBe(0)

    // A late compositionend must not land a second line for the same press.
    expect(break_.flush(land)).toBe(0)
    expect(land).toHaveBeenCalledTimes(1)
  })

  it('two Returns inside one fallback window are two lines, not one', () => {
    const time = clock()
    const break_ = createTouchImeBreak(time.schedule)
    const lines: number[] = []
    let height = 0
    const land = () => {
      height += 1
      lines.push(height)
    }

    break_.note(land)
    break_.note(land)
    expect(break_.pending).toBe(2)

    time.advance()
    expect(lines).toEqual([1, 2])
    expect(break_.pending).toBe(0)
  })

  it('lands every outstanding break on compositionend', () => {
    const time = clock()
    const break_ = createTouchImeBreak(time.schedule)
    const land = vi.fn()

    break_.note(land)
    break_.note(land)
    expect(break_.flush(land)).toBe(2)
    expect(land).toHaveBeenCalledTimes(2)
  })

  it('a blur or a send drops the intent, and the armed fallback stays quiet', () => {
    const time = clock()
    const break_ = createTouchImeBreak(time.schedule)
    const land = vi.fn()

    break_.note(land)
    break_.cancel()
    expect(break_.pending).toBe(0)

    time.advance()
    expect(land).not.toHaveBeenCalled()
    expect(break_.flush(land)).toBe(0)
  })

  // The token, not the counter, is what makes these two safe: with a shared
  // count an earlier press's timer decrements whatever is outstanding when it
  // fires, landing the *newer* press's break while its composition may still be
  // open — the exact split the deferral exists to prevent.
  it("an earlier press's timer does not land a later press's break", () => {
    const time = clock()
    const break_ = createTouchImeBreak(time.schedule)
    const land = vi.fn()

    // Press 1 arms at t=0 and commits at t=210 (compositionend beats the timer).
    break_.note(land)
    expect(break_.flush(land)).toBe(1)
    expect(land).toHaveBeenCalledTimes(1)

    // Press 2 arms at t=215, so its own deadline is t=435.
    break_.note(land)
    expect(break_.pending).toBe(1)

    // t=220: press 1's timer fires. Nothing is owed to it any more.
    time.advanceOne()
    expect(land).toHaveBeenCalledTimes(1)
    expect(break_.pending).toBe(1)

    // t=435: press 2's own deadline lands it.
    time.advanceOne()
    expect(land).toHaveBeenCalledTimes(2)
    expect(break_.pending).toBe(0)
  })

  it('a timer armed before a cancel does not land the next press either', () => {
    const time = clock()
    const break_ = createTouchImeBreak(time.schedule)
    const land = vi.fn()

    break_.note(land)
    break_.cancel()

    // Blur, re-focus and a Return 5 ms later: the old window is still armed.
    break_.note(land)

    time.advanceOne()
    expect(land).not.toHaveBeenCalled()
    expect(break_.pending).toBe(1)

    time.advanceOne()
    expect(land).toHaveBeenCalledTimes(1)
  })
})
