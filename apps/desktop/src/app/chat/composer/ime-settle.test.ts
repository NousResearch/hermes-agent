import { describe, expect, it } from 'vitest'

import { IME_SETTLE_MS, inImeSettleWindow, isImeSettleKey } from './ime-settle'

describe('isImeSettleKey', () => {
  it('claims the keys a Zhuyin/Pinyin candidate list uses to pick a character', () => {
    for (const key of [' ', 'Spacebar', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', '1', '9', '0']) {
      expect(isImeSettleKey(key)).toBe(true)
    }
  })

  it('leaves Enter, Tab and Escape to the app — suppressing those reads as a dropped key', () => {
    for (const key of ['Enter', 'Tab', 'Escape']) {
      expect(isImeSettleKey(key)).toBe(false)
    }
  })

  it('leaves ordinary letters and multi-character key names alone', () => {
    for (const key of ['a', 'ㄊ', 'PageUp', 'Backspace', 'F5', '']) {
      expect(isImeSettleKey(key)).toBe(false)
    }
  })
})

describe('inImeSettleWindow', () => {
  it('is closed before any composition has been seen', () => {
    expect(inImeSettleWindow(1_000, 0)).toBe(false)
  })

  it('is open immediately after a composition event', () => {
    expect(inImeSettleWindow(1_000, 1_000)).toBe(true)
    expect(inImeSettleWindow(1_000 + IME_SETTLE_MS - 1, 1_000)).toBe(true)
  })

  it('closes once the window elapses, so a deliberate Space still chips', () => {
    expect(inImeSettleWindow(1_000 + IME_SETTLE_MS, 1_000)).toBe(false)
  })

  it('ignores a stamp in the future (clock jump / stale editor)', () => {
    expect(inImeSettleWindow(1_000, 5_000)).toBe(false)
  })
})
