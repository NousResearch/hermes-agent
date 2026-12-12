import { describe, expect, it, vi } from 'vitest'

import type { TranscriptKey } from '../lib/transcriptKeys.js'
import { handleTranscriptKey } from '../lib/transcriptKeys.js'

const key = (overrides: Partial<TranscriptKey> = {}): TranscriptKey => ({
  ctrl: false,
  downArrow: false,
  meta: false,
  pageDown: false,
  pageUp: false,
  shift: false,
  upArrow: false,
  ...overrides
})

const terminal = (viewport: null | number, rows?: number) =>
  ({
    scrollRef: { current: viewport === null ? null : { getViewportHeight: () => viewport } },
    stdout: { rows }
  }) as const

describe('handleTranscriptKey', () => {
  it('jumps a turn on Ctrl+↑ / Ctrl+↓ and consumes the key', () => {
    const jumpTurn = vi.fn()
    const scroll = vi.fn()

    expect(handleTranscriptKey(key({ ctrl: true, upArrow: true }), jumpTurn, scroll, terminal(40))).toBe(true)
    expect(handleTranscriptKey(key({ ctrl: true, downArrow: true }), jumpTurn, scroll, terminal(40))).toBe(true)
    expect(jumpTurn.mock.calls).toEqual([[-1], [1]])
    expect(scroll).not.toHaveBeenCalled()
  })

  it('leaves Alt combinations and plain arrows to their owners', () => {
    const jumpTurn = vi.fn()
    const scroll = vi.fn()

    expect(handleTranscriptKey(key({ ctrl: true, meta: true, upArrow: true }), jumpTurn, scroll, terminal(40))).toBe(false)
    expect(handleTranscriptKey(key({ upArrow: true }), jumpTurn, scroll, terminal(40))).toBe(false)
    expect(jumpTurn).not.toHaveBeenCalled()
    expect(scroll).not.toHaveBeenCalled()

    // Ctrl does not take Shift+arrow away from its row scroll.
    expect(handleTranscriptKey(key({ ctrl: true, shift: true, downArrow: true }), jumpTurn, scroll, terminal(40))).toBe(true)
    expect(scroll).toHaveBeenLastCalledWith(1)
  })

  it('scrolls one row on Shift+↑ / Shift+↓', () => {
    const jumpTurn = vi.fn()
    const scroll = vi.fn()

    expect(handleTranscriptKey(key({ shift: true, upArrow: true }), jumpTurn, scroll, terminal(40))).toBe(true)
    expect(handleTranscriptKey(key({ shift: true, downArrow: true }), jumpTurn, scroll, terminal(40))).toBe(true)
    expect(scroll.mock.calls).toEqual([[-1], [1]])
  })

  it('pages half a viewport, floored at four rows, falling back to the terminal rows', () => {
    const scroll = vi.fn()
    const jumpTurn = vi.fn()

    expect(handleTranscriptKey(key({ pageUp: true }), jumpTurn, scroll, terminal(40))).toBe(true)
    expect(scroll).toHaveBeenLastCalledWith(-20)

    expect(handleTranscriptKey(key({ pageDown: true }), jumpTurn, scroll, terminal(6))).toBe(true)
    expect(scroll).toHaveBeenLastCalledWith(4)

    expect(handleTranscriptKey(key({ pageDown: true }), jumpTurn, scroll, terminal(null, 12))).toBe(true)
    expect(scroll).toHaveBeenLastCalledWith(4)
  })

  it('consumes the jump even when no transcript handle is wired', () => {
    expect(handleTranscriptKey(key({ ctrl: true, downArrow: true }), undefined, vi.fn(), terminal(40))).toBe(true)
  })
})
