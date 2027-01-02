import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  _resetSettledTurnsForTests,
  captureSettleWatermark,
  noteTurnSettled,
  settledRunning,
  turnSettledSinceAnyView
} from './settled-turns'

describe('settle watermarks', () => {
  beforeEach(() => {
    _resetSettledTurnsForTests()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('does not treat a settle from before the watermark in the same millisecond as in-flight', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1000)
    noteTurnSettled('rt-same-ms', false)

    const watermark = captureSettleWatermark()
    const completed = () => turnSettledSinceAnyView('rt-same-ms', watermark)

    expect(completed()).toBe(false)
    expect(settledRunning(completed, false, true)).toBe(true)

    noteTurnSettled('rt-same-ms', false)

    expect(completed()).toBe(true)
    expect(settledRunning(completed, false, true)).toBe(false)
  })

  it('counts a settle even when the clock moves backwards after the watermark', () => {
    vi.useFakeTimers()
    vi.setSystemTime(10_000)
    const watermark = captureSettleWatermark()

    vi.setSystemTime(1_000)
    noteTurnSettled('rt-backward', false)

    expect(turnSettledSinceAnyView('rt-backward', watermark)).toBe(true)
  })
})
