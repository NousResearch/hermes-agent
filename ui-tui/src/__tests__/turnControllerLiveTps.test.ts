import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { turnController } from '../app/turnController.js'
import { resetTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'

// The status bar's live delta-rate counter must move during the reasoning
// phase too. `reasoning.delta` and `message.delta` are separate event streams
// that run back to back inside one turn; sampling only content leaves the bar
// frozen on the previous call's average for the whole thinking phase.
describe('turnController live delta-rate sampling', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    resetUiState()
    resetTurnState()
    turnController.fullReset()
    patchUiState({ liveTps: null, showReasoning: true })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  const feedReasoning = (deltas: number, stepMs: number) => {
    let now = 0

    for (let i = 0; i < deltas; i++) {
      now += stepMs
      vi.setSystemTime(now)
      turnController.recordReasoningDelta('thinking ')
    }

    return now
  }

  it('sets a live rate from reasoning deltas alone, before any content delta', () => {
    turnController.startMessage()
    expect(getUiState().liveTps).toBeNull()

    feedReasoning(40, 50)

    // The first rate waits a full second from the first delta (50 ms); the last
    // emit is at 1050 ms: 21 deltas over 1 s elapsed -> 21 d/s (2000 ms is still
    // under the 1 s throttle).
    expect(getUiState().liveTps).toBe(21)
  })

  it('keeps sampling reasoning deltas while display.show_reasoning is off', () => {
    patchUiState({ showReasoning: false })
    turnController.startMessage()

    feedReasoning(40, 50)

    expect(getUiState().liveTps).toBe(21)
  })

  it('drops back to the server average when the stream goes quiet', () => {
    turnController.startMessage()
    feedReasoning(21, 50)
    // 21 deltas over the 1 s elapsed since the first one -> 21 d/s.
    expect(getUiState().liveTps).toBe(21)

    // Tool calls and the gap before a content stream can last seconds; a frozen
    // instantaneous rate is worse than no rate at all.
    vi.advanceTimersByTime(2300)

    expect(getUiState().liveTps).toBeNull()
  })

  it('falls back to the server average once a fast burst gives way to a sparse stream', () => {
    turnController.startMessage()

    // 50 d/s for 3 s.
    for (let i = 0; i < 150; i++) {
      vi.advanceTimersByTime(20)
      turnController.recordReasoningDelta('thinking ')
    }

    expect(getUiState().liveTps).toBeGreaterThan(40)

    // One delta every 1.5 s (real rate ~0.7 d/s). The first one still sees the
    // burst tail in the 2 s window; from the second on the window holds fewer
    // than 3 deltas, so the bar must drop to the server average and stay
    // there. The 2.2 s decay timer is re-armed by every delta and never fires.
    vi.advanceTimersByTime(1500)
    turnController.recordReasoningDelta('thinking ')

    for (let i = 0; i < 6; i++) {
      vi.advanceTimersByTime(1500)
      turnController.recordReasoningDelta('thinking ')
      expect(getUiState().liveTps).toBeNull()
    }
  })

  it('clears the live rate when the turn starts over', () => {
    turnController.startMessage()
    feedReasoning(21, 50)
    expect(getUiState().liveTps).not.toBeNull()

    turnController.startMessage()
    expect(getUiState().liveTps).toBeNull()
  })
})
