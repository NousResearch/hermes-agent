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

    // 40 deltas over 1.95 s elapsed (first delta at 50 ms, last at 2000 ms)
    // -> 40 / 1.95 = 20.5 d/s.
    expect(getUiState().liveTps).toBe(20.5)
  })

  it('keeps sampling reasoning deltas while display.show_reasoning is off', () => {
    patchUiState({ showReasoning: false })
    turnController.startMessage()

    feedReasoning(40, 50)

    expect(getUiState().liveTps).toBe(20.5)
  })

  it('drops back to the server average when the stream goes quiet', () => {
    turnController.startMessage()
    feedReasoning(20, 50)
    // 20 deltas over 0.95 s elapsed -> 20 / 0.95 = 21.1 d/s.
    expect(getUiState().liveTps).toBe(21.1)

    // Tool calls and the gap before a content stream can last seconds; a frozen
    // instantaneous rate is worse than no rate at all.
    vi.advanceTimersByTime(2300)

    expect(getUiState().liveTps).toBeNull()
  })

  it('clears the live rate when the turn starts over', () => {
    turnController.startMessage()
    feedReasoning(20, 50)
    expect(getUiState().liveTps).not.toBeNull()

    turnController.startMessage()
    expect(getUiState().liveTps).toBeNull()
  })
})
