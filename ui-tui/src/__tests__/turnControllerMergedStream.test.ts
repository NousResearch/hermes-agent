import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'

// Contract for the merge of v1.1.1 and origin/main into pr/112370-streaming-tps:
// both sides rewrite the same two places of turnController — content-delta
// throughput sampling vs the first-delta immediate paint (recordMessageDelta),
// and the live-tps reset vs $turnOutcome.set(null) (startMessage). The existing
// suites pin one side each; these three cases pin both at once.
describe('turnController merged stream contract', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    resetUiState()
    resetTurnState()
    turnController.fullReset()
  })

  afterEach(() => {
    turnController.fullReset()
    vi.useRealTimers()
  })

  it('recordMessageDelta feeds the live delta-rate counter', () => {
    turnController.startMessage()

    for (let i = 1; i <= 21; i++) {
      vi.setSystemTime(i * 50)
      turnController.recordMessageDelta({ text: 'x' })
    }

    // The first rate waits a full second from the first delta (50 ms): at 1050 ms,
    // 21 deltas over 1 s elapsed -> 21 d/s.
    expect(getUiState().liveTps, 'content deltas must be sampled into liveTps').toBe(21)
  })

  it('paints the first visible content delta immediately', () => {
    patchUiState({ streaming: true })
    turnController.recordMessageDelta({ text: 'Hel' })

    expect(getTurnState().streaming, 'first visible delta paints without waiting for a timer').toBe('Hel')
  })

  it('startMessage clears the live delta rate and the previous turn outcome', async () => {
    // Imported here so the file still loads on the pre-merge branch, where
    // ../lib/programStatus.js does not exist yet.
    const { $turnOutcome } = await import('../lib/programStatus.js')

    $turnOutcome.set({ state: 'done' })
    patchUiState({ liveTps: 12.5 })
    turnController.startMessage()

    expect(getUiState().liveTps, 'startMessage must drop the live rate').toBeNull()
    expect($turnOutcome.get(), 'startMessage must clear the previous turn outcome').toBeNull()
  })
})
