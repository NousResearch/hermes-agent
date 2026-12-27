import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'

// Contract for the merge of v1.1.1 and origin/main into pr/112370-streaming-tps:
// both sides rewrite the same two places of turnController — content-delta t/s
// sampling vs the first-delta immediate paint (recordMessageDelta), and the
// live-tps reset vs $turnOutcome.set(null) (startMessage). The existing suites
// pin one side each; these three cases pin both at once.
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

  it('recordMessageDelta feeds the live t/s counter', () => {
    turnController.startMessage()

    for (let i = 1; i <= 20; i++) {
      vi.setSystemTime(i * 50)
      turnController.recordMessageDelta({ text: 'x' })
    }

    // 20 deltas in the 2 s window -> 20 / 2 = 10 t/s.
    expect(getUiState().liveTps, 'content deltas must be sampled into liveTps').toBe(10)
  })

  it('paints the first visible content delta immediately', () => {
    patchUiState({ streaming: true })
    turnController.recordMessageDelta({ text: 'Hel' })

    expect(getTurnState().streaming, 'first visible delta paints without waiting for a timer').toBe('Hel')
  })

  it('startMessage clears the live t/s and the previous turn outcome', async () => {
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
