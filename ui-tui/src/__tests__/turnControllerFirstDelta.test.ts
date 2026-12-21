import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState } from '../app/uiStore.js'

// First-token latency: the first message.delta of a turn (or segment) must
// reach turn state synchronously so Ink paints it on the next frame, instead
// of waiting out the STREAM_*_BATCH_MS timer. Later deltas keep batching.
describe('turnController.recordMessageDelta — first delta paints immediately', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    resetTurnState()
    turnController.fullReset()
    patchUiState({ streaming: true })
  })

  afterEach(() => {
    turnController.fullReset()
    vi.useRealTimers()
  })

  it('publishes the first delta without a timer, then batches the rest', () => {
    turnController.recordMessageDelta({ text: 'Hel' })

    expect(getTurnState().streaming).toBe('Hel')

    turnController.recordMessageDelta({ text: 'lo' })

    expect(getTurnState().streaming).toBe('Hel')

    vi.runOnlyPendingTimers()

    expect(getTurnState().streaming).toBe('Hello')
  })

  it('paints the first delta of the next segment immediately too', () => {
    turnController.recordMessageDelta({ text: 'one' })
    turnController.flushStreamingSegment()
    turnController.recordMessageDelta({ text: 'two' })

    expect(getTurnState().streaming).toBe('two')
  })

  it('keeps the immediate paint for the first visible words, past blank lines and reasoning', () => {
    turnController.recordMessageDelta({ text: '\n\n' })
    turnController.recordMessageDelta({ text: 'Hi' })

    expect(getTurnState().streaming).toBe('Hi')

    turnController.flushStreamingSegment()
    turnController.recordMessageDelta({ text: '<think>plan' })
    turnController.recordMessageDelta({ text: '</think>Answer' })

    expect(getTurnState().streaming).toBe('Answer')
  })
})
