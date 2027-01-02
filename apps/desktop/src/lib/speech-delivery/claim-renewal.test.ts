/**
 * A clip paused for longer than the claim's lifetime keeps its turn: the speaking window renews
 * its claim while it holds the clip, so no second window reads the same reply meanwhile.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore } from './core'

describe('claim renewal', () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it('holds the turn through a pause longer than the claim lifetime, and lets go afterwards', async () => {
    const ledger = createSpeechLedger({ readText: () => '', appendLine: () => {}, writeText: () => {}, pruneDays: 0 })
    let finish = () => {}

    const core = createDeliveryCore({
      ledger,
      windowId: 'window-a',
      sink: {
        playSpan: () =>
          new Promise(resolve => {
            finish = () => resolve({ outcome: 'ended', started: true })
          })
      }
    })

    const done = core.sync({
      sessionId: 's',
      messages: [
        { id: 'u', role: 'user', rowId: 42 },
        { id: 'a', role: 'assistant' }
      ],
      assistantId: 'a',
      currentText: 'A reply that is paused half way through.',
      pending: false
    })

    await vi.advanceTimersByTimeAsync(300_000)
    expect(await ledger.claim('turn:42', 'window-b')).toBe(false)

    finish()
    await done
    await vi.advanceTimersByTimeAsync(300_000)
    expect(await ledger.claim('turn:42', 'window-b')).toBe(true)
  })
})
