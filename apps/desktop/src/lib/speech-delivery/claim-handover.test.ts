/** Two panes that show one chat share its reply without reading it twice, and a pane that stops
 *  reading hands the turn over instead of leaving it claimed. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore, type TurnSyncInput } from './core'
import type { SpanAttempt } from './types'

const FIRST = 'The first paragraph of the reply is long enough to be a clip of its own.'
const SECOND = 'The second paragraph follows it and is read by exactly one of the panes.'

const input: TurnSyncInput = {
  sessionId: 's',
  messages: [
    { id: 'u', role: 'user', rowId: 42 },
    { id: 'a', role: 'assistant' }
  ],
  assistantId: 'a',
  currentText: `${FIRST}\n\n${SECOND}`,
  pending: false
}

const newLedger = (now?: () => number) =>
  createSpeechLedger({ readText: () => '', appendLine: () => {}, writeText: () => {}, now, pruneDays: 0 })

describe('claim handover', () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it('releases an idle turn, so another pane reads it at once', async () => {
    const ledger = newLedger()
    const sink = { playSpan: async (): Promise<SpanAttempt> => ({ outcome: 'ended', started: true }) }
    const a = createDeliveryCore({ ledger, sink, windowId: 'pane-a' })

    await a.sync(input)
    expect(await ledger.claim('turn:42', 'pane-b')).toBe(false)

    a.release()
    expect(await ledger.claim('turn:42', 'pane-b')).toBe(true)
  })

  it('keeps a turn it is still reading until that reading ends', async () => {
    const ledger = newLedger()
    let finish = () => {}

    const a = createDeliveryCore({
      ledger,
      windowId: 'pane-a',
      sink: {
        playSpan: () =>
          new Promise(resolve => {
            finish = () => resolve({ outcome: 'ended', started: true })
          })
      }
    })

    const reading = a.sync({ ...input, currentText: FIRST })

    await vi.advanceTimersByTimeAsync(0)
    a.release()
    expect(await ledger.claim('turn:42', 'pane-b')).toBe(false)

    finish()
    await reading
    expect(await ledger.claim('turn:42', 'pane-b')).toBe(true)
  })

  it('cuts its clip when another window has taken the turn, and leaves the turn readable', async () => {
    let skew = 0
    const ledger = newLedger(() => Date.now() + skew)
    const cuts: string[] = []
    let cut = (_attempt: SpanAttempt) => {}

    const a = createDeliveryCore({
      ledger,
      windowId: 'pane-a',
      sink: {
        playSpan: () =>
          new Promise(resolve => {
            cut = resolve
          }),
        cutSpan: turnId => {
          cuts.push(turnId)
          cut({ outcome: 'interrupted', started: true })
        }
      }
    })

    const reading = a.sync(input)

    await vi.advanceTimersByTimeAsync(0)
    skew = 121_000 // this window's renewals stalled past the claim's lifetime
    expect(await ledger.claim('turn:42', 'pane-b')).toBe(true)
    await vi.advanceTimersByTimeAsync(30_000)
    await reading

    expect(cuts).toEqual(['turn:42'])
    expect(await ledger.cursor('turn:42')).toMatchObject({ committedSpans: 0 })
    expect((await ledger.cursor('turn:42')).halted).toBeFalsy()
  })
})
