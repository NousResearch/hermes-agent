import { describe, expect, it } from 'vitest'

import { LIVE_WINDOW_MS, traceClock } from './agent-trace-model'

const trace = (startedAt: number, endedAt?: number) => ({ endedAt, startedAt, steps: [] })

describe('traceClock', () => {
  it('fills the width from the start, scrolls past the live window, then stops on the whole run', () => {
    const start = 1_000_000

    expect(traceClock([trace(start)], start + 60_000)).toEqual({ live: true, now: start + 60_000, windowMs: 60_000 })
    expect(traceClock([trace(start), trace(start, start + 5)], start + 3_600_000).windowMs).toBe(LIVE_WINDOW_MS)

    // However much later it is looked at, a finished run is the same picture.
    const done = [trace(start, start + 900_000), trace(start + 60_000, start + 1_200_000)]
    expect(traceClock(done, start + 9_000_000)).toEqual({ live: false, now: start + 1_200_000, windowMs: 1_200_000 })
  })
})
