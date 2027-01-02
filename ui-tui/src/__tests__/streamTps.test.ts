import { describe, expect, it } from 'vitest'

import { createStreamTpsCounter } from '../app/streamTps.js'

describe('createStreamTpsCounter', () => {
  it('needs three samples before it reports, then emits once per second', () => {
    const counter = createStreamTpsCounter()

    // Fewer than three samples: no valid estimate yet (null, not throttled).
    expect(counter.accumulate(0)).toBeNull()
    expect(counter.accumulate(200)).toBeNull()
    // Third sample, but the emit clock still holds the 1 s throttle.
    expect(counter.accumulate(400)).toBeUndefined()
    // Under the 1 s throttle: nothing, even with enough samples.
    expect(counter.accumulate(900)).toBeUndefined()

    // Five deltas over the 1 s elapsed since the first delta -> 5 / 1 = 5 d/s.
    // The 2 s window is not full yet, so the denominator is the real elapsed time.
    expect(counter.accumulate(1000)).toBe(5)
  })

  it('holds the first rate for a full throttle period on a real wall clock', () => {
    const counter = createStreamTpsCounter()
    const t0 = 1_767_225_600_000 // Date.now()-scale clock: the throttle must run from the burst start, not from 0

    expect(counter.accumulate(t0)).toBeNull()
    expect(counter.accumulate(t0 + 20)).toBeNull()
    // Three deltas in 40 ms would read 75 d/s: too short a span to report.
    expect(counter.accumulate(t0 + 40)).toBeUndefined()
    expect(counter.accumulate(t0 + 1000)).toBe(4)
  })

  it('drops samples older than the rolling window', () => {
    const counter = createStreamTpsCounter()

    counter.accumulate(0)
    counter.accumulate(100)
    counter.accumulate(200)
    // Four samples since t=0 over 1.1 s elapsed -> 4 / 1.1 = 3.6 d/s.
    expect(counter.accumulate(1100)).toBe(3.6)

    // Throttled: the previous emit was 400 ms ago, but the delta still counts
    // toward the rolling window.
    expect(counter.accumulate(1500)).toBeUndefined()

    // 3.2 s later the 1500 and 3200 samples are the only ones in the 2 s
    // window; two samples are not a rate (null, and it does not spend the
    // throttle slot).
    expect(counter.accumulate(3200)).toBeNull()
    // 1500, 3200 and 3300: three samples, >1 s since the 1100 emit; the stream
    // started at 0 (more than 2 s ago), so the full 2 s window is the
    // denominator: 3 / 2 = 1.5 d/s.
    expect(counter.accumulate(3300)).toBe(1.5)
    // Throttled under the 3300 emit.
    expect(counter.accumulate(3400)).toBeUndefined()
    // 3200, 3300, 3400 and this one survive the window: 4 / 2 = 2 d/s.
    expect(counter.accumulate(4400)).toBe(2)
  })

  it('switches to the 2 s window denominator once a burst spans it', () => {
    const counter = createStreamTpsCounter()

    counter.accumulate(0)
    counter.accumulate(700)
    // Three samples over 1.4 s elapsed -> 3 / 1.4 = 2.1 d/s.
    expect(counter.accumulate(1400)).toBe(2.1)

    // Throttled, then the 0 and 700 samples age out of the 2 s window.
    expect(counter.accumulate(2100)).toBeUndefined()

    // The burst is older than 2 s, so the denominator is the full window:
    // 1400, 2100 and 2800 -> 3 / 2 = 1.5 d/s.
    expect(counter.accumulate(2800)).toBe(1.5)
  })

  it('restarts from scratch after reset', () => {
    const counter = createStreamTpsCounter()

    counter.accumulate(0)
    counter.accumulate(500)
    // Three samples over 1 s elapsed -> 3 / 1 = 3 d/s.
    expect(counter.accumulate(1000)).toBe(3)

    counter.reset()

    // A new turn starts with too few samples for a rate (null).
    expect(counter.accumulate(2000)).toBeNull()
    expect(counter.accumulate(2500)).toBeNull()
    // The new burst's throttle runs from its first delta, as on a fresh counter.
    expect(counter.accumulate(2600)).toBeUndefined()
    // Four samples over the 1 s elapsed since the new first delta -> 4 d/s.
    expect(counter.accumulate(3000)).toBe(4)
  })

  // Fewer than MIN_SAMPLES deltas in the window is "no valid estimate", not
  // "keep what is shown": the caller must clear the live rate so the bar falls
  // back to the server average instead of freezing on a stale burst rate.
  it('returns null once a fast burst gives way to a sparse stream', () => {
    const counter = createStreamTpsCounter()
    let last: number | null | undefined

    // 50 d/s for 3 s.
    for (let t = 0; t <= 3000; t += 20) {
      last = counter.accumulate(t)
    }

    expect(last).not.toBeNull()

    // First sparse delta: the burst tail (2.5 s..3 s) is still in the window.
    expect(counter.accumulate(4500)).toEqual(expect.any(Number))

    // One delta every 1.5 s (real rate ~0.7 d/s): never 3 deltas in 2 s again.
    for (let t = 6000; t <= 30000; t += 1500) {
      expect(counter.accumulate(t)).toBeNull()
    }
  })

  it('clears a sparse stream even inside the throttle period', () => {
    const counter = createStreamTpsCounter()

    counter.accumulate(0)
    counter.accumulate(1)
    // Three samples in the window, 1999 ms elapsed -> a rate is emitted.
    expect(counter.accumulate(1999)).toBe(1.5)

    // 901 ms after the emit (throttled) the older samples have aged out and
    // one previous sample is left: no valid estimate beats the throttle.
    expect(counter.accumulate(2900)).toBeNull()
  })

  it('keeps undefined for a throttled call that still has enough samples', () => {
    const counter = createStreamTpsCounter()

    counter.accumulate(0)
    counter.accumulate(100)
    expect(counter.accumulate(1000)).toBe(3)
    expect(counter.accumulate(1200)).toBeUndefined()
  })
})
