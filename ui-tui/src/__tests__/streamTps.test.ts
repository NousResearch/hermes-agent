import { describe, expect, it } from 'vitest'

import { createStreamTpsCounter } from '../app/streamTps.js'

describe('createStreamTpsCounter', () => {
  it('needs three samples before it reports, then emits once per second', () => {
    const counter = createStreamTpsCounter()

    // First call passes the throttle but holds a single sample.
    expect(counter.accumulate(0)).toBeUndefined()
    expect(counter.accumulate(200)).toBeUndefined()
    expect(counter.accumulate(400)).toBeUndefined()
    // Under the 1 s throttle: nothing, even with enough samples.
    expect(counter.accumulate(900)).toBeUndefined()

    // Five deltas over the 1 s elapsed since the first delta -> 5 / 1 = 5 d/s.
    // The 2 s window is not full yet, so the denominator is the real elapsed time.
    expect(counter.accumulate(1000)).toBe(5)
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

    // 3.2 s later only the 1500 sample is still inside the 2 s window; one
    // sample is not a rate. 3.3 s and 3.4 s are throttled under the 3.2 s emit.
    expect(counter.accumulate(3200)).toBeUndefined()
    expect(counter.accumulate(3300)).toBeUndefined()
    expect(counter.accumulate(3400)).toBeUndefined()
    // 3200, 3300, 3400 and this one survive the window; the stream started at
    // 0 (more than 2 s ago), so the full 2 s window is the denominator:
    // 4 / 2 = 2 d/s.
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

    // A new turn starts with one sample, then the throttle mutes the burst.
    expect(counter.accumulate(2000)).toBeUndefined()
    expect(counter.accumulate(2500)).toBeUndefined()
    expect(counter.accumulate(2600)).toBeUndefined()
    // Four samples over the 1 s elapsed since the new first delta -> 4 d/s.
    expect(counter.accumulate(3000)).toBe(4)
  })
})
