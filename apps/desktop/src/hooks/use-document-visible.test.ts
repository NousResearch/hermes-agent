import { describe, expect, it } from 'vitest'

import { computeNextCountdownTickMs } from './use-document-visible'

describe('computeNextCountdownTickMs', () => {
  it('ticks every minute when there are no future targets', () => {
    expect(computeNextCountdownTickMs(100_000, [])).toBe(60_000)
    expect(computeNextCountdownTickMs(100_000, [50_000])).toBe(60_000)
  })

  it('ticks every second when a target is within 60 seconds', () => {
    expect(computeNextCountdownTickMs(100_000, [115_000])).toBe(1_000)
    expect(computeNextCountdownTickMs(100_000, [160_000])).toBe(1_000)
  })

  it('aligns to the next minute boundary for distant targets', () => {
    expect(computeNextCountdownTickMs(0, [120_000])).toBe(60_000)
    expect(computeNextCountdownTickMs(0, [145_000])).toBe(25_000)
    expect(computeNextCountdownTickMs(0, [120_500])).toBe(1_000)
  })
})
