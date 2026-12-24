import { beforeEach, describe, expect, it } from 'vitest'

import { $paletteUsage, frecency, MAX_BOOST, rankedUsage, recordPaletteUse, usageBoost } from './frecency'

const DAY = 86_400_000
const NOW = Date.UTC(2026, 11, 12)

beforeEach(() => {
  $paletteUsage.set({})
})

describe('palette frecency', () => {
  it('counts runs and keeps the last time', () => {
    recordPaletteUse('play', NOW - DAY)
    recordPaletteUse('play', NOW)

    expect($paletteUsage.get().play).toEqual({ count: 2, last: NOW })
  })

  it('halves a run every two weeks', () => {
    expect(frecency({ count: 4, last: NOW }, NOW)).toBe(4)
    expect(frecency({ count: 4, last: NOW - 14 * DAY }, NOW)).toBeCloseTo(2)
    expect(frecency(undefined, NOW)).toBe(0)
  })

  it('boosts within (0, MAX_BOOST) and grows with use', () => {
    const once = usageBoost({ count: 1, last: NOW }, NOW)
    const often = usageBoost({ count: 30, last: NOW }, NOW)

    expect(usageBoost(undefined, NOW)).toBe(0)
    expect(once).toBeGreaterThan(0)
    expect(often).toBeGreaterThan(once)
    expect(often).toBeLessThan(MAX_BOOST)
  })

  it('ranks by frecency: a recent habit passes an old one', () => {
    const usage = {
      old: { count: 20, last: NOW - 90 * DAY },
      fresh: { count: 3, last: NOW },
      faded: { count: 1, last: NOW - 365 * DAY }
    }

    expect(rankedUsage(usage, 5, NOW)).toEqual(['fresh', 'old'])
    expect(rankedUsage(usage, 1, NOW)).toEqual(['fresh'])
  })

  it('caps the record and drops the weakest rows', () => {
    for (let i = 0; i < 205; i++) {
      recordPaletteUse(`row-${i}`, NOW - (205 - i) * DAY)
    }

    const ids = Object.keys($paletteUsage.get())

    expect(ids).toHaveLength(200)
    expect(ids).not.toContain('row-0')
    expect(ids).toContain('row-204')
  })
})
