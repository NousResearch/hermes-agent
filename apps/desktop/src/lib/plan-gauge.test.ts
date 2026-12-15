import type { PlanUsage } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { planGaugeFromPlanUsage } from './plan-gauge'

const windowPlan = (gauges: NonNullable<PlanUsage['gauges']>): PlanUsage => ({ kind: 'usage_window', gauges })

const gauge = (label: string, used: number, resets_at_ms: null | number = null, scope = 'all') => ({
  label,
  left_fraction: 1 - used,
  resets_at_ms,
  scope,
  style: 'green'
})

describe('planGaugeFromPlanUsage', () => {
  it('accepts only a usage-window plan with an all-scope allowance', () => {
    expect(planGaugeFromPlanUsage({ kind: 'subscription_cap' })).toBeUndefined()
    expect(planGaugeFromPlanUsage(windowPlan([gauge('top_tier', 0.2, null, 'top_tier')]))).toBeUndefined()
    expect(planGaugeFromPlanUsage(null)).toBeUndefined()
  })

  it('prefers a full allowance over the day, because that is what stops the turn', () => {
    expect(planGaugeFromPlanUsage(windowPlan([gauge('day', 0.2), gauge('week', 1, 4_000_000_000_000)]))).toEqual({
      id: 'week',
      label: 'week',
      resets_at_ms: 4_000_000_000_000,
      used_bp: 10_000
    })
  })

  it("shows today's allowance while nothing is full", () => {
    expect(planGaugeFromPlanUsage(windowPlan([gauge('day', 0.2), gauge('week', 0.5)]))?.used_bp).toBe(2_000)
  })

  it('drops a gauge whose reset has passed', () => {
    expect(planGaugeFromPlanUsage(windowPlan([gauge('day', 0.2, 1_000)]), 2_000)).toBeUndefined()
  })
})
