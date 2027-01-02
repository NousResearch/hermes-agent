import type { PlanUsage } from '@hermes/shared'

import type { UsageStats } from '@/types/hermes'

export type PlanGauge = NonNullable<UsageStats['plan_gauge']>

/**
 * The status bar's one gauge from a usage-window plan's allowance list, chosen the way the backend
 * chooses it (``gateway/session_usage.py::plan_gauge``): a full allowance is what blocks, so it wins
 * over today's; otherwise today's, else the fullest. A gauge whose reset has passed is no longer
 * current, so the caller gets none rather than a stale percent.
 */
export function planGaugeFromPlanUsage(usage: PlanUsage | null | undefined, nowMs = Date.now()): PlanGauge | undefined {
  if (usage?.kind !== 'usage_window') {
    return undefined
  }

  const gauges = (usage.gauges ?? [])
    .filter(gauge => gauge.scope === 'all' || gauge.scope == null)
    .map(gauge => ({
      gauge,
      // The wire carries the remaining share; the status bar draws used basis points, like the
      // server's own gauge payload.
      used_bp: Math.round(Math.min(1, Math.max(0, 1 - gauge.left_fraction)) * 10_000)
    }))

  if (gauges.length === 0) {
    return undefined
  }

  const full = gauges.filter(entry => entry.used_bp >= 10_000)
  const chosen = full.length
    ? full.reduce((best, entry) => ((entry.gauge.resets_at_ms ?? 0) > (best.gauge.resets_at_ms ?? 0) ? entry : best))
    : (gauges.find(entry => entry.gauge.label === 'day') ??
      gauges.reduce((best, entry) => (entry.used_bp > best.used_bp ? entry : best)))
  const reset = chosen.gauge.resets_at_ms

  if (typeof reset === 'number' && reset > 0 && reset <= nowMs) {
    return undefined
  }

  return {
    id: chosen.gauge.label,
    label: chosen.gauge.title || chosen.gauge.label,
    resets_at_ms: reset ?? null,
    used_bp: chosen.used_bp
  }
}
