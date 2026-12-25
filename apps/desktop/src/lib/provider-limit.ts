import type { ModelOptionProvider, ProviderLimit, ProviderUsageAccount, ProviderUsageWindow } from '@hermes/shared'

import { DAY, fmtClock, fmtDayTime, startOfLocalDay } from '@/lib/time'

function parseMs(value: null | string | undefined): null | number {
  const ms = value ? Date.parse(value) : NaN

  return Number.isFinite(ms) ? ms : null
}

/** The provider's rate limit (`account`: the whole login is out, another model
 *  won't help; `models`: only those models are), or null when it has none or
 *  every reset has already passed, so a stale catalog clears itself. */
export function providerLimit(provider: ModelOptionProvider, nowMs = Date.now()): null | ProviderLimit {
  const limit = provider.limit

  if (!limit) {
    return null
  }

  if (limit.scope === 'account') {
    const resetMs = parseMs(limit.resets_at)

    return resetMs === null || resetMs > nowMs ? limit : null
  }

  const live = Object.entries(limit.models ?? {}).filter(([, at]) => (parseMs(at) ?? 0) > nowMs)

  return live.length > 0 ? { ...limit, models: Object.fromEntries(live) } : null
}

/** Account-wide reset time (ms) while the whole provider is limited. */
export function accountResetMs(provider: ModelOptionProvider, nowMs = Date.now()): null | number {
  const limit = providerLimit(provider, nowMs)

  return limit?.scope === 'account' ? (parseMs(limit.resets_at) ?? Number.POSITIVE_INFINITY) : null
}

/** This model's own reset time (ms) when only it is cooling down. */
export function modelResetMs(provider: ModelOptionProvider, model: string, nowMs = Date.now()): null | number {
  const limit = providerLimit(provider, nowMs)

  return limit?.scope === 'models' ? parseMs(limit.models?.[model]) : null
}

/** Remaining share at or under which a picker says the limit is close, and turns the chip amber. */
export const USAGE_NOTICE_PERCENT = 20
export const USAGE_WARN_PERCENT = 10

export interface UsageWindowView {
  label: string
  remaining: number
  resetMs: null | number
}

/** The provider's live usage windows (rolled-over ones dropped), in wire order, or null when it
 *  reports none. The chip picks its representative with {@link tightestUsageWindow}; this order
 *  is the tooltip's display order, so it must not be re-sorted here. */
export function usageWindows(provider: ModelOptionProvider, nowMs = Date.now()): null | UsageWindowView[] {
  // A provider-scoped observation describes one credential, never its siblings.
  if (provider.usage?.accounts?.length) {
    return null
  }

  const windows = liveUsageViews(provider.usage?.windows ?? [], nowMs)

  return windows.length > 0 ? windows : null
}

export interface LastKnownUsageView {
  asOfMs: number
  expiresAtMs: number
  reason: 'failed' | 'throttled'
  retryAtMs: null | number
  windows: UsageWindowView[]
}

/** The provider's last good reading after a failed or throttled refresh (rolled-over windows
 *  dropped), in wire order, or null once it expired. A dated reference only: never a live gauge.
 *  The chip picks its representative with {@link tightestUsageWindow}; this order is the
 *  tooltip's display order, so it must not be re-sorted here. */
export function lastKnownUsage(provider: ModelOptionProvider, nowMs = Date.now()): LastKnownUsageView | null {
  const last = provider.usage?.accounts?.length ? null : provider.usage?.last_known
  const asOfMs = parseMs(last?.as_of)
  const expiresAtMs = parseMs(last?.expires_at)
  const windows = last ? liveUsageViews(last.windows, nowMs) : []

  return last && asOfMs !== null && expiresAtMs !== null && expiresAtMs > nowMs && windows.length
    ? { asOfMs, expiresAtMs, reason: last.reason, retryAtMs: parseMs(last.retry_at), windows }
    : null
}

/** When a last reading changes on its own: its earliest window reset (that window drops out) or
 *  its expiry, whichever comes first. */
export function lastKnownChangeMs(last: LastKnownUsageView | null): null | number {
  if (!last) {
    return null
  }

  return Math.min(last.expiresAtMs, ...last.windows.flatMap(w => (w.resetMs === null ? [] : [w.resetMs])))
}

/** Live windows in wire order: non-finite percents and rolled-over resets dropped, nothing sorted. */
function liveUsageViews(windows: ProviderUsageWindow[], nowMs: number): UsageWindowView[] {
  return windows
    .filter(w => Number.isFinite(w.used_percent))
    .map(w => ({
      label: w.label,
      remaining: Math.max(0, Math.min(100, Math.round(100 - w.used_percent))),
      resetMs: parseMs(w.resets_at)
    }))
    .filter(w => w.resetMs === null || w.resetMs > nowMs)
}

/** Pool accounts keep their windows tightest-first by remaining: `PoolUsageTip` reads `[0]`. */
function liveUsageWindows(windows: ProviderUsageWindow[], nowMs: number): UsageWindowView[] {
  return liveUsageViews(windows, nowMs).sort((a, b) => a.remaining - b.remaining)
}

/** Tightest-first order for the chip's representative: least remaining, then the earliest
 *  dated reset (undated windows last, so a null never beats a real reset), then label. */
function compareTightestUsageWindow(a: UsageWindowView, b: UsageWindowView): number {
  if (a.remaining !== b.remaining) {
    return a.remaining - b.remaining
  }

  if (a.resetMs === null && b.resetMs !== null) {
    return 1
  }

  if (a.resetMs !== null && b.resetMs === null) {
    return -1
  }

  if (a.resetMs !== null && b.resetMs !== null && a.resetMs !== b.resetMs) {
    return a.resetMs - b.resetMs
  }

  return a.label < b.label ? -1 : a.label > b.label ? 1 : 0
}

/** The window the chip represents: the tightest one, without reordering the tooltip list. */
export function tightestUsageWindow(windows: readonly UsageWindowView[]): UsageWindowView | null {
  let tightest: UsageWindowView | null = null

  for (const window of windows) {
    if (!tightest || compareTightestUsageWindow(window, tightest) < 0) {
      tightest = window
    }
  }

  return tightest
}

export interface PoolAccountView {
  id: string
  label: string
  state: ProviderUsageAccount['state']
  resetMs: null | number
  windows: UsageWindowView[]
}

/** Keep unknown accounts unknown; a passed reset is not evidence of fresh quota. */
export function poolUsage(provider: ModelOptionProvider, nowMs = Date.now()) {
  const entries = provider.usage?.accounts

  if (!entries?.length) {
    return null
  }

  const accounts: PoolAccountView[] = entries.map(entry => {
    const resetMs = parseMs(entry.resets_at)
    const windows = liveUsageWindows(entry.windows ?? [], nowMs)
    const expired = resetMs !== null && resetMs <= nowMs
    const stale = entry.state === 'ready' && windows.length === 0

    return {
      id: entry.id,
      label: entry.label ?? '',
      windows,
      resetMs,
      state: expired || stale ? 'unknown' : entry.state
    }
  })

  const limited = accounts.filter(entry => entry.state === 'limited')

  return {
    accounts,
    limited: limited.length,
    // Each account's reset already includes ALL its exhausted windows.
    resetMs:
      limited.length === accounts.length
        ? Math.min(...limited.map(entry => entry.resetMs ?? Number.POSITIVE_INFINITY))
        : null
  }
}

/** `4:30 PM` today, `Oct 6, 9:00 AM` on another day. Infinity = unknown. */
export function formatReset(ms: number, nowMs = Date.now()): null | string {
  if (!Number.isFinite(ms)) {
    return null
  }

  return startOfLocalDay(ms) === startOfLocalDay(nowMs) || ms - nowMs < DAY / 4
    ? fmtClock.format(ms)
    : fmtDayTime.format(ms)
}
