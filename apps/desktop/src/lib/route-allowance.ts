import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared'

import type { Translations } from '@/i18n'

import { relativeTime } from './time'

/** One allowance window of the focused route's plan: a share of a subscription, never tokens. */
export interface RouteAllowanceWindow {
  /** The server's window id (`day`, `week`, … on a Nous plan; the provider's own label otherwise). */
  id: string
  /** Server-sent display title, when it has one. */
  title?: string
  usedFraction: number
  resetsAtMs: null | number
}

export type RouteAllowance =
  | { provider: string; state: 'live'; windows: RouteAllowanceWindow[] }
  /** The last good reading after a refresh failed: dated, with why and when it may be read again. */
  | {
      asOfMs: number
      /** When the reading reaches its bounded age and is no longer shown. */
      expiresAtMs: number
      provider: string
      reason: 'failed' | 'throttled'
      retryAtMs: null | number
      state: 'stale'
      windows: RouteAllowanceWindow[]
    }
  | { provider: string; state: 'unavailable' }

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function clamp(value: number) {
  return Math.min(1, Math.max(0, value))
}

function routeRow(options: ModelOptionsResult): ModelOptionProvider | undefined {
  const slug = options.provider?.trim().toLowerCase()

  const matches = options.providers.filter(row => (slug ? row.slug === slug : row.is_current))

  return matches.length === 1 ? matches[0] : undefined
}

function planWindows(row: ModelOptionProvider): RouteAllowanceWindow[] {
  return (row.plan_usage?.gauges ?? [])
    .filter(gauge => finite(gauge.left_fraction))
    .map(gauge => ({
      id: gauge.label,
      resetsAtMs: finite(gauge.resets_at_ms) && gauge.resets_at_ms > 0 ? gauge.resets_at_ms : null,
      title: gauge.title,
      usedFraction: clamp(1 - gauge.left_fraction)
    }))
}

function parsedMs(iso: null | string | undefined): null | number {
  const ms = iso ? Date.parse(iso) : NaN

  return Number.isFinite(ms) ? ms : null
}

function providerWindows(windows: NonNullable<ModelOptionProvider['usage']>['windows']): RouteAllowanceWindow[] {
  return (windows ?? [])
    .filter(window => finite(window.used_percent))
    .map(window => ({
      id: window.label,
      resetsAtMs: parsedMs(window.resets_at),
      usedFraction: clamp(window.used_percent / 100)
    }))
}

/** When what is shown next changes on its own: the earliest shown window's reset (it drops out
 *  then) or a last reading's expiry; null when neither has a time. */
export function nextAllowanceResetMs(allowance: RouteAllowance | undefined): null | number {
  if (allowance?.state !== 'live' && allowance?.state !== 'stale') {
    return null
  }

  const resets = allowance.windows.flatMap(window => (window.resetsAtMs === null ? [] : [window.resetsAtMs]))

  if (allowance.state === 'stale') {
    resets.push(allowance.expiresAtMs)
  }

  return resets.length ? Math.min(...resets) : null
}

type AllowanceCopy = Translations['shell']['statusbar']['contextUsagePanel']['allowance']

/** Why a shown reading is a past one: when it was read and whether the usage endpoint throttled
 *  the refresh or it failed, with the next allowed try. One sentence each, punctuated by the
 *  locale's copy (a relative time may itself end in an abbreviation point), never an exhausted plan. */
export function staleAllowanceNote(
  copy: AllowanceCopy,
  reading: { asOfMs: number; reason: 'failed' | 'throttled'; retryAtMs: null | number },
  nowMs: number,
  locale: string
): string {
  const lastRead = copy.lastRead(relativeTime(reading.asOfMs, nowMs, locale))

  if (reading.retryAtMs === null) {
    return lastRead
  }

  const retry = relativeTime(Math.max(reading.retryAtMs, nowMs), nowMs, locale)
  const why = reading.reason === 'throttled' ? copy.throttled : copy.failed

  return `${lastRead} ${why(retry)}`
}

/** How often a shown past reading re-reads the clock so its age and next-try text stay current. */
export const STALE_NOTE_TICK_MS = 30_000

/**
 * The focused route's subscription allowance, read from the model catalog the session already
 * cached (never fetched here). Undefined when the route has none to show: an unmetered or local
 * route, a pay-as-you-go key, a multi-account pool (which login serves the next turn is not known
 * here, so any one account's numbers would be a guess), or an on-demand provider the picker has
 * not read. A window whose reset has passed is no longer current and is dropped. After a failed
 * or throttled refresh the backend's last good reading comes back as `stale`, dated, never live,
 * until its `expires_at`.
 */
export function routeAllowance(
  options: ModelOptionsResult | null | undefined,
  nowMs = Date.now()
): RouteAllowance | undefined {
  const row = options ? routeRow(options) : undefined

  if (!row || row.is_user_defined || row.usage?.accounts?.length) {
    return undefined
  }

  const provider = row.name || row.slug

  if (row.plan_usage?.kind === 'usage_window') {
    const windows = planWindows(row).filter(window => window.resetsAtMs === null || window.resetsAtMs > nowMs)

    return windows.length ? { provider, state: 'live', windows } : undefined
  }

  const usage = row.usage

  if (!usage) {
    return undefined
  }

  if (usage.unavailable) {
    return { provider, state: 'unavailable' }
  }

  const current = (window: RouteAllowanceWindow) => window.resetsAtMs === null || window.resetsAtMs > nowMs
  const windows = providerWindows(usage.windows).filter(current)

  if (windows.length) {
    return { provider, state: 'live', windows }
  }

  const last = usage.last_known
  const lastWindows = providerWindows(last?.windows).filter(current)
  const asOfMs = parsedMs(last?.as_of)
  const expiresAtMs = parsedMs(last?.expires_at)

  return last && lastWindows.length && asOfMs !== null && expiresAtMs !== null && expiresAtMs > nowMs
    ? {
        asOfMs,
        expiresAtMs,
        provider,
        reason: last.reason,
        retryAtMs: parsedMs(last.retry_at),
        state: 'stale',
        windows: lastWindows
      }
    : undefined
}
