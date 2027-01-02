import { compactNumber, promptCacheLive, promptCacheNextChangeMs, promptCacheTimeLeft } from '@hermes/shared'
import { clipEndUnits } from '@hermes/shared/text-clip'
import { useEffect, useState } from 'react'

import { StableText } from '@/components/chat/stable-text'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { formatClock } from '@/lib/time'
import type { UsageStats } from '@/types/hermes'

export function formatDuration(elapsedMs: number): string {
  const totalSeconds = Math.max(0, Math.floor(elapsedMs / 1000))
  const seconds = totalSeconds % 60
  const minutes = Math.floor(totalSeconds / 60) % 60
  const hours = Math.floor(totalSeconds / 3600)
  const ss = String(seconds).padStart(2, '0')
  const mm = String(minutes).padStart(2, '0')

  return hours > 0 ? `${hours}:${mm}:${ss}` : `${minutes}:${ss}`
}

export function compactPath(path: string, max = 44): string {
  const trimmed = path.trim()

  if (trimmed.length <= max) {
    return trimmed
  }

  const segments = trimmed.split('/').filter(Boolean)

  if (segments.length < 2) {
    return `…${clipEndUnits(trimmed, max - 1)}`
  }

  const tail = segments.slice(-2).join('/')

  return tail.length + 2 >= max ? `…${clipEndUnits(tail, max - 1)}` : `…/${tail}`
}

export function contextBar(percent: number | undefined, width = 10): string {
  const bounded = Math.max(0, Math.min(100, percent ?? 0))
  const filled = Math.round((bounded / 100) * width)

  return `${'█'.repeat(filled)}${'░'.repeat(width - filled)}`
}

// `total` accumulates over every call; it never measures the current prompt.
export function usageContextLabel(
  usage: UsageStats,
  tokenSummary: (used: string, max: string) => string = (used, max) => `${used}/${max}`
): string {
  if (usage.context_used == null) {
    return ''
  }

  const used = `${usage.context_estimated ? '~' : ''}${compactNumber(usage.context_used)}`

  if (usage.context_max) {
    return tokenSummary(used, compactNumber(usage.context_max))
  }

  return usage.context_used > 0 ? `${used} tok` : ''
}

export function contextUsagePercent(usage: UsageStats): number | null {
  if (!usage.context_max || usage.context_used == null || usage.context_percent == null) {
    return null
  }

  return Math.max(0, Math.min(100, Math.round(usage.context_percent)))
}

export function contextBarLabel(usage: UsageStats): string {
  const pct = contextUsagePercent(usage)

  return pct === null ? '' : `[${contextBar(usage.context_percent)}] ${usage.context_estimated ? '~' : ''}${pct}%`
}

/** `87%` for a reported hit rate; '' when the backend omitted it (no cache
 *  reads yet, or a provider that doesn't report them). The backend already
 *  clamps and rounds, so this only guards a malformed/absent field. */
export function cacheHitLabel(usage: UsageStats): string {
  const pct = usage.cache_hit_pct

  return typeof pct === 'number' && Number.isFinite(pct) ? `${Math.round(pct)}%` : ''
}

/** `42 t/s` for the rolling throughput; '' before the first completed call. */
export function tokensPerSecondLabel(usage: UsageStats): string {
  const tps = usage.avg_tps

  return typeof tps === 'number' && Number.isFinite(tps) && tps > 0 ? `${Math.round(tps)} t/s` : ''
}

export function LiveDuration({ since }: { since: number | null | undefined }) {
  const [now, setNow] = useState(() => Date.now())

  useViewedInterval(() => setNow(Date.now()), 1000, Boolean(since))

  if (!since) {
    return null
  }

  return <StableText>{formatDuration(now - since)}</StableText>
}

/** The prompt cache's state now: live with its time left (`4m`), cold, or undefined while its window is
 *  unknown. Re-renders when the time left next changes and at the deadline, so the bar counts down and flips
 *  to cold on time; a keep-alive's `session.usage` frame moves the deadline. */
export function usePromptCacheState(warmUntil: number | undefined): { live?: boolean; timeLeft?: string } {
  const [clock, setClock] = useState(() => ({ now: Date.now(), warmUntil }))

  // A new deadline is judged against the time now, never a clock that stood still while the cache was unknown
  // (React re-renders before committing, so the render that saw the old clock never paints).
  if (clock.warmUntil !== warmUntil) {
    setClock({ now: Date.now(), warmUntil })
  }

  const now = clock.now
  const live = promptCacheLive(warmUntil, now)

  useEffect(() => {
    if (!live || warmUntil === undefined) {
      return
    }

    const id = setTimeout(
      () => setClock({ now: Date.now(), warmUntil }),
      Math.max(0, promptCacheNextChangeMs(warmUntil, Date.now()) - Date.now()) + 50
    )

    return () => clearTimeout(id)
  }, [live, now, warmUntil])

  return { live, timeLeft: live && warmUntil !== undefined ? promptCacheTimeLeft(warmUntil, now) : undefined }
}

/** `14:32`: when a live prompt cache goes cold, in the viewer's own clock. */
export function promptCacheUntilLabel(warmUntil: number, locale?: string): string {
  return formatClock(new Date(warmUntil * 1000), locale)
}
