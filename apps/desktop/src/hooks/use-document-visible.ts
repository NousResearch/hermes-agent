import { useEffect, useState } from 'react'

/** True when the document is visible (or in non-DOM environments such as unit tests). */
export function isDocumentVisible(): boolean {
  return typeof document === 'undefined' || document.visibilityState !== 'hidden'
}

/** Reactive wrapper around `document.visibilityState !== 'hidden'`. */
export function useDocumentVisible(): boolean {
  const [visible, setVisible] = useState(isDocumentVisible)

  useEffect(() => {
    if (typeof document === 'undefined') {
      return
    }

    const onVisibilityChange = () => setVisible(document.visibilityState !== 'hidden')

    document.addEventListener('visibilitychange', onVisibilityChange)

    return () => document.removeEventListener('visibilitychange', onVisibilityChange)
  }, [])

  return visible
}

/**
 * Compute the delay until the next countdown clock tick (#173870).
 *
 * Ticks every second only when a target is within 60 seconds; otherwise aligns
 * to the next minute boundary (clamped to `[1_000, 60_000]` ms) to cut idle
 * React state churn by ~60x.
 */
export function computeNextCountdownTickMs(nowMs: number, nextTargetsMs: readonly number[]): number {
  let soonest = Number.POSITIVE_INFINITY

  for (const target of nextTargetsMs) {
    if (!Number.isFinite(target)) {
      continue
    }

    const delta = target - nowMs

    if (delta > 0 && delta < soonest) {
      soonest = delta
    }
  }

  if (!Number.isFinite(soonest)) {
    return 60_000
  }

  if (soonest <= 60_000) {
    return 1_000
  }

  const remainder = soonest % 60_000

  return Math.max(1_000, Math.min(60_000, remainder || 60_000))
}
