import { useCallback, useEffect, useRef, useState } from 'react'

/**
 * Row keys already present before a scrolled-up prepend. Newly prepended rows
 * outside this set render unvirtualized for one paint so layout/scroll-anchor
 * sees their real height and records contain-intrinsic-size:auto before they
 * ever skip off-screen (eliminating multi-thousand-px placeholder jumps).
 */
export function usePrependMeasurementKeys(
  sessionKey: string | null | undefined,
  renderBudget: number,
  structuralSignature: string
) {
  const [baselineKeys, setBaselineKeys] = useState<ReadonlySet<string> | null>(null)
  const [trackedSessionKey, setTrackedSessionKey] = useState(sessionKey)
  const visibleRowKeysRef = useRef<string[]>([])

  if (trackedSessionKey !== sessionKey) {
    setTrackedSessionKey(sessionKey)
    setBaselineKeys(null)
  }

  useEffect(() => {
    if (!baselineKeys) {
      return
    }

    let inner = 0

    const outer = requestAnimationFrame(() => {
      inner = requestAnimationFrame(() => setBaselineKeys(null))
    })

    return () => {
      cancelAnimationFrame(outer)
      cancelAnimationFrame(inner)
    }
  }, [baselineKeys, renderBudget, structuralSignature])

  const captureBaseline = useCallback(() => {
    if (visibleRowKeysRef.current.length > 0) {
      setBaselineKeys(new Set(visibleRowKeysRef.current))
    }
  }, [])

  return { baselineKeys, captureBaseline, visibleRowKeysRef }
}
