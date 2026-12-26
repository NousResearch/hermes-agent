import { useCallback, useMemo, useRef } from 'react'

import type { ThreadScrollState } from '@/store/thread-scroll'

// Whether a backfill step may record its distance-from-bottom anchor. A
// settled load has a position the user chose. An UNSETTLED load only has one
// when it is pinned to the bottom: the settle loop rewrites scrollTop to the
// bottom every frame, so the measured distance is the truth and the restore
// effect re-pins in the same commit the taller tree lands in. An unsettled
// OFFSET load is still being applied — recording it would clobber the
// remembered offset with a way-point (#99920 regressed exactly this way).
export const shouldAnchorBeforePrepend = (settled: boolean, target: ThreadScrollState): boolean =>
  settled || target.kind === 'bottom'

// Where a prepend lands, as distance from the bottom. The prepend commits
// frames after its anchor was recorded (a transition); a reader who scrolled
// in between lands where they scrolled. Their scroll events were measured on
// the pre-prepend tree, so the live state is their distance from the bottom
// now. Landing on the recorded "bottom" snapped a reader who scrolled up while
// a chat was opening back down. A parked restore offset (an unsettled offset
// load) is not a reader position and keeps its recorded value.
export function prependLandingFromBottom(
  anchored: number | null,
  reader: ThreadScrollState,
  clientHeight: number,
  load: { settled: boolean; target: ThreadScrollState }
): number | null {
  if (anchored == null || !shouldAnchorBeforePrepend(load.settled, load.target)) {
    return anchored
  }

  return (reader.kind === 'bottom' ? 0 : reader.fromBottom) + clientHeight
}

/** Key identifying the commit in which the restore effect applied initialMetrics. */
export const makeRestoreCommitKey = (paneVisible: boolean, renderBudget: number, structuralSignature: string): string =>
  `${paneVisible ? 1 : 0}\0${renderBudget}\0${structuralSignature}`

/** Resolve prepend landing height, reading el.clientHeight only when an anchor needs it. */
export function resolvePrependAnchorLanding(
  anchored: number | null,
  reader: ThreadScrollState,
  el: HTMLElement | null,
  load: { settled: boolean; target: ThreadScrollState }
): number | null {
  const clientHeight =
    el && anchored != null && shouldAnchorBeforePrepend(load.settled, load.target) ? el.clientHeight : 0

  return prependLandingFromBottom(anchored, reader, clientHeight, load)
}

/** Apply a parked prepend landing once the scroll container grows tall enough. */
export function applyPrependAnchorIfGrown(
  el: HTMLElement | null,
  restoreFromBottom: number | null,
  anchorHeight: number | null,
  applyRestore: (() => void) | null
): boolean {
  if (
    !el ||
    restoreFromBottom == null ||
    el.scrollHeight <= (anchorHeight ?? 0) ||
    el.scrollHeight < restoreFromBottom
  ) {
    return false
  }

  if (applyRestore) {
    applyRestore()
  } else {
    el.scrollTop = el.scrollHeight - restoreFromBottom
  }

  return true
}

/** Tracks the commit in which the restore layout effect applied `initialMetrics`
 *  so sibling layout effects (first-paint fill, backfill anchor) reuse that read. */
export function useRestoreCommitTracker(paneVisible: boolean, renderBudget: number, structuralSignature: string) {
  const key = makeRestoreCommitKey(paneVisible, renderBudget, structuralSignature)
  const keyRef = useRef(key)
  keyRef.current = key
  const appliedRef = useRef<{ key: string; scrollHeight: number } | null>(null)

  const markApplied = useCallback((scrollHeight: number) => {
    appliedRef.current = { key: keyRef.current, scrollHeight }
  }, [])

  const readAppliedScrollHeight = useCallback((): null | number => {
    const applied = appliedRef.current

    return applied && applied.key === keyRef.current ? applied.scrollHeight : null
  }, [])

  const takeApplied = useCallback((): boolean => {
    const applied = appliedRef.current
    appliedRef.current = null

    return Boolean(applied && applied.key === keyRef.current)
  }, [])

  return useMemo(
    () => ({ markApplied, readAppliedScrollHeight, takeApplied }),
    [markApplied, readAppliedScrollHeight, takeApplied]
  )
}
