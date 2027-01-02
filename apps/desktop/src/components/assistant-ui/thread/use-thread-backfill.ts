import { type Dispatch, type RefObject, type SetStateAction, startTransition, useEffect } from 'react'

import { isScrollbarThumbDragging, onScrollbarThumbDragEnd } from './use-thread-resize-pin'

/** Estimate an unrendered settled turn's intrinsic height from its visual height
 *  weight (`turnHeightWeight`: folded work counts as one row, image/file
 *  attachments as a fixed card, base64 data URLs ignored). Once rendered, `auto`
 *  lets Chromium keep the exact measured height. */
export const estimateGroupIntrinsicHeightPx = (weight: number): number =>
  Math.max(120, Math.min(30_000, Math.round(weight * 75)))

/** Subscribe to a single scrollbar-thumb release on `el`, unsubscribing as soon
 *  as it fires so stale callbacks never linger across later drags. */
export function onceScrollbarThumbDragEnd(el: HTMLElement, onEnd: () => void): () => void {
  let stop: (() => void) | null = null
  stop = onScrollbarThumbDragEnd(el, () => {
    const unsubscribe = stop
    stop = null
    unsubscribe?.()
    onEnd()
  })

  return () => {
    const unsubscribe = stop
    stop = null
    unsubscribe?.()
  }
}

interface PrependRestoreOptions {
  applyRestoreRef: RefObject<(() => void) | null>
  /** Original value of `restoreFromBottomRef.current` captured before `prependLandingFromBottom`. */
  capturedAnchor?: number | null
  el: HTMLElement
  loadSettledRef: RefObject<boolean>
  restoreFromBottom: number
  restoreFromBottomRef: RefObject<number | null>
}

// Where the reader was, and where the prepend would land them, when it first landed under a held
// press. Lives until that press ends.
const deferredRestoreSnapshots = new WeakMap<
  HTMLElement,
  { anchor: number | null; restoreFromBottom: number; scrollHeight: number; scrollTop: number }
>()

/** Apply a prepend scroll-anchor immediately, or defer until thumb release if
 *  the user is dragging (keeping the first deferral's landing, scrollHeight and
 *  scrollTop for the same anchor so streamed growth or a second layout-effect run
 *  during the hold cannot shift or cancel the restore on release, while always
 *  clearing the pending ref so automatic edge paging cannot stay blocked). */
export function applyOrDeferPrependRestore({
  applyRestoreRef,
  capturedAnchor,
  el,
  loadSettledRef,
  restoreFromBottom,
  restoreFromBottomRef
}: PrependRestoreOptions): (() => void) | undefined {
  const anchor = capturedAnchor === undefined ? restoreFromBottomRef.current : capturedAnchor
  const apply = (scrollHeight: number, fromBottom: number) => {
    if (applyRestoreRef.current) {
      applyRestoreRef.current()
    } else {
      el.scrollTop = scrollHeight - fromBottom
    }
  }

  if (isScrollbarThumbDragging(el)) {
    let snapshot = deferredRestoreSnapshots.get(el)

    if (!snapshot || snapshot.anchor !== anchor) {
      snapshot = { anchor, restoreFromBottom, scrollHeight: el.scrollHeight, scrollTop: el.scrollTop }
      deferredRestoreSnapshots.set(el, snapshot)
      // Dropped with the press itself: a session switch can end this deferral without a release.
      onceScrollbarThumbDragEnd(el, () => deferredRestoreSnapshots.delete(el))
    }

    // Not this run's `restoreFromBottom`: by a second run it includes rows added below the reader.
    const { restoreFromBottom: landing, scrollHeight, scrollTop } = snapshot

    return onceScrollbarThumbDragEnd(el, () => {
      try {
        if (
          anchor !== null &&
          restoreFromBottomRef.current === anchor &&
          Math.abs(landing - anchor) <= 1 &&
          el.scrollTop === scrollTop
        ) {
          apply(scrollHeight, landing)
        }
      } finally {
        restoreFromBottomRef.current = null
        loadSettledRef.current = true
      }
    })
  }

  try {
    apply(el.scrollHeight, restoreFromBottom)
  } finally {
    restoreFromBottomRef.current = null
    loadSettledRef.current = true
  }

  return undefined
}

interface ThreadBackfillOptions {
  anchorBeforePrepend: () => void
  hasGroups: boolean
  hiddenCount: number
  nextBudget: (renderBudget: number, target: number) => number
  renderBudget: number
  scrollRef: RefObject<HTMLElement | null>
  setRenderBudget: Dispatch<SetStateAction<number>>
  settleActiveRef: RefObject<boolean>
  target: number
}

/** Backfill from the remount commit to `target` (the pane budget, or a page
 *  "Show earlier" raised it to) after that commit painted in bounded
 *  transition steps, pausing while the scrollbar thumb is held so `scrollHeight`
 *  and `scrollTop` stay steady under the pointer. */
export function useThreadBackfill({
  anchorBeforePrepend,
  hasGroups,
  hiddenCount,
  nextBudget,
  renderBudget,
  scrollRef,
  setRenderBudget,
  settleActiveRef,
  target
}: ThreadBackfillOptions): void {
  useEffect(() => {
    if (!hasGroups || renderBudget >= target) {
      return
    }

    let rafId = 0
    let waits = 0
    let stopThumbDrag: (() => void) | null = null

    const step = () => {
      const scroller = scrollRef.current

      if (isScrollbarThumbDragging(scroller) && scroller) {
        stopThumbDrag?.()
        stopThumbDrag = onceScrollbarThumbDragEnd(scroller, () => {
          stopThumbDrag = null
          rafId = requestAnimationFrame(step)
        })

        return
      }

      // The settle loop is still laying out the first paint. A backfill
      // commit in that same frame is the worst tab-switch task.
      if (settleActiveRef.current && waits++ < 20) {
        rafId = requestAnimationFrame(step)

        return
      }

      // Prepending shifts the visible rows; restore their anchor in the same
      // commit. With nothing hidden, an unconsumed anchor would pin a later append.
      if (hiddenCount > 0) {
        anchorBeforePrepend()
      }

      startTransition(() => setRenderBudget(budget => nextBudget(budget, target)))
    }

    rafId = requestAnimationFrame(step)

    return () => {
      stopThumbDrag?.()
      cancelAnimationFrame(rafId)
    }
  }, [
    anchorBeforePrepend,
    hasGroups,
    hiddenCount,
    nextBudget,
    renderBudget,
    scrollRef,
    setRenderBudget,
    settleActiveRef,
    target
  ])
}
