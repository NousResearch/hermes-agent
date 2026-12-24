import { type Dispatch, type RefObject, type SetStateAction, startTransition, useEffect } from 'react'

import { isScrollbarThumbDragging, onScrollbarThumbDragEnd } from './use-thread-resize-pin'

/** Estimate an unrendered turn's intrinsic height from its mounted paint weight
 *  (RENDER_WEIGHT_CHARS = 512 chars/unit; 75 px/unit fits measured desktop turns
 *  within ~10-21% across both ordinary ~930-char turns and huge 89k-char turns).
 *  Once rendered, `auto` lets Chromium keep the exact measured height. */
export const estimateGroupIntrinsicHeightPx = (weight: number): number =>
  Math.max(120, Math.min(30_000, Math.round(weight * 75)))

interface ThreadBackfillOptions {
  anchorBeforePrepend: () => void
  hasGroups: boolean
  hiddenCount: number
  nextBudget: (renderBudget: number, paneBudget: number) => number
  paneBudget: number
  renderBudget: number
  scrollRef: RefObject<HTMLElement | null>
  setRenderBudget: Dispatch<SetStateAction<number>>
  settleActiveRef: RefObject<boolean>
}

/** Backfill from the remount commit to the full budget after that commit painted
 *  in bounded transition steps, pausing while the scrollbar thumb is held so
 *  `scrollHeight` and `scrollTop` stay steady under the pointer. */
export function useThreadBackfill({
  anchorBeforePrepend,
  hasGroups,
  hiddenCount,
  nextBudget,
  paneBudget,
  renderBudget,
  scrollRef,
  setRenderBudget,
  settleActiveRef
}: ThreadBackfillOptions): void {
  useEffect(() => {
    if (!hasGroups || renderBudget >= paneBudget) {
      return
    }

    let rafId = 0
    let waits = 0
    let stopThumbDrag: (() => void) | null = null

    const step = () => {
      const scroller = scrollRef.current

      if (isScrollbarThumbDragging(scroller) && scroller) {
        stopThumbDrag?.()
        stopThumbDrag = onScrollbarThumbDragEnd(scroller, () => {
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

      startTransition(() => setRenderBudget(budget => nextBudget(budget, paneBudget)))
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
    paneBudget,
    renderBudget,
    scrollRef,
    setRenderBudget,
    settleActiveRef
  ])
}
