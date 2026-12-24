import { type Dispatch, type RefObject, type SetStateAction, startTransition, useEffect } from 'react'

import { isScrollbarThumbDragging, onScrollbarThumbDragEnd } from './use-thread-resize-pin'

/** Estimate an unrendered turn's intrinsic height from its mounted paint weight
 *  (RENDER_WEIGHT_CHARS = 512 chars/unit; 75 px/unit fits measured desktop turns
 *  within ~10-21% across both ordinary ~930-char turns and huge 89k-char turns).
 *  Once rendered, `auto` lets Chromium keep the exact measured height. */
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
  el: HTMLElement
  loadSettledRef: RefObject<boolean>
  restoreFromBottom: number
  restoreFromBottomRef: RefObject<number | null>
}

/** Apply a prepend scroll-anchor immediately, or defer until thumb release if
 *  the user is dragging (applying only when scrollTop stayed still so a real
 *  drag is never yanked back). */
export function applyOrDeferPrependRestore({
  applyRestoreRef,
  el,
  loadSettledRef,
  restoreFromBottom,
  restoreFromBottomRef
}: PrependRestoreOptions): (() => void) | undefined {
  const apply = () => {
    if (applyRestoreRef.current) {
      applyRestoreRef.current()
    } else {
      el.scrollTop = el.scrollHeight - restoreFromBottom
    }
  }

  if (isScrollbarThumbDragging(el)) {
    const scrollTopAtPrepend = el.scrollTop

    return onceScrollbarThumbDragEnd(el, () => {
      if (restoreFromBottomRef.current !== restoreFromBottom) {
        return
      }

      if (el.scrollTop === scrollTopAtPrepend) {
        apply()
      }

      restoreFromBottomRef.current = null
      loadSettledRef.current = true
    })
  }

  apply()
  restoreFromBottomRef.current = null
  loadSettledRef.current = true

  return undefined
}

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
