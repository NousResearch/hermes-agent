import { type MutableRefObject, type RefObject, useCallback, useEffect, useRef, useState } from 'react'

import { onThreadPageScrollRequest, threadScrollEndTolerance } from '@/store/thread-scroll'

import {
  BOTTOM_EDGE_PX,
  resolveShowEarlierAction,
  shouldAutoShowEarlier,
  shouldAutoShowNewer,
  TOP_EDGE_PX
} from './transcript-window'
import { isScrollbarThumbDragging, markReaderInput, onScrollbarThumbDragEnd } from './use-thread-resize-pin'

/** How far a swipe from the bottom edge must drag before it counts as intent. */
const SWIPE_INTENT_PX = 24

/**
 * Whether an element between the wheel's target and the viewport owns the
 * wheel: it can still scroll that way, or it contains its overscroll
 * (`overscroll-behavior-y: contain | none`), so even at its edge the browser
 * never hands the gesture on to the transcript.
 */
function nestedScrollerTakes(event: WheelEvent, viewport: HTMLElement): boolean {
  for (let node = event.target as Element | null; node && node !== viewport; node = node.parentElement) {
    const style = node.scrollHeight > node.clientHeight ? getComputedStyle(node) : null

    if (!style || !/(auto|scroll)/.test(style.overflowY)) {
      continue
    }

    if (/^(contain|none)$/.test(style.overscrollBehaviorY)) {
      return true
    }

    if (event.deltaY > 0 ? node.scrollTop + node.clientHeight < node.scrollHeight - 1 : node.scrollTop > 0) {
      return true
    }
  }

  return false
}

interface TranscriptEdgePagingOptions {
  scrollRef: RefObject<HTMLElement | null>
  sessionKey?: string | null
  paneVisible: boolean
  hiddenCount: number
  olderAvailable: boolean
  isAtBottom: boolean
  isHistorical: boolean
  newerAvailable: boolean
  loadSettledRef: MutableRefObject<boolean>
  restoreFromBottomRef: MutableRefObject<number | null>
  cancelRestoreRef: MutableRefObject<(() => void) | null>
  stopScroll: () => void
  showEarlier: () => void
  expandNewerWindow: (beforeChange?: () => void) => void | Promise<boolean>
  requestToLatest: () => void
  /** Called before a newer page is requested: pin the rows the reader has mounted. */
  onNewerRequested: () => void
  /** Capture history position only when a cursor page is about to commit. */
  onNewerBeforeCommit?: () => void
  /** Release the page anchor when the focused composer routes keyboard scrolling here. */
  releaseHistoryLayout?: () => void
}

interface NewerPagePinOptions {
  /** Where the render budget alone would start the mounted groups. */
  budgetCut: number
  /** Each group's row key, as the rows render it. */
  groupKeys: readonly string[]
  /** Each group's paint weight, in render-budget units. */
  groups: readonly { weight: number }[]
  /**
   * An open historical window in a shown pane. A hidden pane keeps only its
   * clamped live-tail budget, and the restore path brings the reader back.
   */
  holding: boolean
  sessionKey: string | null | undefined
}

/**
 * A newer page lands below the reader, and the newest-first render budget cuts
 * whatever that page outweighs from the TOP of the mounted rows, the reader's
 * own included: a 120-row page has no paint-weight bound. Pin the first row the
 * reader had mounted, by row key (a re-read page keeps it), for the life of the
 * historical window; the cut may not pass it.
 *
 * `growBudget` grows the budget by one page of Show earlier from the rows
 * actually mounted: while the pin holds more rows than the budget covers, a
 * page grown from the budget alone would reveal nothing.
 */
export function useNewerPagePin({ budgetCut, groupKeys, groups, holding, sessionKey }: NewerPagePinOptions) {
  const [pin, setPin] = useState<{ key: string; sessionKey: string | null | undefined } | null>(null)
  const live = pin !== null && holding && pin.sessionKey === sessionKey

  if (pin !== null && !live) {
    setPin(null)
  }

  const pinned = live ? groupKeys.indexOf(pin.key) : -1
  const held = pinned >= 0 && pinned < budgetCut
  const hiddenCount = held ? pinned : budgetCut
  // A grown budget is at least a full page, whose cut leaves the newest group
  // out of its sum (firstVisibleGroupIndex), so the mounted weight does too.
  // Measure even when `hiddenCount === 0`: a 'window' expand (store window,
  // REST backfill, or history page) grows the budget before prepended turns
  // arrive, and MIN_VISIBLE_GROUPS can already hold heavy turns past
  // `renderBudget + paneBudget`, hiding every newly prepended turn on click.
  let mountedWeight = 0

  for (let i = hiddenCount; i < groups.length - 1; i++) {
    mountedWeight += groups[i].weight
  }

  const growBudget = useCallback(
    (budget: number, page: number) => Math.max(budget, mountedWeight) + page,
    [mountedWeight]
  )

  const pinFirstMountedRow = useCallback(() => {
    const key = groupKeys[hiddenCount]

    setPin(key === undefined ? null : { key, sessionKey })
  }, [groupKeys, hiddenCount, sessionKey])

  return { growBudget, hiddenCount, pinFirstMountedRow }
}

/**
 * Owns keyboard PageUp/PageDown and top/bottom edge auto-paging for the
 * transcript viewport, including forward paging through open historical
 * windows and returning seamlessly to the live tail at EOF.
 */
export function useTranscriptEdgePaging({
  scrollRef,
  sessionKey,
  paneVisible,
  hiddenCount,
  olderAvailable,
  isAtBottom,
  isHistorical,
  newerAvailable,
  loadSettledRef,
  restoreFromBottomRef,
  cancelRestoreRef,
  stopScroll,
  showEarlier,
  expandNewerWindow,
  requestToLatest,
  onNewerRequested,
  onNewerBeforeCommit,
  releaseHistoryLayout
}: TranscriptEdgePagingOptions) {
  const newerRequestRef = useRef<object | null>(null)
  const pendingEdgeRef = useRef<{ pending: boolean }>({ pending: false })
  const atLiveBottom = isAtBottom && !isHistorical

  useEffect(
    () => () => {
      newerRequestRef.current = null
      pendingEdgeRef.current.pending = false
    },
    [paneVisible, sessionKey]
  )

  const growNewerWindow = useCallback(async () => {
    if (!paneVisible || !isHistorical || !newerAvailable || newerRequestRef.current) {
      return
    }

    const request = {}
    newerRequestRef.current = request
    // Break any stick-to-bottom lock acquired at the bottom of the truncated
    // historical page so appending newer rows leaves scrollTop in place.
    stopScroll()
    // Before the page can commit: appending newer rows at the bottom must not
    // push older mounted rows past the newest-first renderBudget cut and shrink
    // scrollHeight above the viewport while the user scrolls down.
    onNewerRequested()

    try {
      const applied = await (onNewerBeforeCommit ? expandNewerWindow(onNewerBeforeCommit) : expandNewerWindow())

      if (newerRequestRef.current === request && applied !== false) {
        stopScroll()
      }
    } catch {
      // The explicit Show newer button remains the retry path.
    } finally {
      if (newerRequestRef.current === request) {
        newerRequestRef.current = null
      }
    }
  }, [expandNewerWindow, isHistorical, newerAvailable, onNewerRequested, onNewerBeforeCommit, paneVisible, stopScroll])

  const showNewer = useCallback(() => {
    if (!isHistorical || !newerAvailable) {
      return
    }

    void growNewerWindow()
  }, [growNewerWindow, isHistorical, newerAvailable])

  const tryReturnAtHistoricalEof = useCallback(
    (remaining: number) => {
      if (!isHistorical || newerAvailable || newerRequestRef.current || remaining > 2) {
        return false
      }

      requestToLatest()

      return true
    },
    [isHistorical, newerAvailable, requestToLatest]
  )

  // Page the focused transcript explicitly. Browser-default PageUp/PageDown
  // targets whichever ancestor happens to own focus, which is unreliable in
  // the nested desktop layout. Keep the movement here with the thread's sole
  // scroll owner, and key the request so split/kept-alive threads stay put.
  useEffect(
    () =>
      onThreadPageScrollRequest(direction => {
        const el = scrollRef.current

        if (!el) {
          return
        }

        const remaining = el.scrollHeight - el.scrollTop - el.clientHeight

        // A no-op PageDown at the live bottom must not escape sticky follow: the
        // browser will clamp the write and emit no scroll event to re-lock it.
        if (direction > 0 && !isHistorical && remaining <= threadScrollEndTolerance()) {
          if (!atLiveBottom) {
            requestToLatest()
          }

          return
        }

        // Composer-focused PageUp/PageDown never bubble through the viewport.
        // Release its observer hold before the new reader position is written.
        releaseHistoryLayout?.()
        cancelRestoreRef.current?.()
        stopScroll()
        // The reader paged: the scroll this writes is theirs, not layout.
        markReaderInput(el, direction < 0 ? 'up' : 'down')

        // At the clamped top there will be no native scroll event to trigger
        // the existing automatic "Show earlier" path. Treat PageUp there like
        // an upward wheel notch before moving the viewport.
        if (
          direction < 0 &&
          shouldAutoShowEarlier({
            action: resolveShowEarlierAction(hiddenCount, olderAvailable),
            isAtBottom: atLiveBottom,
            loadSettled: loadSettledRef.current,
            restorePending: restoreFromBottomRef.current != null,
            scrollTop: el.scrollTop,
            wheelDeltaY: direction
          })
        ) {
          showEarlier()

          return
        }

        if (
          direction > 0 &&
          isHistorical &&
          shouldAutoShowNewer({
            newerAvailable,
            loadSettled: loadSettledRef.current,
            restorePending: restoreFromBottomRef.current != null,
            remaining,
            wheelDeltaY: direction
          })
        ) {
          showNewer()

          return
        }

        if (direction > 0 && tryReturnAtHistoricalEof(remaining)) {
          return
        }

        el.scrollTop += direction * el.clientHeight
      }, sessionKey ?? null),
    [
      atLiveBottom,
      cancelRestoreRef,
      hiddenCount,
      isHistorical,
      loadSettledRef,
      newerAvailable,
      olderAvailable,
      releaseHistoryLayout,
      requestToLatest,
      restoreFromBottomRef,
      scrollRef,
      sessionKey,
      showEarlier,
      showNewer,
      stopScroll,
      tryReturnAtHistoricalEof
    ]
  )

  // Scroll/wheel at the top edge pages older turns through the same showEarlier
  // path as the button; at the bottom of a historical window, pages newer rows
  // (or re-enters the live tail once newer rows are exhausted) instead of
  // hitting a hard stop. Wheel (and a swipe, for touch) is required because
  // browsers emit no `scroll` once clamped at 0 or max scrollTop.
  useEffect(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    // Do not read scrollTop in this effect. The transcript commit is still
    // dirty, and that read was a full layout (about a second across a switch
    // pass). The next frame, or the first scroll, records the baseline after
    // that layout has already happened.
    let previousScrollTop = 0
    let seeded = false

    const seedFrom = (top: number) => {
      previousScrollTop = top
      seeded = true
    }

    const seedFrame = window.requestAnimationFrame(() => {
      if (!seeded) {
        seedFrom(el.scrollTop)
      }
    })

    const tryShowEarlier = (wheelDeltaY?: number): boolean => {
      if (el.hasAttribute('data-timeline-jumping')) {
        return false
      }

      if (wheelDeltaY === undefined && isScrollbarThumbDragging(el)) {
        pendingEdgeRef.current.pending = true

        return false
      }

      if (
        shouldAutoShowEarlier({
          action: resolveShowEarlierAction(hiddenCount, olderAvailable),
          isAtBottom: atLiveBottom,
          loadSettled: loadSettledRef.current,
          restorePending: restoreFromBottomRef.current != null,
          scrollTop: el.scrollTop,
          wheelDeltaY
        })
      ) {
        showEarlier()

        return true
      }

      return false
    }

    const tryShowNewer = (wheelDeltaY?: number) => {
      if (el.hasAttribute('data-timeline-jumping')) {
        return
      }

      if (wheelDeltaY === undefined && isScrollbarThumbDragging(el)) {
        pendingEdgeRef.current.pending = true

        return
      }

      const remaining = el.scrollHeight - el.scrollTop - el.clientHeight

      // A collapse can clamp a reader to the end. A deliberate downward
      // gesture there emits no scroll event, but should resume follow.
      if (!isHistorical) {
        if (!atLiveBottom && wheelDeltaY && wheelDeltaY > 0 && remaining <= threadScrollEndTolerance()) {
          requestToLatest()
        }

        return
      }

      if (
        shouldAutoShowNewer({
          newerAvailable,
          loadSettled: loadSettledRef.current,
          restorePending: restoreFromBottomRef.current != null,
          remaining,
          wheelDeltaY
        })
      ) {
        showNewer()

        return
      }

      if (wheelDeltaY !== undefined && wheelDeltaY > 0) {
        tryReturnAtHistoricalEof(remaining)
      }
    }

    const onScroll = () => {
      const nextScrollTop = el.scrollTop

      if (el.hasAttribute('data-timeline-jumping') || !seeded) {
        seedFrom(nextScrollTop)

        // A scroll before the deferred baseline can still land at either edge.
        // The paging helpers ignore timeline jumps and unsettled restores.
        if (nextScrollTop <= TOP_EDGE_PX) {
          tryShowEarlier()
        } else if (isHistorical) {
          tryShowNewer()
        }

        return
      }

      const movedUp = nextScrollTop < previousScrollTop
      const movedDown = nextScrollTop > previousScrollTop
      previousScrollTop = nextScrollTop

      if (movedUp) {
        tryShowEarlier()
      } else if (movedDown) {
        tryShowNewer()
      }
    }

    const onWheel = (event: WheelEvent) => {
      const remaining = el.scrollHeight - el.scrollTop - el.clientHeight
      const atEdge = event.deltaY < 0 ? el.scrollTop <= TOP_EDGE_PX : remaining <= BOTTOM_EDGE_PX

      // Pinch-zoom arrives as a ctrl wheel, and a wheel that a nested scroller
      // (an expanded tool result) can still take is that scroller's, not a
      // request to page or to leave the page.
      if (event.ctrlKey || !atEdge || nestedScrollerTakes(event, el)) {
        return
      }

      if (event.deltaY < 0) {
        tryShowEarlier(event.deltaY)
      } else if (event.deltaY > 0) {
        tryShowNewer(event.deltaY)
      }
    }

    // Touch has no wheel, and a clamped swipe emits no scroll: a one-finger
    // swipe that starts at the bottom edge and drags the content up is the
    // downward wheel there (a fling that merely lands at the bottom is not).
    let swipeFromBottom: number | null = null

    const onTouchStart = (event: TouchEvent) => {
      const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight <= BOTTOM_EDGE_PX
      swipeFromBottom = event.touches.length === 1 && atBottom ? event.touches[0].clientY : null
    }

    const onTouchMove = (event: TouchEvent) => {
      const travelled = swipeFromBottom === null ? 0 : swipeFromBottom - (event.touches[0]?.clientY ?? swipeFromBottom)

      if (event.touches.length === 1 && travelled >= SWIPE_INTENT_PX) {
        swipeFromBottom = null
        tryShowNewer(travelled)
      }
    }

    const stopThumbDrag = onScrollbarThumbDragEnd(el, () => {
      if (!pendingEdgeRef.current.pending) {
        return
      }

      pendingEdgeRef.current.pending = false

      if (el.scrollTop <= TOP_EDGE_PX && tryShowEarlier()) {
        return
      }

      if (el.scrollHeight - el.scrollTop - el.clientHeight <= BOTTOM_EDGE_PX) {
        tryShowNewer()
      }
    })

    el.addEventListener('scroll', onScroll, { passive: true })
    el.addEventListener('wheel', onWheel, { passive: true })
    el.addEventListener('touchstart', onTouchStart, { passive: true })
    el.addEventListener('touchmove', onTouchMove, { passive: true })

    return () => {
      stopThumbDrag()
      window.cancelAnimationFrame(seedFrame)
      el.removeEventListener('scroll', onScroll)
      el.removeEventListener('wheel', onWheel)
      el.removeEventListener('touchstart', onTouchStart)
      el.removeEventListener('touchmove', onTouchMove)
    }
  }, [
    atLiveBottom,
    hiddenCount,
    isHistorical,
    loadSettledRef,
    newerAvailable,
    olderAvailable,
    requestToLatest,
    restoreFromBottomRef,
    scrollRef,
    showEarlier,
    showNewer,
    tryReturnAtHistoricalEof
  ])

  return { showNewer }
}
