import { type MutableRefObject, type RefObject, useCallback, useEffect, useRef } from 'react'

import { onThreadPageScrollRequest, threadScrollStateFromMetrics } from '@/store/thread-scroll'

import { resolveShowEarlierAction, shouldAutoShowEarlier, shouldAutoShowNewer } from './transcript-window'

interface TranscriptEdgePagingOptions {
  scrollRef: RefObject<HTMLElement | null>
  sessionKey?: string | null
  paneVisible: boolean
  paneBudget: number
  hiddenCount: number
  olderAvailable: boolean
  isAtBottom: boolean
  isHistorical: boolean
  newerAvailable: boolean
  loadSettledRef: MutableRefObject<boolean>
  restoreFromBottomRef: MutableRefObject<number | null>
  cancelRestoreRef: MutableRefObject<(() => void) | null>
  jumpRestoreRef: MutableRefObject<(() => void) | null>
  stopScroll: () => void
  showEarlier: () => void
  expandNewerWindow: () => void | Promise<boolean>
  returnToLatest: () => void
  onNewerApplied: (budgetDelta: number) => void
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
  paneBudget,
  hiddenCount,
  olderAvailable,
  isAtBottom,
  isHistorical,
  newerAvailable,
  loadSettledRef,
  restoreFromBottomRef,
  cancelRestoreRef,
  jumpRestoreRef,
  stopScroll,
  showEarlier,
  expandNewerWindow,
  returnToLatest,
  onNewerApplied
}: TranscriptEdgePagingOptions) {
  const newerRequestRef = useRef<object | null>(null)
  const atLiveBottom = isAtBottom && !isHistorical

  useEffect(
    () => () => {
      newerRequestRef.current = null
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

    try {
      const applied = await expandNewerWindow()

      // Appending newer rows at the bottom must not push older mounted rows
      // past the newest-first renderBudget cut and shrink scrollHeight above
      // the viewport while the user scrolls down.
      if (newerRequestRef.current === request && applied !== false) {
        stopScroll()
        onNewerApplied(paneBudget)
      }
    } catch {
      // The explicit Show newer button remains the retry path.
    } finally {
      if (newerRequestRef.current === request) {
        newerRequestRef.current = null
      }
    }
  }, [expandNewerWindow, isHistorical, newerAvailable, onNewerApplied, paneBudget, paneVisible, stopScroll])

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

      returnToLatest()
      jumpRestoreRef.current?.()

      return true
    },
    [isHistorical, jumpRestoreRef, newerAvailable, returnToLatest]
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
        if (direction > 0 && !isHistorical && threadScrollStateFromMetrics(el).kind === 'bottom') {
          return
        }

        cancelRestoreRef.current?.()
        stopScroll()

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
  // hitting a hard stop. Wheel is required because browsers emit no `scroll`
  // once clamped at 0 or max scrollTop.
  useEffect(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    let previousScrollTop = el.scrollTop

    const tryShowEarlier = (wheelDeltaY?: number) => {
      if (el.hasAttribute('data-timeline-jumping')) {
        return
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
      }
    }

    const tryShowNewer = (wheelDeltaY?: number) => {
      if (!isHistorical || el.hasAttribute('data-timeline-jumping')) {
        return
      }

      const remaining = el.scrollHeight - el.scrollTop - el.clientHeight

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
      if (el.hasAttribute('data-timeline-jumping')) {
        previousScrollTop = el.scrollTop

        return
      }

      const nextScrollTop = el.scrollTop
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
      if (event.deltaY < 0) {
        tryShowEarlier(event.deltaY)
      } else if (event.deltaY > 0) {
        tryShowNewer(event.deltaY)
      }
    }

    el.addEventListener('scroll', onScroll, { passive: true })
    el.addEventListener('wheel', onWheel, { passive: true })

    return () => {
      el.removeEventListener('scroll', onScroll)
      el.removeEventListener('wheel', onWheel)
    }
  }, [
    atLiveBottom,
    hiddenCount,
    isHistorical,
    loadSettledRef,
    newerAvailable,
    olderAvailable,
    restoreFromBottomRef,
    scrollRef,
    showEarlier,
    showNewer,
    tryReturnAtHistoricalEof
  ])

  return { showNewer }
}
