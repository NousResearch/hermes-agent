import { type RefObject, useEffect } from 'react'
import type { StickToBottomInstance, StickToBottomState } from 'use-stick-to-bottom'

import {
  readThreadScrollResizeMetrics,
  shouldReapplyFrozenThreadScrollOffset,
  THREAD_SCROLL_BOTTOM,
  type ThreadScrollRestoreResizeMetrics,
  type ThreadScrollState,
  threadScrollStateFromMetrics,
  threadScrollTargetTop
} from '@/store/thread-scroll'

import type { ReaderHold } from './use-reader-hold'

interface ResizePinContext {
  isSelecting: (el: HTMLElement) => boolean
  running: boolean
  settledLive: boolean
}

/**
 * Whether a thread resize re-pins a view that sat at the bottom the frame
 * before it. Two triggers:
 * - Transcript growth while a run streams. A composer-only resize (every
 *   keystroke) grows the clearance spacer, not the rows, so it is not growth.
 * - The viewport box shrinking under a possibly still transcript, running or
 *   idle. Portal ends the scroller against the measured dock, so a status row
 *   appearing or expanding takes height from the viewport without touching
 *   scrollHeight; the browser keeps scrollTop and the last turn ends up under
 *   the new row. A hidden pane (0px) is not a shrink, and an unsettled restore
 *   or a historical window (`settledLive` false) owns its own position.
 * The pre-resize metrics hold the reader's position, so a reader who scrolled
 * up is never yanked back (#108941). An open inline edit holds the viewport
 * (beginEditHold), and a live text selection is never scrolled out from under.
 */
export function resizeShouldPinBottom(
  el: HTMLElement,
  previous: ThreadScrollRestoreResizeMetrics,
  next: ThreadScrollRestoreResizeMetrics,
  { isSelecting, running, settledLive }: ResizePinContext
): boolean {
  const grew = running && shouldReapplyFrozenThreadScrollOffset(THREAD_SCROLL_BOTTOM, true, previous, next)

  const shrank =
    settledLive && previous.clientHeight > 0 && next.clientHeight > 0 && next.clientHeight < previous.clientHeight

  return (
    (grew || shrank) &&
    !el.hasAttribute('data-editing') &&
    threadScrollStateFromMetrics({ ...previous, scrollTop: el.scrollTop }).kind === 'bottom' &&
    !isSelecting(el)
  )
}

/**
 * Whether a viewport-height growth (e.g. a Portal status row disappearing or
 * the window growing taller) caused the browser to clamp `scrollTop` downward
 * while the thread was genuinely parked at the bottom.
 *
 * `use-stick-to-bottom` only observes `contentRef`, not the scroll container
 * (`scrollRef`), so a viewport-only grow leaves `state.resizeDifference === 0`
 * and its `scroll` listener misreads the browser's downward `scrollTop` clamp
 * as a user scroll-up (`escapedFromLock = true, isAtBottom = false`).
 *
 * Checks `stickState.isAtBottom` (not `!escapedFromLock`): `scrollToBottom()`
 * after restore settle re-enables `isAtBottom` without clearing the prior
 * `escapedFromLock` flag, whereas any genuine scroll-up clears `isAtBottom`.
 *
 * Never fires for a scrolled-up reader (`liveScrollState.kind !== 'bottom'` or
 * `!stickState.isAtBottom`), a hidden-pane reveal (`previous.clientHeight === 0`),
 * an unsettled restore, a historical window, an open inline edit, or an active
 * text selection.
 */
export function shouldAbsorbViewportGrowClamp(
  el: HTMLElement,
  previous: ThreadScrollRestoreResizeMetrics,
  next: ThreadScrollRestoreResizeMetrics,
  {
    isSelecting,
    liveScrollState,
    settledLive,
    stickState
  }: {
    isSelecting: (el: HTMLElement) => boolean
    liveScrollState: ThreadScrollState
    settledLive: boolean
    stickState: StickToBottomState
  }
): boolean {
  return (
    settledLive &&
    previous.clientHeight > 0 &&
    next.clientHeight > previous.clientHeight &&
    liveScrollState.kind === 'bottom' &&
    stickState.isAtBottom &&
    !el.hasAttribute('data-editing') &&
    !isSelecting(el) &&
    threadScrollStateFromMetrics({ ...next, scrollTop: el.scrollTop }).kind === 'bottom'
  )
}

export interface UseThreadResizePinOptions {
  clearanceRef: RefObject<HTMLDivElement | null>
  hold: ReaderHold
  isHistorical: boolean
  isRunningRef: RefObject<boolean>
  isSelecting: (el: HTMLElement) => boolean
  liveScrollStateRef: RefObject<ThreadScrollState>
  loadSettledRef: RefObject<boolean>
  paneVisible: boolean
  stick: Pick<StickToBottomInstance, 'contentRef' | 'scrollRef' | 'scrollToBottom' | 'state'>
}

/**
 * Tracks the live thread viewport's scroll state across content and viewport
 * resizes:
 * - Synchronously re-pins the bottom before paint when streaming content grows
 *   (#118482) or when Portal's viewport shrinks for a status row (HADESK-426).
 * - Preserves `use-stick-to-bottom`'s bottom lock when the viewport grows back
 *   and the browser clamps `scrollTop` downward (both RO-before-scroll and
 *   scroll-before-RO event orders).
 * - Keeps `previousResizeMetrics` intact when the queued `scroll` event from
 *   our own synchronous pin fires after newer DOM content already grew
 *   `scrollHeight` before the same frame's `ResizeObserver` runs.
 */
export function useThreadResizePin({
  clearanceRef,
  hold,
  isHistorical,
  isRunningRef,
  isSelecting,
  liveScrollStateRef,
  loadSettledRef,
  paneVisible,
  stick
}: UseThreadResizePinOptions): void {
  const { contentRef, scrollRef, scrollToBottom, state: stickState } = stick
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- DOM-event cache (scroll/ResizeObserver callbacks), not an atom mirror
  useEffect(() => {
    const el = scrollRef.current
    const content = contentRef.current

    if (!el || !content || !paneVisible) {
      return
    }

    const resizeMetrics = () => readThreadScrollResizeMetrics(el, clearanceRef.current)

    // ponytail: previous-metrics precision is load-bearing — the predicate must
    // see the frame BEFORE the growth, so a scroll event (which also writes it)
    // can't leave a stale gap that makes a mid-stream resize look like growth.
    let previousResizeMetrics = resizeMetrics()

    // Exact scrollTop written by `onResize` below, awaiting its queued browser
    // `scroll` event.
    let ownPinnedScrollTop: number | null = null
    let pendingGrowDelta: number | null = null
    let pendingGrowTimer: number | null = null

    const clearPendingGrow = () => {
      if (pendingGrowTimer !== null) {
        window.clearTimeout(pendingGrowTimer)
        pendingGrowTimer = null
      }

      if (pendingGrowDelta !== null && stickState.resizeDifference === pendingGrowDelta) {
        stickState.resizeDifference = 0
      }

      pendingGrowDelta = null
    }

    const absorbScrollBeforeResize = (delta: number) => {
      if (stickState.resizeDifference !== 0 && stickState.resizeDifference !== pendingGrowDelta) {
        return
      }

      clearPendingGrow()
      stickState.resizeDifference = delta
      pendingGrowDelta = delta
      // FIFO timer order ensures use-stick-to-bottom's handleScroll
      // setTimeout(..., 1) (queued earlier in this same scroll dispatch) runs
      // first, sees non-zero resizeDifference, and returns without escaping.
      pendingGrowTimer = window.setTimeout(() => {
        pendingGrowTimer = null

        if (stickState.resizeDifference === delta) {
          stickState.resizeDifference = 0
        }

        pendingGrowDelta = null
      }, 1)
    }

    // Remember the exact position of a pinned reply moved away from the
    // end by draft space alone. Do not move it until actual rows grow.
    let draftHeldTop: number | null = null
    const discardDraftHoldOnScroll = (top: number): void => {
      if (draftHeldTop !== top) {
        draftHeldTop = null
      }
    }

    const updateDraftHold = (
      previous: ThreadScrollRestoreResizeMetrics,
      next: ThreadScrollRestoreResizeMetrics,
      settledLive: boolean,
      running: boolean,
      top: number
    ): boolean => {
      const canResume = settledLive && running && !el.hasAttribute('data-editing') && !isSelecting(el)

      discardDraftHoldOnScroll(top)
      if (!canResume) {
        draftHeldTop = null
      }
      const resume =
        draftHeldTop === top &&
        hold.active &&
        shouldReapplyFrozenThreadScrollOffset(THREAD_SCROLL_BOTTOM, true, previous, next)

      // Composer-only growth is not transcript growth. Hold the reading line
      // still, but distinguish a draft-driven hold from a reader's own hold.
      if (settledLive && next.clearanceHeight !== previous.clearanceHeight) {
        const gap = next.scrollHeight - next.clientHeight - top
        if (gap > 1 && next.clearanceHeight > previous.clearanceHeight) {
          if (
            canResume &&
            !hold.active &&
            liveScrollStateRef.current.kind === 'bottom' &&
            threadScrollStateFromMetrics({ ...previous, scrollTop: top }).kind === 'bottom'
          ) {
            draftHeldTop = top
          }
          hold.set(true)
        } else if (gap <= 1 && hold.active) {
          draftHeldTop = null
          hold.set(false)
          void scrollToBottom('instant')
        }
      }
      return resume
    }

    let lastTop = el.scrollTop
    const update = () => {
      const nextResizeMetrics = resizeMetrics()

      const top = el.scrollTop
      discardDraftHoldOnScroll(top)
      const atEnd = nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top <= 1
      // A one-pixel drop in the same event as a content resize is the browser
      // rounding the pinned scrollTop while rows grow, not a reader leaving the
      // end. Holding on it froze follow for the rest of the chat. Any real
      // scroll-up, however small, still holds.
      const layoutRounding =
        lastTop - top <= 1 &&
        (nextResizeMetrics.scrollHeight !== previousResizeMetrics.scrollHeight ||
          nextResizeMetrics.clientHeight !== previousResizeMetrics.clientHeight)
      if (loadSettledRef.current && !isHistorical && !el.hasAttribute('data-editing')) {
        if (top < lastTop && !atEnd && !layoutRounding) {
          hold.set(true)
        } else if (hold.active && atEnd && top > lastTop) {
          hold.set(false)
          void scrollToBottom('instant')
        }
      }
      lastTop = top

      const isStaleOwnPin =
        ownPinnedScrollTop !== null &&
        nextResizeMetrics.clientHeight === previousResizeMetrics.clientHeight &&
        (el.scrollTop === ownPinnedScrollTop ||
          (nextResizeMetrics.scrollHeight > previousResizeMetrics.scrollHeight &&
            el.scrollTop === ownPinnedScrollTop - 1))

      ownPinnedScrollTop = null

      if (isStaleOwnPin) {
        return
      }

      // Order B: browser fired the clamped `scroll` event BEFORE ResizeObserver
      // when the viewport grew back (e.g. a Portal status row disappeared).
      if (
        shouldAbsorbViewportGrowClamp(el, previousResizeMetrics, nextResizeMetrics, {
          isSelecting,
          liveScrollState: liveScrollStateRef.current,
          settledLive: loadSettledRef.current && !isHistorical,
          stickState
        })
      ) {
        absorbScrollBeforeResize(-(nextResizeMetrics.clientHeight - previousResizeMetrics.clientHeight))
      }

      previousResizeMetrics = nextResizeMetrics
      // Reuse this tick's geometry and the scrollTop already read above: re-reading either from
      // `el` laid the DOM out a second time per scroll event (HADESK-1008).
      liveScrollStateRef.current = threadScrollStateFromMetrics(
        { ...nextResizeMetrics, scrollTop: top },
        hold.active ? 1 : undefined
      )
    }

    const onResize = () => {
      const nextResizeMetrics = resizeMetrics()
      const settledLive = loadSettledRef.current && !isHistorical
      // The one read of the frame, taken before any write below. Every comparison and the final
      // live-state record reuse it instead of forcing a fresh layout after the pin.
      const top = el.scrollTop
      let resolvedTop = top

      // Order A: ResizeObserver fired BEFORE the browser's clamped `scroll`
      // event when the viewport grew back. Tell use-stick-to-bottom to ignore
      // this exact downward clamp so its delayed handleScroll does not escape.
      if (
        shouldAbsorbViewportGrowClamp(el, previousResizeMetrics, nextResizeMetrics, {
          isSelecting,
          liveScrollState: liveScrollStateRef.current,
          settledLive,
          stickState
        }) &&
        stickState.lastScrollTop !== undefined &&
        el.scrollTop < stickState.lastScrollTop
      ) {
        stickState.ignoreScrollToTop = el.scrollTop
        stickState.lastScrollTop = el.scrollTop
        ownPinnedScrollTop = null
      }

      const running = isRunningRef.current
      const resumeDraftHold = updateDraftHold(
        previousResizeMetrics,
        nextResizeMetrics,
        settledLive,
        running,
        top
      )

      // Same transcript-only metric as the restore loop (resizeShouldPinBottom);
      // use-stick-to-bottom stays the single scroll owner otherwise. A reader
      // who scrolled up is never pinned: after a prepend lands them at their
      // offset, this callback can run before that write's scroll event, and
      // the new scrollTop against the old height reads as "at the bottom".
      if (
        resumeDraftHold ||
        (!hold.active &&
          liveScrollStateRef.current.kind === 'bottom' &&
          resizeShouldPinBottom(el, previousResizeMetrics, nextResizeMetrics, { isSelecting, running, settledLive }))
      ) {
        const pinnedTop = threadScrollTargetTop(THREAD_SCROLL_BOTTOM, nextResizeMetrics)

        if (pinnedTop !== top) {
          el.scrollTop = pinnedTop
          ownPinnedScrollTop = pinnedTop
          resolvedTop = pinnedTop
        }
        if (resumeDraftHold) {
          draftHeldTop = null
          hold.set(false)
          void scrollToBottom('instant')
        }
      }

      previousResizeMetrics = nextResizeMetrics
      liveScrollStateRef.current = threadScrollStateFromMetrics(
        { ...nextResizeMetrics, scrollTop: resolvedTop },
        hold.active ? 1 : undefined
      )
    }

    el.addEventListener('scroll', update, { passive: true })
    const observer = new ResizeObserver(onResize)
    observer.observe(content)
    observer.observe(el)

    return () => {
      clearPendingGrow()
      el.removeEventListener('scroll', update)
      observer.disconnect()
    }
  }, [
    clearanceRef,
    contentRef,
    hold,
    isHistorical,
    isRunningRef,
    isSelecting,
    liveScrollStateRef,
    loadSettledRef,
    paneVisible,
    scrollRef,
    scrollToBottom,
    stickState
  ])
}
