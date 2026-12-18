import { type RefObject, useEffect } from 'react'
import type { StickToBottomInstance, StickToBottomState } from 'use-stick-to-bottom'

import {
  readThreadScrollResizeMetrics,
  shouldReapplyFrozenThreadScrollOffset,
  THREAD_SCROLL_BOTTOM,
  type ThreadScrollRestoreResizeMetrics,
  type ThreadScrollState,
  threadScrollStateFromMetrics,
  threadScrollTargetTop,
  threadScrollTranscriptHeight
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

    // Reader intent: only an explicit wheel/key/touch/pointer gesture may
    // latch the reading hold. A scrollTop decrease without one is layout
    // drift (block insert, anchor adjustment, browser clamp) and must not
    // freeze follow — 1.0.6 latched on any drop beyond the 1px rounding case.
    const USER_SCROLL_INTENT_MS = 800
    let lastUserInputAt = Number.NEGATIVE_INFINITY
    let pointerDown = false
    const noteUserScrollInput = () => {
      lastUserInputAt = performance.now()
    }
    // Only a scroll-up gesture counts as reader intent: a wheel up, a scroll
    // key on the transcript, touch or a drag on this scroller. Typing in the
    // composer (keydown Enter/letters) is not a scroll gesture.
    const onWheelIntent = (e: WheelEvent) => {
      if (e.deltaY < 0) {
        noteUserScrollInput()
      }
    }
    const onKeyDownIntent = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) {
        return
      }
      if (e.key === 'PageUp' || e.key === 'ArrowUp' || e.key === 'Home') {
        noteUserScrollInput()
      }
    }
    const onIntentPointerDown = () => {
      pointerDown = true
      noteUserScrollInput()
    }
    const onIntentPointerEnd = () => {
      pointerDown = false
      lastUserInputAt = performance.now()
    }

    let lastTop = el.scrollTop
    // True while the hold was latched by a composer-dock (clearance) growth
    // with the reader parked at the end — not by the reader leaving the end.
    let clearanceHold = false
    const update = () => {
      const nextResizeMetrics = resizeMetrics()

      const top = el.scrollTop
      const atEnd = nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top <= 2
      // A one-pixel drop in the same event as a content resize is the browser
      // rounding the pinned scrollTop while rows grow, not a reader leaving the
      // end. Holding on it froze follow for the rest of the chat. Any real
      // scroll-up, however small, still holds.
      const layoutRounding =
        lastTop - top <= 1 &&
        (nextResizeMetrics.scrollHeight !== previousResizeMetrics.scrollHeight ||
          nextResizeMetrics.clientHeight !== previousResizeMetrics.clientHeight)
      if (!hold.active) {
        clearanceHold = false
      }
      if (loadSettledRef.current && !isHistorical && !el.hasAttribute('data-editing')) {
        if (top < lastTop && !atEnd && !layoutRounding) {
          const readerInput =
            pointerDown || performance.now() - lastUserInputAt <= USER_SCROLL_INTENT_MS
          const layoutChanged =
            nextResizeMetrics.scrollHeight !== previousResizeMetrics.scrollHeight ||
            nextResizeMetrics.clientHeight !== previousResizeMetrics.clientHeight
          // A drop that lands inside the near-bottom band while a turn runs is
          // layout drift (scroll anchoring, a transient reflow with no net
          // height change) — not the reader leaving the end. A gesture still
          // holds, and so does a drop that leaves the band.
          const gapAfterDrop = nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top
          const NEAR_BOTTOM_BAND_PX = 70
          // Policy for a no-gesture, no-layout drop:
          //  - running: a drop that stays within RUNNING_JUMP_HOLD_PX of the end
          //    is layout drift (collapsing block, steer submit 379-1026px measured,
          //    anchoring when the steer prompt scrolls out above) -> synchronous
          //    re-pin; only a rail drag / find-in-page scale jump holds;
          //  - idle: a mid-size drop is drift; a tiny drop near the end holds
          //    (5px nudge) and a large jump holds.
          const IDLE_JUMP_HOLD_PX = 1000
          const RUNNING_JUMP_HOLD_PX = 2000
          const driftDrop = isRunningRef.current
            ? gapAfterDrop <= RUNNING_JUMP_HOLD_PX
            : gapAfterDrop > NEAR_BOTTOM_BAND_PX && gapAfterDrop <= IDLE_JUMP_HOLD_PX
          const autoHold = !layoutChanged && !driftDrop
          if (readerInput || autoHold) {
            clearanceHold = false
            hold.set(true)
          } else if (
            !hold.active &&
            (liveScrollStateRef.current.kind === 'bottom' || gapAfterDrop > NEAR_BOTTOM_BAND_PX)
          ) {
            // Layout drift while parked at the end: re-pin instead of latching
            // the hold (a block insert drops scrollTop with no reader input).
            // Write directly: scrollToBottom would be aborted by the library's
            // own handleScroll escape for this same upward scroll event.
            const beforeWrite = el.scrollTop
            el.scrollTop = threadScrollTargetTop(THREAD_SCROLL_BOTTOM, nextResizeMetrics)
            if (el.scrollTop !== beforeWrite) {
              ownPinnedScrollTop = el.scrollTop
            }
          }
        } else if (hold.active && atEnd && top > lastTop) {
          clearanceHold = false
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

      if (!hold.active) {
        clearanceHold = false
      }

      const transcriptGrew =
        threadScrollTranscriptHeight(nextResizeMetrics) > threadScrollTranscriptHeight(previousResizeMetrics)

      // Extra space under the last row belongs to the draft, not the
      // transcript. Keep the reading line still until the user catches up
      // or the draft collapses back to the end.
      if (settledLive && nextResizeMetrics.clearanceHeight !== previousResizeMetrics.clearanceHeight) {
        const gap = nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top
        if (gap > 1 && nextResizeMetrics.clearanceHeight > previousResizeMetrics.clearanceHeight) {
          if (!hold.active) {
            clearanceHold = liveScrollStateRef.current.kind === 'bottom'
          }
          hold.set(true, clearanceHold ? 'clearance' : 'scroll')
        } else if (gap <= 1 && hold.active) {
          clearanceHold = false
          hold.set(false)
          void scrollToBottom('instant')
        }
      }
      if (hold.active && clearanceHold && settledLive && transcriptGrew) {
        // A dock growth parked at the end holds the reading line still while
        // the spacer absorbs the delta. That is not a reader leaving the end:
        // once the transcript grows again, follow resumes at the new bottom.
        // Without this a status row (tasks bar, running line) froze follow and
        // the "+1 message" jump pill appeared at every block boundary.
        clearanceHold = false
        hold.set(false)
        void scrollToBottom('instant')
      }

      // Same transcript-only metric as the restore loop (resizeShouldPinBottom);
      // use-stick-to-bottom stays the single scroll owner otherwise. A reader
      // who scrolled up is never pinned: after a prepend lands them at their
      // offset, this callback can run before that write's scroll event, and
      // the new scrollTop against the old height reads as "at the bottom".
      if (
        !hold.active &&
        liveScrollStateRef.current.kind === 'bottom' &&
        resizeShouldPinBottom(el, previousResizeMetrics, nextResizeMetrics, {
          isSelecting,
          running: isRunningRef.current,
          settledLive
        })
      ) {
        const pinnedTop = threadScrollTargetTop(THREAD_SCROLL_BOTTOM, nextResizeMetrics)

        if (pinnedTop !== top) {
          el.scrollTop = pinnedTop
          ownPinnedScrollTop = pinnedTop
          resolvedTop = pinnedTop
        }
      }

      previousResizeMetrics = nextResizeMetrics
      liveScrollStateRef.current = threadScrollStateFromMetrics(
        { ...nextResizeMetrics, scrollTop: resolvedTop },
        hold.active ? 1 : undefined
      )
    }

    el.addEventListener('scroll', update, { passive: true })
    el.addEventListener('wheel', onWheelIntent, { passive: true })
    el.addEventListener('touchstart', noteUserScrollInput, { passive: true })
    el.addEventListener('touchmove', noteUserScrollInput, { passive: true })
    window.addEventListener('keydown', onKeyDownIntent, true)
    el.addEventListener('pointerdown', onIntentPointerDown, { passive: true })
    el.addEventListener('pointerup', onIntentPointerEnd, { passive: true })
    el.addEventListener('pointercancel', onIntentPointerEnd, { passive: true })
    const observer = new ResizeObserver(onResize)
    observer.observe(content)
    observer.observe(el)

    return () => {
      clearPendingGrow()
      el.removeEventListener('scroll', update)
      el.removeEventListener('wheel', onWheelIntent)
      el.removeEventListener('touchstart', noteUserScrollInput)
      el.removeEventListener('touchmove', noteUserScrollInput)
      window.removeEventListener('keydown', onKeyDownIntent, true)
      el.removeEventListener('pointerdown', onIntentPointerDown)
      el.removeEventListener('pointerup', onIntentPointerEnd)
      el.removeEventListener('pointercancel', onIntentPointerEnd)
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
