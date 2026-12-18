import { type RefObject, useEffect } from 'react'
import type { StickToBottomInstance, StickToBottomState } from 'use-stick-to-bottom'

import {
  readThreadScrollResizeMetrics,
  shouldReapplyFrozenThreadScrollOffset,
  THREAD_SCROLL_BOTTOM,
  THREAD_SCROLL_STICKY_THRESHOLD_PX,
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

// Display scaling makes scrollTop fractional: use-stick-to-bottom pins to an
// integer maximum, so a parked view reads back up to ~0.8px short of the exact
// end on scaled displays. A ≤1px test classifies that parked position as "not
// at the end" (#170752). Two pixels cover the subpixel overshoot without
// reaching the 8px sticky band's reader-intent semantics.
const AT_END_EPSILON_PX = 2

// The restore loop's own scrollTop writes are attributed here, mirroring its
// `ownScrollTop` bookkeeping: every write records its landing value, and the
// drop latch consumes a marker when a drop lands on a restore-written value
// (within half a pixel). The restore's writes are then never re-decided as
// reader drops (#170752), while a real reader drop is never swallowed by a
// blanket time window.
let restoreWriteValues: number[] = []
const RESTORE_WRITE_MATCH_EPSILON_PX = 0.5
export function markThreadRestoreWrite(top: number): void {
  restoreWriteValues.push(top)
  if (restoreWriteValues.length > 4) {
    restoreWriteValues.shift()
  }
}
export function consumeThreadRestoreWrite(top: number): boolean {
  const i = restoreWriteValues.findIndex((v) => Math.abs(v - top) <= RESTORE_WRITE_MATCH_EPSILON_PX)
  if (i < 0) {
    return false
  }
  restoreWriteValues.splice(i, 1)
  return true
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
 * - Never latches the reader hold on a drop without reader intent while a run
 *   is active, and absorbs content-shrink clamps deterministically, so
 *   auto-follow survives layout settling (#170752).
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

    let lastTop = el.scrollTop
    // Wall-clock time of the most recent observed content growth — feeds the
    // layoutRounding exemption below (#170752).
    let lastGrowthAt = 0

    // A hold latch with no reader behind it is what freezes auto-follow for
    // the rest of a stream (#170752): a geometric scrollTop drop during a run
    // — a browser clamp from content shrinking above the fold, anchoring
    // compensation once the lock escaped and data-following flipped
    // overflow-anchor to auto, a virtualized turn snapping to a stale
    // remembered height — reads as "the reader scrolled up", and the hold's
    // release is event-gated, so it may never fire again. Track explicit
    // scroll intent (wheel / touch / pointer / scroll keys) and, during an
    // active run, require fresh intent before latching: layout drops no longer
    // freeze follow, while a real scroll-up — which always arrives with an
    // input event — still latches immediately.
    const USER_INTENT_WINDOW_MS = 750
    let lastUserIntentAt = -USER_INTENT_WINDOW_MS

    const markIntent = () => {
      lastUserIntentAt = performance.now()
    }
    const onIntentWheel = () => markIntent()
    const onIntentPointer = () => markIntent()
    const onIntentTouch = () => markIntent()
    const SCROLL_KEYS = new Set(['PageUp', 'PageDown', 'Home', 'End', 'ArrowUp', 'ArrowDown'])
    const onIntentKey = (event: KeyboardEvent) => {
      if (!SCROLL_KEYS.has(event.key)) {
        return
      }
      const target = event.target as HTMLElement | null
      if (target && target.closest('input, textarea, select, [contenteditable="true"], [contenteditable=""]')) {
        return
      }
      markIntent()
    }
    el.addEventListener('wheel', onIntentWheel, { passive: true, capture: true })
    el.addEventListener('pointerdown', onIntentPointer, { passive: true, capture: true })
    el.addEventListener('touchstart', onIntentTouch, { passive: true, capture: true })
    document.addEventListener('keydown', onIntentKey, { capture: true })
    const update = () => {
      const nextResizeMetrics = resizeMetrics()
      if (nextResizeMetrics.scrollHeight > previousResizeMetrics.scrollHeight) {
        lastGrowthAt = performance.now()
      }

      const top = el.scrollTop
      // Subpixel-tolerant end test — see AT_END_EPSILON_PX (#170752).
      const atEnd = nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top <= AT_END_EPSILON_PX
      // A small drop in the same event as a content resize is the browser
      // rounding the pinned scrollTop while rows grow, not a reader leaving the
      // end; holding on it froze follow for the rest of the chat. The
      // exemption spans the app's own 8px sticky band (within 8px of the end
      // IS "bottom" for every other classification here), and counts a small
      // drop within 250ms of observed growth as rounding even when the
      // growth's ResizeObserver already fired (Order A) — a same-event-only
      // check missed those. Any real scroll-up, however small, still holds
      // (#170752).
      const layoutRounding =
        lastTop - top <= THREAD_SCROLL_STICKY_THRESHOLD_PX &&
        (nextResizeMetrics.scrollHeight !== previousResizeMetrics.scrollHeight ||
          nextResizeMetrics.clientHeight !== previousResizeMetrics.clientHeight ||
          performance.now() - lastGrowthAt < 250)
      if (loadSettledRef.current && !isHistorical && !el.hasAttribute('data-editing')) {
        if (top < lastTop && !atEnd && !layoutRounding) {
          // The restore loop's own writes land here as drops; it owns the view
          // while writing, so do not re-decide them (#170752).
          if (!consumeThreadRestoreWrite(top)) {
            // Clamp signature: content above the fold shrank in the same event
            // and the browser clamped the parked view down into the app's own
            // at-bottom band. That is settling, not reader intent; never latch
            // on it (#170752).
            const gapAfter = nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top
            const clampSettle =
              nextResizeMetrics.scrollHeight < previousResizeMetrics.scrollHeight &&
              gapAfter <= THREAD_SCROLL_STICKY_THRESHOLD_PX
            // During an active run, latch only on fresh user input — a drop
            // with no wheel/touch/pointer/key behind it is a layout artifact,
            // and latching on it froze follow for the rest of the stream.
            // Idle keeps the classic geometry-only latch.
            const intentFresh = performance.now() - lastUserIntentAt < USER_INTENT_WINDOW_MS
            if (!clampSettle && (!isRunningRef.current || intentFresh)) {
              hold.set(true)
            }
          }
        } else if (hold.active && atEnd && top > lastTop) {
          hold.set(false)
          void scrollToBottom('instant')
        }
      }
      // Content shrinking above the fold (a table's columns settling as rows
      // arrive, a virtualized turn snapping to a stale remembered height)
      // clamps a parked-at-bottom view's scrollTop down. The library's own
      // ResizeObserver usually absorbs that via resizeDifference, but the
      // RO-vs-scroll ordering is a race — when it loses, the clamp reads as a
      // scroll-up: the lock escapes, data-following flips false, native
      // anchoring switches on, and every later settle shoves the view. Absorb
      // it deterministically; the clamp lands at the new max, so a parked
      // reader loses nothing (#170752). Runs before `lastTop = top` so the
      // previous value is still visible here.
      if (
        lastTop > top &&
        previousResizeMetrics.clientHeight === nextResizeMetrics.clientHeight &&
        nextResizeMetrics.scrollHeight < previousResizeMetrics.scrollHeight &&
        previousResizeMetrics.scrollHeight - previousResizeMetrics.clientHeight - lastTop <= THREAD_SCROLL_STICKY_THRESHOLD_PX &&
        nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top <= THREAD_SCROLL_STICKY_THRESHOLD_PX
      ) {
        absorbScrollBeforeResize(-(previousResizeMetrics.scrollHeight - nextResizeMetrics.scrollHeight))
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
      // Record growth here too — when the ResizeObserver fires before the
      // browser's clamped scroll event, the scroll handler's own comparison
      // would otherwise miss the growth signal (#170752).
      if (nextResizeMetrics.scrollHeight > previousResizeMetrics.scrollHeight) {
        lastGrowthAt = performance.now()
      }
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

      // Extra space under the last row belongs to the draft, not the
      // transcript. Keep the reading line still until the user catches up
      // or the draft collapses back to the end.
      if (settledLive && nextResizeMetrics.clearanceHeight !== previousResizeMetrics.clearanceHeight) {
        const gap = nextResizeMetrics.scrollHeight - nextResizeMetrics.clientHeight - top
        if (gap > 1 && nextResizeMetrics.clearanceHeight > previousResizeMetrics.clearanceHeight) {
          // Latch as before — except when the transcript itself grew in the
          // same delivery. Then the pin branch below re-pins a following view
          // anyway, and latching on the transient gap>1 between growth and
          // re-pin froze follow for the rest of the stream (#170752).
          // Composer-only growth (transcript height unchanged) keeps the
          // classic protect-the-reading-line latch.
          const transcriptBefore =
            previousResizeMetrics.scrollHeight - Math.max(0, previousResizeMetrics.clearanceHeight)
          const transcriptAfter = nextResizeMetrics.scrollHeight - Math.max(0, nextResizeMetrics.clearanceHeight)
          if (transcriptAfter <= transcriptBefore || !isRunningRef.current) {
            hold.set(true)
          }
        } else if (gap <= 1 && hold.active) {
          hold.set(false)
          void scrollToBottom('instant')
        }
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
    const observer = new ResizeObserver(onResize)
    observer.observe(content)
    observer.observe(el)

    return () => {
      clearPendingGrow()
      el.removeEventListener('scroll', update)
      el.removeEventListener('wheel', onIntentWheel, { capture: true })
      el.removeEventListener('pointerdown', onIntentPointer, { capture: true })
      el.removeEventListener('touchstart', onIntentTouch, { capture: true })
      document.removeEventListener('keydown', onIntentKey, { capture: true })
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
