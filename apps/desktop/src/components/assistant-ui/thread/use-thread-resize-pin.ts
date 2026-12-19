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

/** The timeline rail: pressing a tick jumps the transcript. */
const TIMELINE_RAIL = '[data-slot="thread-timeline-ticks"], [data-timeline-index]'

/** Pointer travel with a button held that makes a press a drag, not a click. */
const DRAG_SLOP_PX = 4

/** How long after a scroll gesture a scrollTop drop still counts as the reader's. */
export const READER_INTENT_WINDOW_MS = 800

/** Keys that scroll the transcript up, or activate a control that does (a timeline tick). */
const READER_SCROLL_KEYS = new Set(['ArrowUp', 'Home', 'Enter', ' ', 'Spacebar'])

/**
 * Whether a keydown can move the transcript. PageUp is a global keybind that
 * pages the thread from anywhere; the other scroll and activation keys count
 * only outside a text field, so typing in the composer never does, and a bare
 * modifier never does.
 */
export function isReaderScrollKey(event: Pick<KeyboardEvent, 'key' | 'target'>): boolean {
  if (event.key === 'PageUp') {
    return true
  }

  if (!READER_SCROLL_KEYS.has(event.key)) {
    return false
  }

  const target = event.target as HTMLElement | null

  return !(target?.isContentEditable || target?.closest?.('input, textarea, select'))
}

/**
 * Whether a scrollTop drop off the end is the reader leaving it (#171390).
 * A drop right after a scroll gesture is. Without one, a drop while a turn runs
 * or in the same event as a content/viewport resize is the browser clamping or
 * anchoring rows that moved: holding on it froze follow for the rest of the
 * chat. An idle drop with nothing resizing has no layout cause, so it is still
 * the reader (a page keybind, a restored five-pixel offset).
 */
export function scrollDropIsReader({
  intentFresh,
  layoutChanged,
  running
}: {
  intentFresh: boolean
  layoutChanged: boolean
  running: boolean
}): boolean {
  return intentFresh || (!running && !layoutChanged)
}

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

    // Last scroll gesture (wheel up, touch, pointer, scroll key). Only a drop
    // that follows one is certainly the reader leaving the end (#171390).
    let lastIntentAt = Number.NEGATIVE_INFINITY
    const noteIntent = () => {
      lastIntentAt = performance.now()
    }
    const onWheelIntent = (event: WheelEvent) => {
      if (event.deltaY < 0) {
        noteIntent()
      }
    }
    // A press on the scroller itself (its scrollbar) or the timeline rail moves the
    // transcript; a click on transcript text does not. Any drag does.
    let pressedAt: { x: number; y: number } | null = null
    const onPointerIntent = (event: PointerEvent) => {
      const target = event.target as HTMLElement | null
      pressedAt = { x: event.clientX, y: event.clientY }

      if (target === el || target?.closest?.(TIMELINE_RAIL)) {
        noteIntent()
      }
    }
    const onDragIntent = (event: PointerEvent) => {
      if (event.buttons === 0 || !pressedAt) {
        pressedAt = null

        return
      }

      if (Math.abs(event.clientX - pressedAt.x) + Math.abs(event.clientY - pressedAt.y) > DRAG_SLOP_PX) {
        noteIntent()
      }
    }
    const onKeyIntent = (event: KeyboardEvent) => {
      if (isReaderScrollKey(event)) {
        noteIntent()
      }
    }

    // Clearance height the draft grew from while the hold it armed is the only
    // thing keeping the view off the end. null = no draft hold.
    let draftBaseline: number | null = null
    // The hold generation the draft armed: any other hold change since (a
    // session switch's restore, a reader scroll) makes the hold not the draft's.
    let draftEpoch = -1

    let lastTop = el.scrollTop

    // Hold or release on a settled live scroll event. Returns the bottom to
    // re-pin when layout, not the reader, moved a following view off the end.
    const trackReader = (next: ThreadScrollRestoreResizeMetrics, top: number): number | null => {
      const atEnd = next.scrollHeight - next.clientHeight - top <= 1

      if (top < lastTop && !atEnd) {
        const reader = scrollDropIsReader({
          intentFresh: performance.now() - lastIntentAt <= READER_INTENT_WINDOW_MS,
          layoutChanged:
            next.scrollHeight !== previousResizeMetrics.scrollHeight ||
            next.clientHeight !== previousResizeMetrics.clientHeight,
          running: isRunningRef.current
        })

        if (reader) {
          draftBaseline = null
          hold.set(true)
        } else if (!hold.active && liveScrollStateRef.current.kind === 'bottom' && !isSelecting(el)) {
          // The downward write re-locks use-stick-to-bottom too. A live
          // selection is never scrolled out from under the reader.
          return threadScrollTargetTop(THREAD_SCROLL_BOTTOM, next)
        }
      } else if (hold.active && atEnd && top > lastTop) {
        draftBaseline = null
        hold.set(false)
        void scrollToBottom('instant')
      }

      return null
    }

    const update = () => {
      const nextResizeMetrics = resizeMetrics()

      const top = el.scrollTop
      const repinTop =
        loadSettledRef.current && !isHistorical && !el.hasAttribute('data-editing')
          ? trackReader(nextResizeMetrics, top)
          : null
      lastTop = top

      const isStaleOwnPin =
        ownPinnedScrollTop !== null &&
        nextResizeMetrics.clientHeight === previousResizeMetrics.clientHeight &&
        (el.scrollTop === ownPinnedScrollTop ||
          (nextResizeMetrics.scrollHeight > previousResizeMetrics.scrollHeight &&
            el.scrollTop === ownPinnedScrollTop - 1))

      ownPinnedScrollTop = null

      if (repinTop !== null) {
        el.scrollTop = repinTop
        ownPinnedScrollTop = repinTop
        liveScrollStateRef.current = THREAD_SCROLL_BOTTOM
      }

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
        { ...nextResizeMetrics, scrollTop: repinTop ?? top },
        hold.active ? 1 : undefined
      )
    }

    const releaseDraftHold = () => {
      draftBaseline = null
      hold.set(false)
      void scrollToBottom('instant')
    }

    // Extra space under the last row belongs to the draft, not the transcript:
    // keep the reading line still while it grows. A hold the draft armed for a
    // view parked at the end lets go once the draft collapses back to where it
    // grew from, or once new rows arrive, because that reader never left the
    // end (#171390). A reader's own hold still waits for them to come back.
    const trackDraft = (
      previous: ThreadScrollRestoreResizeMetrics,
      next: ThreadScrollRestoreResizeMetrics,
      top: number
    ) => {
      if (!hold.active || hold.epoch !== draftEpoch) {
        draftBaseline = null
      }

      if (next.clearanceHeight !== previous.clearanceHeight) {
        const gap = next.scrollHeight - next.clientHeight - top
        const collapsed = draftBaseline !== null && next.clearanceHeight <= draftBaseline

        if (gap > 1 && next.clearanceHeight > previous.clearanceHeight) {
          // Further growth of a draft that already holds must not re-set the hold: that
          // bumps its epoch and orphans the draft's claim, freezing follow for good.
          if (draftBaseline === null) {
            if (
              !hold.active &&
              liveScrollStateRef.current.kind === 'bottom' &&
              threadScrollStateFromMetrics({ ...previous, scrollTop: top }).kind === 'bottom'
            ) {
              draftBaseline = previous.clearanceHeight
            }

            const armed = draftBaseline !== null && !hold.active
            hold.set(true)

            if (armed) {
              draftEpoch = hold.epoch
            }
          }
        } else if (hold.active && (gap <= 1 || collapsed)) {
          releaseDraftHold()
        }
      }

      if (
        draftBaseline !== null &&
        hold.active &&
        threadScrollTranscriptHeight(next) > threadScrollTranscriptHeight(previous)
      ) {
        releaseDraftHold()
      }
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

      if (settledLive) {
        trackDraft(previousResizeMetrics, nextResizeMetrics, top)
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
    el.addEventListener('touchstart', noteIntent, { passive: true })
    el.addEventListener('touchmove', noteIntent, { passive: true })
    // Document level: the scrollbar, the timeline rail and the global PageUp
    // keybind all scroll this transcript from outside its own subtree.
    document.addEventListener('pointerdown', onPointerIntent, { capture: true, passive: true })
    document.addEventListener('pointermove', onDragIntent, { capture: true, passive: true })
    document.addEventListener('keydown', onKeyIntent, { capture: true })
    const observer = new ResizeObserver(onResize)
    observer.observe(content)
    observer.observe(el)

    return () => {
      clearPendingGrow()
      el.removeEventListener('scroll', update)
      el.removeEventListener('wheel', onWheelIntent)
      el.removeEventListener('touchstart', noteIntent)
      el.removeEventListener('touchmove', noteIntent)
      document.removeEventListener('pointerdown', onPointerIntent, { capture: true })
      document.removeEventListener('pointermove', onDragIntent, { capture: true })
      document.removeEventListener('keydown', onKeyIntent, { capture: true })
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
