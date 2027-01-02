import { type RefObject, useEffect, useRef } from 'react'
import type { StickToBottomInstance, StickToBottomState } from 'use-stick-to-bottom'

import { hasNativeResizeObserver } from '@/lib/native-observer'
import {
  readThreadScrollResizeMetrics,
  shouldReapplyFrozenThreadScrollOffset,
  THREAD_SCROLL_BOTTOM,
  threadScrollEndTolerance,
  type ThreadScrollRestoreResizeMetrics,
  type ThreadScrollState,
  threadScrollStateFromMetrics,
  threadScrollTargetTop,
  threadScrollTranscriptHeight
} from '@/store/thread-scroll'

import { captureReadingAnchor, readingAnchorTop } from './reading-anchor'
import { foldHoldIsOver, type ReaderHold } from './use-reader-hold'

/** The timeline rail: pressing a tick, or Enter/Space on one, jumps the transcript. */
const TIMELINE_RAIL = '[data-slot="thread-timeline-ticks"], [data-timeline-index]'

/** Pointer travel with a button held that makes a press a drag (scrollbar, rail, selection), not a click. */
const DRAG_SLOP_PX = 4

/** How long after reader input a scroll still counts as the reader's. */
export const READER_INTENT_WINDOW_MS = 800

/** Keys that scroll a focused transcript natively, by the way they move it. */
const TRANSCRIPT_UP_KEYS = new Set(['PageUp', 'ArrowUp', 'Home'])
const TRANSCRIPT_DOWN_KEYS = new Set(['PageDown', 'ArrowDown', 'End'])

/** Keys that activate a focused timeline tick (which jumps the transcript). */
const TIMELINE_ACTIVATION_KEYS = new Set(['Enter', ' ', 'Spacebar'])

/** Which way reader input moves the transcript: `any` when the input cannot tell (a scrollbar or rail press). */
export type ReaderDirection = 'any' | 'down' | 'up'

// Last reader input per transcript scroller. Only reader input changes follow
// state (#171390), and only input that moves the view that way: an upward move
// holds only after input that scrolls up, so a downward or no-op gesture (a
// wheel down at the bottom) never lets a browser clamp stop the follow. Layout
// (composer growth or shrink, new rows, resizes, browser anchoring) never arms
// or releases the hold.
const readerInput = new WeakMap<Element, { at: number; direction: ReaderDirection }>()

/** Record reader input for *scroller*: also called by code that scrolls on the reader's behalf (paging). */
export function markReaderInput(scroller: Element | null | undefined, direction: ReaderDirection = 'any'): void {
  if (scroller) {
    readerInput.set(scroller, { at: performance.now(), direction })
  }
}

/** The scroller `useThreadResizePin` keeps at the end of the transcript. */
const TRANSCRIPT_VIEWPORT = '[data-slot="aui_thread-viewport"]'

/**
 * Run *scroll*, which brings *target* into view on the reader's behalf (Find in page, a reply-quote
 * click), and record the way it moved the transcript. Without that the pin reads the move as layout and
 * snaps back to the end. The browser sends the scroll event later, so recording afterwards is in time.
 * *unmoved* is what no movement yet means: `up` for a jump that needs no scroll, which must not arm a
 * release for a later downward move, and `any` for a smooth one, which has yet to start.
 */
export function scrollForReader(
  target: Element,
  scroll: (inTranscript: boolean) => void,
  unmoved: ReaderDirection = 'up'
): void {
  const viewport = target.closest(TRANSCRIPT_VIEWPORT)
  const top = viewport?.scrollTop ?? 0

  scroll(viewport !== null)

  const moved = viewport ? viewport.scrollTop - top : 0

  markReaderInput(viewport, moved > 0 ? 'down' : moved < 0 ? 'up' : unmoved)
}

/** Whether fresh reader input for *scroller* explains a move *toward* (`up`/`down`). */
function readerMoved(scroller: Element, toward: 'down' | 'up'): boolean {
  const input = readerInput.get(scroller)

  return (
    input !== undefined &&
    performance.now() - input.at <= READER_INTENT_WINDOW_MS &&
    (input.direction === 'any' || input.direction === toward)
  )
}

const mountedInlineEditors = new Set<Element>()

/** Track a mounted inline edit composer so `hasInlineEditor` avoids scanning the
 *  entire transcript DOM with `querySelector` on every scroll/resize frame. */
export function registerInlineEditor(element: Element): () => void {
  mountedInlineEditors.add(element)

  return () => {
    mountedInlineEditors.delete(element)
  }
}

function shouldScheduleResizeReconcile(params: {
  hasAnimation: boolean
  isRunning: boolean
  next: ThreadScrollRestoreResizeMetrics
  previous: ThreadScrollRestoreResizeMetrics
  reflowed: boolean
  resolvedTop: number
  settledLive: boolean
  stateKind: ThreadScrollState['kind']
}): boolean {
  if (!params.settledLive) {
    return false
  }

  const alreadyPinnedGrowth =
    params.isRunning &&
    !params.hasAnimation &&
    !params.reflowed &&
    params.next.clientHeight === params.previous.clientHeight &&
    params.next.scrollHeight >= params.previous.scrollHeight &&
    params.stateKind === 'bottom' &&
    params.resolvedTop === threadScrollTargetTop(THREAD_SCROLL_BOTTOM, params.next)

  return !alreadyPinnedGrowth
}

const activeScrollPresses = new WeakSet<Element>()
const scrollPressEndListeners = new WeakMap<Element, Set<() => void>>()

function notifyScrollPressEnd(scroller: Element): void {
  const listeners = scrollPressEndListeners.get(scroller)

  if (!listeners) {
    return
  }

  for (const listener of Array.from(listeners)) {
    listener()
  }
}

/** Whether the user is actively holding a press on *scroller*'s scrollbar or timeline rail. */
export function isScrollbarThumbDragging(scroller: Element | null | undefined): boolean {
  return Boolean(scroller && activeScrollPresses.has(scroller))
}

/** Subscribe to release of an active scrollbar or timeline-rail press on *scroller*. */
export function onScrollbarThumbDragEnd(scroller: Element, listener: () => void): () => void {
  let listeners = scrollPressEndListeners.get(scroller)

  if (!listeners) {
    listeners = new Set()
    scrollPressEndListeners.set(scroller, listeners)
  }

  listeners.add(listener)

  return () => {
    listeners?.delete(listener)
    if (listeners && listeners.size === 0) {
      scrollPressEndListeners.delete(scroller)
    }
  }
}

// Edit intent is broadcast on pointerdown and can outlive an abandoned click.
// Only a mounted editor in this viewport owns its session restore.
export function hasInlineEditor(scroller: Element): boolean {
  if (mountedInlineEditors.size === 0) {
    return false
  }

  for (const editor of mountedInlineEditors) {
    if (scroller.contains(editor)) {
      return true
    }
  }

  return false
}

/**
 * A timeline-tick reveal is moving *scroller* (timeline.tsx marks the viewport
 * from the reveal request through one frame after its final scroll write).
 * Deliberate navigation is reader input: every scroll it makes is the reader's.
 */
function isTimelineJumping(scroller: Element): boolean {
  return scroller.hasAttribute('data-timeline-jumping')
}

/**
 * An inline message editor is open in *scroller*. Read from the live DOM: the
 * `data-editing` flag alone is cleared by the editor's effect cleanup while it
 * is still mounted (StrictMode remount), and a re-pin must never move an open editor.
 */
function isEditing(scroller: Element): boolean {
  return scroller.hasAttribute('data-editing') || hasInlineEditor(scroller)
}

/**
 * Which way a keydown moves *scroller*'s transcript, or null when it is not
 * reader input: a scroll key with focus inside the transcript (or on nothing,
 * where the browser scrolls the scroller last clicked), or Enter/Space with
 * focus inside the timeline.
 */
export function readerScrollKey(
  event: Pick<KeyboardEvent, 'key' | 'target'>,
  scroller: Element
): ReaderDirection | null {
  const target = event.target as HTMLElement | null

  if (!target || target.isContentEditable || target.closest?.('input, textarea, select')) {
    return null
  }

  const inTranscript = scroller.contains(target) || target === target.ownerDocument.body

  if (inTranscript && TRANSCRIPT_UP_KEYS.has(event.key)) {
    return 'up'
  }

  if (inTranscript && TRANSCRIPT_DOWN_KEYS.has(event.key)) {
    return 'down'
  }

  return TIMELINE_ACTIVATION_KEYS.has(event.key) && target.closest?.(TIMELINE_RAIL) ? 'any' : null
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
    !isEditing(el) &&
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
    !isEditing(el) &&
    !isSelecting(el) &&
    threadScrollStateFromMetrics({ ...next, scrollTop: el.scrollTop }).kind === 'bottom'
  )
}

function isOwnPinScrollEvent(
  el: HTMLElement,
  ownPinnedScrollTop: number | null,
  previous: ThreadScrollRestoreResizeMetrics,
  next: ThreadScrollRestoreResizeMetrics
): boolean {
  return (
    ownPinnedScrollTop !== null &&
    next.clientHeight === previous.clientHeight &&
    (el.scrollTop === ownPinnedScrollTop ||
      (next.scrollHeight > previous.scrollHeight && el.scrollTop === ownPinnedScrollTop - 1))
  )
}

function resolveReflowAnchorTop(
  el: HTMLElement,
  top: number,
  next: ThreadScrollRestoreResizeMetrics,
  liveScrollState: ThreadScrollState
): number | null {
  const anchored = readingAnchorTop(el, liveScrollState)

  if (anchored === undefined || Math.abs(top - anchored) <= 1) {
    return null
  }

  return Math.max(0, Math.min(anchored, next.scrollHeight - next.clientHeight))
}

export interface UseThreadResizePinOptions {
  clearanceRef: RefObject<HTMLDivElement | null>
  hold: ReaderHold
  initialMetricsRef?: RefObject<{ metrics: ThreadScrollRestoreResizeMetrics; scrollTop: number } | null>
  isHistorical: boolean
  isRunningRef: RefObject<boolean>
  isSelecting: (el: HTMLElement) => boolean
  liveScrollStateRef: RefObject<ThreadScrollState>
  loadSettledRef: RefObject<boolean>
  paneVisible: boolean
  restoringReply?: () => boolean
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
  initialMetricsRef,
  isHistorical,
  isRunningRef,
  isSelecting,
  liveScrollStateRef,
  loadSettledRef,
  paneVisible,
  restoringReply,
  stick
}: UseThreadResizePinOptions) {
  const foldReader = useRef<() => HTMLElement | null>(() => null)
  // Keep an active press across effect restarts on the same visible scroller so
  // mid-drag state flips (e.g. isHistorical) do not drop the release notification.
  const pressRef = useRef<{ el: HTMLElement | null; startTop: number | null; wasFollowing: boolean }>({
    el: null,
    startTop: null,
    wasFollowing: false
  })
  const { contentRef, scrollRef, scrollToBottom, state: stickState } = stick
  useEffect(
    () => () => {
      const heldEl = pressRef.current.el

      if (heldEl) {
        pressRef.current.el = null
        pressRef.current.startTop = null
        pressRef.current.wasFollowing = false
        activeScrollPresses.delete(heldEl)
        notifyScrollPressEnd(heldEl)
      }
    },
    []
  )
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- DOM-event cache (scroll/ResizeObserver callbacks), not an atom mirror
  useEffect(() => {
    const el = scrollRef.current
    const content = contentRef.current
    const stored = pressRef.current

    if (stored.el && (!el || !content || !paneVisible || stored.el !== el)) {
      const prevEl = stored.el
      stored.el = null
      stored.startTop = null
      stored.wasFollowing = false
      activeScrollPresses.delete(prevEl)
      notifyScrollPressEnd(prevEl)
    }

    if (!el || !content || !paneVisible) {
      return
    }

    const resizeMetrics = () => readThreadScrollResizeMetrics(el, clearanceRef.current)

    // ponytail: previous-metrics precision is load-bearing — the predicate must
    // see the frame BEFORE the growth, so a scroll event (which also writes it)
    // can't leave a stale gap that makes a mid-stream resize look like growth.
    // Reuse the metrics already read by ThreadMessageListInner's layout effect
    // BEFORE holdSessionSwitching() invalidated styles, avoiding a forced
    // full-document style recalc + layout on every tab/session switch.
    const seeded = initialMetricsRef?.current ?? null
    const deferSeed = seeded === null && hasNativeResizeObserver()
    let previousResizeMetrics: ThreadScrollRestoreResizeMetrics | null = seeded
      ? seeded.metrics
      : deferSeed
        ? null
        : resizeMetrics()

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

    let lastScrollInput = readerInput.get(el)

    // A completion may fold work above the held answer. Reuse the scroll
    // owner's input guards; never compensate a navigation or bottom follow.
    foldReader.current = () =>
      hold.active &&
      loadSettledRef.current &&
      !isHistorical &&
      !activePress &&
      !stickState.animation &&
      (readerInput.get(el) === lastScrollInput || (!readerMoved(el, 'up') && !readerMoved(el, 'down'))) &&
      !isEditing(el) &&
      !isSelecting(el) &&
      !isTimelineJumping(el) &&
      lastTop === el.scrollTop
        ? el
        : null

    const onWheelIntent = (event: WheelEvent) => {
      if (event.deltaY !== 0) {
        markReaderInput(el, event.deltaY < 0 ? 'up' : 'down')
      }
    }
    // A finger moving down scrolls the transcript up.
    let touchY: number | null = null
    const onTouchStart = (event: TouchEvent) => {
      touchY = event.touches[0]?.clientY ?? null
    }
    const onTouchIntent = (event: TouchEvent) => {
      const y = event.touches[0]?.clientY

      if (y !== undefined && touchY !== null && y !== touchY) {
        markReaderInput(el, y > touchY ? 'up' : 'down')
      }

      touchY = y ?? touchY
    }
    // A press on the scroller itself (its scrollbar) or the timeline rail is an
    // ACTIVE gesture from pointerdown until it ends (pointerup/cancel, lost
    // capture): no timer, so a slow or paused drag stays the reader's. While it
    // is active every scroll is reader movement; when it ends, follow is simply
    // recomputed (at the end: following, otherwise held) and nothing stays
    // armed, so a stationary click leaves no intent behind. A press on text that
    // drags past the slop (a selection drag) moves the view the way it goes.
    let pressedAt: { x: number; y: number } | null = null
    let activePress = stored.el === el
    const clearPress = () => {
      activePress = false

      if (stored.el === el) {
        stored.el = null
        stored.startTop = null
        stored.wasFollowing = false
      }

      activeScrollPresses.delete(el)
    }
    const beginPress = (event: { clientX: number; clientY: number }) => {
      stored.wasFollowing = following()
      stored.startTop = el.scrollTop
      stored.el = el
      pressedAt = { x: event.clientX, y: event.clientY }
      activePress = true
      activeScrollPresses.add(el)
    }
    const onPointerIntent = (event: PointerEvent) => {
      if (event.pointerType === 'mouse' && event.button !== 0) {
        return
      }

      const target = event.target as HTMLElement | null
      const nextPress = target === el || Boolean(target?.closest?.(TIMELINE_RAIL))

      if (activePress && !nextPress) {
        clearPress()
        notifyScrollPressEnd(el)
      }

      if (nextPress) {
        if (!activePress) {
          beginPress(event)
        }
      } else {
        pressedAt = { x: event.clientX, y: event.clientY }
      }
    }
    // Compositor-driven native scrollbars in Chromium can emit mousedown without pointerdown.
    const onMouseDownIntent = (event: MouseEvent) => {
      if (event.button !== 0 || activePress) {
        return
      }

      const target = event.target as HTMLElement | null

      if (target === el || Boolean(target?.closest?.(TIMELINE_RAIL))) {
        beginPress(event)
      }
    }
    const onPressEnd = () => {
      pressedAt = null

      if (!activePress) {
        return
      }

      const { startTop, wasFollowing } = stored
      clearPress()

      if (loadSettledRef.current && !isHistorical && !isEditing(el)) {
        const metrics = resizeMetrics()
        const atEnd = metrics.scrollHeight - metrics.clientHeight - el.scrollTop <= threadScrollEndTolerance()

        if (atEnd && hold.active) {
          hold.set(false)
          void scrollToBottom('instant')
        } else if (!atEnd && !hold.active) {
          // A stationary click/hold while content streamed in did not scroll away:
          // reconcile back to the bottom instead of latching reader hold.
          if (wasFollowing && startTop !== null && el.scrollTop === startTop) {
            scheduleReconcile()
          } else {
            hold.set(true)
          }
        }
      }

      notifyScrollPressEnd(el)
    }
    const onDragIntent = (event: PointerEvent) => {
      if (event.buttons === 0) {
        if (activePress) {
          onPressEnd()
        } else {
          pressedAt = null
        }

        return
      }

      if (!pressedAt) {
        return
      }

      if (
        !activePress &&
        Math.abs(event.clientX - pressedAt.x) + Math.abs(event.clientY - pressedAt.y) > DRAG_SLOP_PX
      ) {
        markReaderInput(el, event.clientY < pressedAt.y ? 'up' : 'down')
      }
    }
    const onMouseLeave = (event: MouseEvent) => {
      if (activePress && event.buttons === 0) {
        onPressEnd()
      }
    }
    const onVisibilityChange = () => {
      if (activePress && document.visibilityState === 'hidden') {
        onPressEnd()
      }
    }
    const onKeyIntent = (event: KeyboardEvent) => {
      const direction = readerScrollKey(event, el)

      if (direction) {
        markReaderInput(el, direction)
      }
    }

    const following = () =>
      loadSettledRef.current &&
      !isHistorical &&
      !hold.active &&
      !activePress &&
      !isEditing(el) &&
      !isSelecting(el) &&
      !isTimelineJumping(el)

    // While following, any layout change re-pins to the bottom, reconciled on
    // the next frame so resize and scroll events in either order have settled.
    let reconcileFrame: number | null = null
    const reconcile = () => {
      reconcileFrame = null

      if (stickState.animation) {
        // A smooth jump is moving the view: let it land, then reconcile.
        scheduleReconcile()

        return
      }

      if (!following()) {
        return
      }

      const metrics = resizeMetrics()
      const bottom = threadScrollTargetTop(THREAD_SCROLL_BOTTOM, metrics)

      if (bottom - el.scrollTop > threadScrollEndTolerance()) {
        el.scrollTop = bottom
        ownPinnedScrollTop = bottom
        lastTop = bottom
      }

      liveScrollStateRef.current = THREAD_SCROLL_BOTTOM
    }
    const scheduleReconcile = () => {
      if (reconcileFrame === null) {
        reconcileFrame = window.requestAnimationFrame(reconcile)
      }
    }

    let lastTop = seeded ? seeded.scrollTop : deferSeed ? 0 : el.scrollTop

    const moved = (way: 'down' | 'up') => activePress || isTimelineJumping(el) || readerMoved(el, way)

    // A settled live scroll event: reader input moving the view up from the end
    // holds it; reader input reaching the end again lets go. Any other movement
    // is layout and only schedules the re-pin. During an inline edit the hold stays as it
    // is, but a reader who moved no longer comes back when a "Worked for" line closes.
    const trackReader = (next: ThreadScrollRestoreResizeMetrics, top: number): void => {
      if (isEditing(el)) {
        if (top !== lastTop && moved(top < lastTop ? 'up' : 'down')) {
          hold.fold = undefined
        }

        return
      }

      const atEnd = next.scrollHeight - next.clientHeight - top <= threadScrollEndTolerance()

      const up = top < lastTop && moved('up')
      const down = hold.active && top > lastTop && moved('down')

      if (!atEnd && (up || down)) {
        const direct = (!hold.active || hold.readerScroll) && !isTimelineJumping(el) && !isSelecting(el)
        hold.set(true, direct)
      } else if (down && atEnd) {
        hold.set(false)
        void scrollToBottom('instant')
      } else if (!atEnd) {
        scheduleReconcile()
      }
    }

    let previousWidth: number | null = deferSeed || seeded !== null ? null : el.clientWidth
    let consumedInput = readerInput.get(el)
    const pendingInput = () => {
      const input = readerInput.get(el)

      return input && input !== consumedInput && performance.now() - input.at <= READER_INTENT_WINDOW_MS
    }
    const stationaryReader = (top: number, metrics: ThreadScrollRestoreResizeMetrics) =>
      hold.active &&
      (top === lastTop ||
        (top < lastTop && Math.abs(metrics.scrollHeight - metrics.clientHeight - top) <= threadScrollEndTolerance())) &&
      !pendingInput() &&
      !activePress &&
      !isEditing(el) &&
      !isSelecting(el) &&
      !isTimelineJumping(el) &&
      !stickState.animation

    const update = () => {
      const nextResizeMetrics = resizeMetrics()

      const top = el.scrollTop

      if (previousResizeMetrics === null) {
        previousResizeMetrics = nextResizeMetrics
        lastTop = top
      }

      const width = el.clientWidth
      const widthChanged = previousWidth !== null && width !== previousWidth

      // Closing the dock can shrink the scroll range past the held top. If
      // Chrome sends that clamp first, leave the saved reply for onResize.
      if (top < lastTop && stationaryReader(top, nextResizeMetrics) && widthChanged) {
        return
      }
      if (previousWidth === null) {
        previousWidth = width
      }
      consumedInput = readerInput.get(el)
      if (loadSettledRef.current && !isHistorical) {
        trackReader(nextResizeMetrics, top)
      }

      lastTop = top
      lastScrollInput = readerInput.get(el)

      const isStaleOwnPin = isOwnPinScrollEvent(el, ownPinnedScrollTop, previousResizeMetrics, nextResizeMetrics)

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
      // A programmatic restore scroll is not a new reading position. Once
      // settled, record fresh intent (including the absence of an anchor).
      const state = threadScrollStateFromMetrics(
        { ...nextResizeMetrics, scrollTop: top },
        hold.active ? threadScrollEndTolerance() : undefined,
        loadSettledRef.current ? undefined : liveScrollStateRef.current
      )
      if (state.kind === 'offset' && hold.active && !isHistorical && loadSettledRef.current) {
        state.anchor = captureReadingAnchor(el)
      }
      liveScrollStateRef.current = state
    }

    const shouldRefreshAnchor = (
      state: ThreadScrollState,
      settled: boolean,
      previous: ThreadScrollRestoreResizeMetrics,
      next: ThreadScrollRestoreResizeMetrics
    ) =>
      hold.active &&
      !restoringReply?.() &&
      shouldReapplyFrozenThreadScrollOffset(state, settled, previous, next)

    const seedOnFirstResize = (nextResizeMetrics: ThreadScrollRestoreResizeMetrics, top: number) => {
      previousResizeMetrics = nextResizeMetrics
      lastTop = top

      if (loadSettledRef.current) {
        liveScrollStateRef.current = threadScrollStateFromMetrics(
          { ...nextResizeMetrics, scrollTop: top },
          hold.active ? 1 : undefined
        )
      }
    }

    const maybeAbsorbOrderAGrowClamp = (
      previous: ThreadScrollRestoreResizeMetrics,
      next: ThreadScrollRestoreResizeMetrics,
      top: number,
      settledLive: boolean
    ): void => {
      if (
        stickState.lastScrollTop !== undefined &&
        top < stickState.lastScrollTop &&
        shouldAbsorbViewportGrowClamp(el, previous, next, {
          isSelecting,
          liveScrollState: liveScrollStateRef.current,
          settledLive,
          stickState
        })
      ) {
        stickState.ignoreScrollToTop = top
        stickState.lastScrollTop = top
        ownPinnedScrollTop = null
      }
    }

    const canPinBottomOnResize = (nextResizeMetrics: ThreadScrollRestoreResizeMetrics, settledLive: boolean) =>
      !hold.active &&
      !activePress &&
      !isTimelineJumping(el) &&
      liveScrollStateRef.current.kind === 'bottom' &&
      previousResizeMetrics !== null &&
      resizeShouldPinBottom(el, previousResizeMetrics, nextResizeMetrics, {
        isSelecting,
        running: isRunningRef.current,
        settledLive
      })

    const foldHoldLetsGo = (metrics: ThreadScrollRestoreResizeMetrics) =>
      !activePress &&
      foldHoldIsOver(hold, el, threadScrollTranscriptHeight(metrics)) &&
      !isEditing(el) &&
      !isSelecting(el)

    const onResize = () => {
      const width = el.clientWidth
      const reflowed = previousWidth !== null && previousWidth !== width
      previousWidth = width
      const nextResizeMetrics = resizeMetrics()
      const settledLive = loadSettledRef.current && !isHistorical

      // Closed rows can take several frames to give their height back.
      if (settledLive && foldHoldLetsGo(nextResizeMetrics)) {
        hold.set(false)
        void scrollToBottom('instant')
      }

      // The one read of the frame, taken before any write below. Every comparison and the final
      // live-state record reuse it instead of forcing a fresh layout after the pin.
      const top = el.scrollTop
      let resolvedTop = top

      if (previousResizeMetrics === null) {
        seedOnFirstResize(nextResizeMetrics, top)

        return
      }

      // Order A: ResizeObserver fired BEFORE the browser's clamped `scroll`
      // event when the viewport grew back. Tell use-stick-to-bottom to ignore
      // this exact downward clamp so its delayed handleScroll does not escape.
      maybeAbsorbOrderAGrowClamp(previousResizeMetrics, nextResizeMetrics, top, settledLive)

      // Same transcript-only metric as the restore loop (resizeShouldPinBottom);
      // use-stick-to-bottom stays the single scroll owner otherwise. A reader
      // who scrolled up is never pinned: after a prepend lands them at their
      // offset, this callback can run before that write's scroll event, and
      // the new scrollTop against the old height reads as "at the bottom".
      if (canPinBottomOnResize(nextResizeMetrics, settledLive)) {
        const pinnedTop = threadScrollTargetTop(THREAD_SCROLL_BOTTOM, nextResizeMetrics)

        if (pinnedTop !== top) {
          el.scrollTop = pinnedTop
          ownPinnedScrollTop = pinnedTop
          resolvedTop = pinnedTop
        }
      }

      // Opening a dock rewraps earlier turns without moving scrollTop. Correct
      // only a stationary reader, before paint. A pending scroll, a drag or a
      // jump owns the view; ordinary stream growth needs no scroll correction.
      if (reflowed && settledLive && stationaryReader(top, nextResizeMetrics)) {
        const anchoredTop = resolveReflowAnchorTop(el, top, nextResizeMetrics, liveScrollStateRef.current)

        if (anchoredTop !== null) {
          resolvedTop = anchoredTop
          el.scrollTop = resolvedTop
          lastTop = resolvedTop
        }
      }

      const state = threadScrollStateFromMetrics(
        { ...nextResizeMetrics, scrollTop: resolvedTop },
        hold.active ? threadScrollEndTolerance() : undefined,
        liveScrollStateRef.current
      )
      // Layout can replace the visible reply without a scroll. Capture before
      // switch cleanup (which may already see the next transcript), but not
      // for bottom follow, composer-only resizes or our own restore writes.
      if (
        resolvedTop === top &&
        state.kind === 'offset' &&
        shouldRefreshAnchor(state, settledLive, previousResizeMetrics, nextResizeMetrics)
      ) {
        state.anchor = captureReadingAnchor(el)
      }
      const previous = previousResizeMetrics
      previousResizeMetrics = nextResizeMetrics
      liveScrollStateRef.current = state

      if (
        shouldScheduleResizeReconcile({
          hasAnimation: Boolean(stickState.animation),
          isRunning: isRunningRef.current,
          next: nextResizeMetrics,
          previous,
          reflowed,
          resolvedTop,
          settledLive,
          stateKind: state.kind
        })
      ) {
        scheduleReconcile()
      }
    }

    el.addEventListener('scroll', update, { passive: true })
    el.addEventListener('wheel', onWheelIntent, { passive: true })
    el.addEventListener('touchstart', onTouchStart, { passive: true })
    el.addEventListener('touchmove', onTouchIntent, { passive: true })
    // Document level: the timeline rail sits outside the scroller, and a drag
    // that started inside it keeps going outside.
    document.addEventListener('pointerdown', onPointerIntent, { capture: true, passive: true })
    document.addEventListener('mousedown', onMouseDownIntent, { capture: true, passive: true })
    document.addEventListener('pointermove', onDragIntent, { capture: true, passive: true })
    document.addEventListener('pointerup', onPressEnd, { capture: true, passive: true })
    document.addEventListener('pointercancel', onPressEnd, { capture: true, passive: true })
    document.addEventListener('lostpointercapture', onPressEnd, { capture: true, passive: true })
    // Chromium can end a native scrollbar drag with a mouseup and no pointerup.
    document.addEventListener('mouseup', onPressEnd, { capture: true, passive: true })
    document.documentElement.addEventListener('mouseleave', onMouseLeave, { passive: true })
    document.addEventListener('visibilitychange', onVisibilityChange, { passive: true })
    window.addEventListener('blur', onPressEnd, { passive: true })
    document.addEventListener('keydown', onKeyIntent, { capture: true })
    const observer = new ResizeObserver(onResize)
    observer.observe(content)
    observer.observe(el)

    return () => {
      clearPendingGrow()

      if (reconcileFrame !== null) {
        window.cancelAnimationFrame(reconcileFrame)
      }

      el.removeEventListener('scroll', update)
      el.removeEventListener('wheel', onWheelIntent)
      el.removeEventListener('touchstart', onTouchStart)
      el.removeEventListener('touchmove', onTouchIntent)
      document.removeEventListener('pointerdown', onPointerIntent, { capture: true })
      document.removeEventListener('mousedown', onMouseDownIntent, { capture: true })
      document.removeEventListener('pointermove', onDragIntent, { capture: true })
      document.removeEventListener('pointerup', onPressEnd, { capture: true })
      document.removeEventListener('pointercancel', onPressEnd, { capture: true })
      document.removeEventListener('lostpointercapture', onPressEnd, { capture: true })
      document.removeEventListener('mouseup', onPressEnd, { capture: true })
      document.documentElement.removeEventListener('mouseleave', onMouseLeave)
      document.removeEventListener('visibilitychange', onVisibilityChange)
      window.removeEventListener('blur', onPressEnd)
      document.removeEventListener('keydown', onKeyIntent, { capture: true })
      foldReader.current = () => null
      observer.disconnect()
    }
  }, [
    clearanceRef,
    contentRef,
    hold,
    initialMetricsRef,
    isHistorical,
    isRunningRef,
    isSelecting,
    liveScrollStateRef,
    loadSettledRef,
    paneVisible,
    restoringReply,
    scrollRef,
    scrollToBottom,
    stickState
  ])

  return foldReader
}
