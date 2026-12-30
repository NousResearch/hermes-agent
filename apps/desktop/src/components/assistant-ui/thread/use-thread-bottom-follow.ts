import { type RefObject, useEffect } from 'react'
import type { ScrollToBottom } from 'use-stick-to-bottom'

import { hasNativeResizeObserver } from '@/lib/native-observer'
import { onScrollToBottomRequest, publishThreadAtBottom, resetPublishedThreadScroll } from '@/store/thread-scroll'

/**
 * A reader has to be this far from the bottom before the jump pill appears.
 * `use-stick-to-bottom` reports `isAtBottom: false` for far less than that: any
 * upward wheel tick (even a trackpad finger-lift at distance 0) and any scroll
 * event that merely moves `scrollTop` backwards (elastic overscroll bouncing
 * back from `max + N` to `max`). Publishing the pill off that boolean is the
 * HADESK-1015 flash, so visibility is gated on the measured distance instead.
 */
export const JUMP_BUTTON_SHOW_THRESHOLD_PX = 48

/**
 * Once shown, the pill stays until the reader is back within this band.
 * The gap to the show threshold is hysteresis: a finger hovering right on the
 * boundary cannot strobe the pill in and out.
 */
export const JUMP_BUTTON_HIDE_THRESHOLD_PX = 16

/** A reader parked this long has stopped scrolling past the composer; bring it back. */
export const COMPOSER_UNDIM_AFTER_STALL_MS = 5000

/** Live distance from the bottom edge, clamped for both bottom and top-edge elastic overscroll. */
export function threadScrollDistanceFromElement(
  element: Pick<HTMLElement, 'clientHeight' | 'scrollHeight' | 'scrollTop'>
): number {
  return Math.max(0, element.scrollHeight - element.clientHeight - Math.max(0, element.scrollTop))
}

export interface ThreadJumpButtonVisibilityInput {
  /** Measured distance from the bottom, already clamped to >= 0. */
  distanceFromBottom: number
  isAtBottom: boolean
  isHistorical: boolean
  /** Whether the pill is currently shown — the hysteresis latch. */
  visible: boolean
}

/**
 * Pure visibility decision for the floating jump pill.
 *
 * - A historical transcript window always offers the pill: the user is viewing
 *   an older page, not the live tail, so there is no "bottom" to be near.
 * - The live tail always hides it while `isAtBottom` holds.
 * - Otherwise show past the show threshold, hide within the hide threshold,
 *   and keep the previous state in the band between them.
 *
 * A short, non-overflowing transcript has `distanceFromBottom === 0`, so it can
 * never flash.
 */
export function resolveThreadJumpButtonVisibility({
  distanceFromBottom,
  isAtBottom,
  isHistorical,
  visible
}: ThreadJumpButtonVisibilityInput): boolean {
  if (isHistorical) {
    return true
  }

  if (isAtBottom) {
    return false
  }

  if (distanceFromBottom > JUMP_BUTTON_SHOW_THRESHOLD_PX) {
    return true
  }

  if (distanceFromBottom <= JUMP_BUTTON_HIDE_THRESHOLD_PX) {
    return false
  }

  return visible
}

/**
 * Waking from display: hidden (HUD mode hides the main window; OS hide does the
 * same to any window) freezes rAF and ResizeObserver, so measurements and
 * scrollTop are stale. Active turns disable Chromium's background throttling
 * and can keep `visibilityState` pinned `visible`, so window focus is the only
 * remaining foreground edge.
 */
export function subscribeToThreadForeground(shouldReanchor: () => boolean, onReanchor: () => void): () => void {
  let frameId: number | null = null
  let framePending = false

  const onForeground = () => {
    if (framePending || document.visibilityState !== 'visible' || !shouldReanchor()) {
      return
    }

    framePending = true

    const scheduledId = requestAnimationFrame(() => {
      frameId = null
      framePending = false

      if (document.visibilityState === 'visible' && shouldReanchor()) {
        onReanchor()
      }
    })

    // Browser callbacks are asynchronous; the guard also keeps synchronous
    // requestAnimationFrame test doubles from leaving a completed frame pending.
    if (framePending) {
      frameId = scheduledId
    }
  }

  document.addEventListener('visibilitychange', onForeground)
  window.addEventListener('focus', onForeground)

  return () => {
    document.removeEventListener('visibilitychange', onForeground)
    window.removeEventListener('focus', onForeground)

    if (frameId !== null) {
      cancelAnimationFrame(frameId)
    }

    frameId = null
    framePending = false
  }
}

interface ThreadBottomFollowOptions {
  contentRef: RefObject<HTMLElement | null>
  isAtBottom: boolean
  isHistorical: boolean
  paneVisible: boolean
  requestToLatest: (source?: 'submit') => void
  scrollRef: RefObject<HTMLElement | null>
  scrollSessionId: string | null
  scrollToBottomUnlessSelecting: (...args: Parameters<ScrollToBottom>) => unknown
}

/**
 * Mirror this thread's live scroll position into the composer-facing store,
 * with the hysteresis above. Only the transitions publish: the pill's atom and
 * the composer's dim atom stay untouched while the reader bounces around the
 * bottom, so nothing outside this subtree can flash.
 */
export function useThreadBottomFollow({
  contentRef,
  isAtBottom,
  isHistorical,
  paneVisible,
  requestToLatest,
  scrollRef,
  scrollSessionId,
  scrollToBottomUnlessSelecting
}: ThreadBottomFollowOptions) {
  useEffect(() => {
    if (!paneVisible) {
      return
    }

    const publisher = { paneVisible, sessionId: scrollSessionId }

    // Live-tail fast path: zero scroll/ResizeObserver listeners or layout reads while parked at bottom.
    if (isAtBottom && !isHistorical) {
      publishThreadAtBottom(true, publisher)
      return
    }

    const element = scrollRef.current
    const content = contentRef.current
    // Mirrors the last value published below, not the store: hidden panes never
    // publish, and a silent pane must not skip its first write on unhide.
    let visible = false
    let published: { scrolledUp: boolean; visible: boolean } | null = null
    let undimTimer = 0

    const publish = (nextVisible: boolean, nextScrolledUp: boolean) => {
      if (published?.visible === nextVisible && published.scrolledUp === nextScrolledUp) {
        return
      }

      published = { scrolledUp: nextScrolledUp, visible: nextVisible }

      if (nextVisible) {
        publishThreadAtBottom(false, publisher, nextScrolledUp)
      } else {
        publishThreadAtBottom(true, publisher)
      }
    }

    const clearUndim = () => {
      window.clearTimeout(undimTimer)
      undimTimer = 0
    }

    const armUndim = () => {
      clearUndim()
      undimTimer = window.setTimeout(() => {
        undimTimer = 0

        if (visible) {
          publish(true, false)
        }
      }, COMPOSER_UNDIM_AFTER_STALL_MS)
    }

    /**
     * Re-derive visibility from live metrics. `restartUndim` is the scroll leg:
     * an active scroller re-dims the composer and pushes the stall timer out.
     * The ResizeObserver leg only re-evaluates visibility, so content growing
     * under a stalled reader cannot re-dim a composer it already brought back.
     */
    const measure = (restartUndim: boolean) => {
      // Skip DOM geometry reads when visibility is statically determined by
      // isHistorical (always true) or isAtBottom (always false).
      const distance =
        isHistorical || isAtBottom || !element ? 0 : threadScrollDistanceFromElement(element)
      const nextVisible = resolveThreadJumpButtonVisibility({
        distanceFromBottom: distance,
        isAtBottom,
        isHistorical,
        visible
      })
      const revealed = nextVisible && !visible

      visible = nextVisible

      if (!nextVisible) {
        clearUndim()
        publish(false, false)
        return
      }

      if (revealed || restartUndim) {
        publish(true, true)
        armUndim()
      }
    }

    const onScroll = () => measure(true)

    if (!hasNativeResizeObserver() || !element) {
      measure(true)
    }

    element?.addEventListener('scroll', onScroll, { passive: true })

    // Async relayout (streaming growth, images, the budget backfill) changes
    // scrollHeight with no scroll event. If the reader escaped the lock just
    // shy of the threshold and the reply grows past it, this is what reveals
    // the pill instead of leaving them stranded without one.
    const resize = new ResizeObserver(() => measure(false))

    if (element) {
      resize.observe(element)
    }

    if (content) {
      resize.observe(content)
    }

    return () => {
      clearUndim()
      element?.removeEventListener('scroll', onScroll)
      resize.disconnect()
    }
  }, [contentRef, isAtBottom, isHistorical, paneVisible, scrollRef, scrollSessionId])

  useEffect(
    () => () => resetPublishedThreadScroll({ paneVisible, sessionId: scrollSessionId }),
    [paneVisible, scrollSessionId]
  )

  // Floating jump button (outside this subtree) → return to the bottom. Both
  // the armed-restore path and the plain path use the same spring; reduced
  // motion still jumps instantly.
  useEffect(
    () => onScrollToBottomRequest(requestToLatest, scrollSessionId),
    [requestToLatest, scrollSessionId]
  )

  // Waking from display: hidden (HUD mode hides the main window; OS hide does
  // the same to any window): rAF and ResizeObserver may have been frozen, so
  // the virtualizer's measurements — and scrollTop itself — are stale. Active
  // turns disable Chromium's background throttling, which can keep visibility
  // pinned at `visible`; window focus is then the only foreground edge. If the
  // user was following the bottom, re-anchor on either signal. Consult this
  // thread's local state rather than the composer-facing global mirror, which
  // can be overwritten by another mounted pane; leave a scrolled-up reader
  // exactly where they were.
  useEffect(
    () =>
      subscribeToThreadForeground(
        () => isAtBottom,
        () => void scrollToBottomUnlessSelecting('instant')
      ),
    [isAtBottom, scrollToBottomUnlessSelecting]
  )
}
