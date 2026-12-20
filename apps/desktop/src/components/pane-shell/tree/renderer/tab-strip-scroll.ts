/**
 * Keeping the active tab (and the trailing "+") inside a scrolling tab strip.
 *
 * Once a zone has more tabs than fit, opening a new one appended it past the
 * right edge: the tab you just created — and the "+" that created it — were
 * both off-screen, so a second new tab meant scrolling back by hand first.
 * Activating a tab from a keybind or the session list had the same problem in
 * the other direction.
 */

import { type RefObject, useEffect } from 'react'

export interface TabStripGeometry {
  /** Visible width of the strip. */
  clientWidth: number
  /** Active tab is the LAST one, so reveal the trailing "+" along with it. */
  last: boolean
  scrollLeft: number
  /** Full scroll content: every tab plus the trailing "+". */
  scrollWidth: number
  /** Active tab's edges, measured from the start of the scroll content. */
  tabEnd: number
  tabStart: number
}

/** Where the strip should be scrolled to for the active tab to be in view —
 *  the current offset when it already is (the caller skips the write). */
export function tabStripScrollLeft({
  clientWidth,
  last,
  scrollLeft,
  scrollWidth,
  tabEnd,
  tabStart
}: TabStripGeometry): number {
  const max = Math.max(0, scrollWidth - clientWidth)

  // The last tab scrolls to the very end rather than to its own edge: the "+"
  // lives after it in the same scroll content and has to come along.
  if (last) {
    return max
  }

  if (tabStart < scrollLeft) {
    return Math.min(tabStart, max)
  }

  if (tabEnd > scrollLeft + clientWidth) {
    return Math.min(tabEnd - clientWidth, max)
  }

  return Math.min(scrollLeft, max)
}

/** Scroll `activeId`'s tab into view whenever the activation or the tab set
 *  changes, and keep it there while tabs or the strip change width. `last`
 *  drives the "+"-follows-the-final-tab case. */
export function useActiveTabVisible(
  scrollerRef: RefObject<HTMLDivElement | null>,
  activeId: string,
  { enabled, last, tabCount }: { enabled: boolean; last: boolean; tabCount: number }
): void {
  // Passive effect: avoids forcing synchronous style recalc + layout during
  // React commit on tab switch while still scrolling the active tab into view.
  useEffect(() => {
    const scroller = scrollerRef.current

    if (!enabled || !scroller) {
      return
    }

    const tab = scroller.querySelector<HTMLElement>(`[data-tree-tab="${CSS.escape(activeId)}"]`)

    if (!tab) {
      return
    }

    const targetWithDirection = () => {
      // Right-to-left strips start at the right edge, and Chromium counts their
      // scrollLeft from 0 down to -max: measure from the start edge and flip the
      // sign. Read each time: a language switch flips it without a remount.
      const dir = getComputedStyle(scroller).direction
      const sign = dir === 'rtl' ? -1 : 1
      // Rects, not offsetLeft: the tab's offsetParent is the header strip (the
      // scroller itself isn't positioned), so offsets would be measured against
      // the wrong origin.
      const view = scroller.getBoundingClientRect()
      const rect = tab.getBoundingClientRect()
      const scrolled = sign * scroller.scrollLeft
      const tabStart = (sign > 0 ? rect.left - view.left : view.right - rect.right) + scrolled

      return {
        dir,
        next:
          sign *
          tabStripScrollLeft({
            clientWidth: scroller.clientWidth,
            last,
            scrollLeft: scrolled,
            scrollWidth: scroller.scrollWidth,
            tabEnd: tabStart + rect.width,
            tabStart
          })
      }
    }

    // Within a pixel counts as there: at fractional zoom the browser rounds the
    // offset it was given (323 reads back as 323.2).
    const reveal = () => {
      const { dir, next } = targetWithDirection()

      if (Math.abs(next - scroller.scrollLeft) >= 1) {
        scroller.scrollLeft = next
      }

      return dir
    }

    let direction = reveal()

    if (typeof ResizeObserver !== 'function') {
      return
    }

    // A width change with no scroll — a sent chat's title and status mark
    // landing in its tab, the strip's own scroll arrow appearing and narrowing
    // it — left the active tab clipped and pushed the "+" under that arrow, so
    // a click on "+" scrolled instead of opening a tab. Follow those changes
    // until the user scrolls the active tab out of view.
    let following = true

    const onScroll = () => {
      const { dir, next } = targetWithDirection()

      // A direction switch (a right-to-left language turned on or off) makes the
      // browser reset the offset and fire a scroll of its own: not the user's.
      if (dir !== direction) {
        direction = dir

        if (following && Math.abs(next - scroller.scrollLeft) >= 1) {
          scroller.scrollLeft = next
        }

        return
      }

      following = Math.abs(next - scroller.scrollLeft) < 1
    }
    const observer = new ResizeObserver(() => {
      if (following) {
        reveal()
      }
    })

    observer.observe(scroller)

    // The tabs themselves: their session wrappers are display: contents and
    // never report a size of their own.
    for (const child of [...scroller.children, ...scroller.querySelectorAll('[data-tree-tab]')]) {
      observer.observe(child)
    }

    scroller.addEventListener('scroll', onScroll, { passive: true })

    return () => {
      observer.disconnect()
      scroller.removeEventListener('scroll', onScroll)
    }
  }, [activeId, enabled, last, scrollerRef, tabCount])
}
