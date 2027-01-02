/**
 * Keeping the active tab (and the trailing "+") inside a scrolling tab strip.
 *
 * Once a zone has more tabs than fit, opening a new one appended it past the
 * right edge: the tab you just created — and the "+" that created it — were
 * both off-screen, so a second new tab meant scrolling back by hand first.
 * Activating a tab from a keybind or the session list had the same problem in
 * the other direction.
 */

import { type PointerEvent, type RefObject, useCallback, useEffect, useLayoutEffect, useRef } from 'react'

import { DOUBLE_CLICK_MS } from './use-tab-clipped'

export interface TabStripGeometry {
  /** Visible width of the strip. */
  clientWidth: number
  /** The active tab's close button, measured like the tab; none = it can't be closed. */
  close?: { end: number; start: number }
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
export function tabStripScrollLeft(strip: TabStripGeometry): number {
  const { clientWidth, close, tabEnd, tabStart } = strip
  const offset = tabInViewOffset(strip)

  // Where the tab doesn't fit whole, its × must: it stands at the tab's start (Screen, the tools) or at
  // its end (a page).
  if (close && close.start < offset) {
    return close.end - tabStart <= clientWidth ? tabStart : close.start
  }

  if (close && close.end > offset + clientWidth) {
    return Math.max(0, (tabEnd - close.start <= clientWidth ? tabEnd : close.end) - clientWidth)
  }

  return offset
}

function tabInViewOffset({ clientWidth, last, scrollLeft, scrollWidth, tabEnd, tabStart }: TabStripGeometry): number {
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

/** Less than this is a finger that rests on a trackpad, not a scroll. */
const WHEEL_JITTER_PX = 8

interface TabPress {
  /** The tab the press opened. */
  id: string
  /** The user has moved the row since. */
  scrolled: boolean
  /** Where the wheel has got to since, back and forth. */
  wheel: number
}

/** The press that opened a tab, until it is over: a double-click's length after its last release, and
 *  not while the pointer is on another tab, "+" or a scroll arrow. A row that moves sooner puts something
 *  else under the click a tap ends with, or under the next press. */
function useTabPress(
  scrollerRef: RefObject<HTMLDivElement | null>,
  settle: RefObject<((press: TabPress) => void) | undefined>
) {
  const press = useRef<null | TabPress>(null)
  /** 0 while a press on the bar is down. */
  const timer = useRef(0)

  const finish = useCallback(() => {
    const over = press.current
    press.current = null

    if (over) {
      settle.current?.(over)
    }
  }, [settle])

  const wait = useCallback(() => {
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => {
      const bar = scrollerRef.current?.parentElement
      const id = CSS.escape(press.current?.id ?? '')
      const onRow = bar?.querySelector('[role="tablist"]:hover, [data-slot^="pane-tab-scroll"]:hover')

      // The next press is about to land on what the pointer rests on.
      if (press.current && onRow && !bar?.querySelector(`[data-tree-tab="${id}"]:hover`)) {
        wait()
      } else {
        finish()
      }
    }, DOUBLE_CLICK_MS)
  }, [finish, scrollerRef])

  // On the window: a press on the bar can end anywhere, and the focus can come from anywhere.
  useEffect(() => {
    const onKey = ({ key }: KeyboardEvent) => {
      // The keyboard takes over, unless the key goes with the next press.
      if (timer.current && !/^(Alt|Control|Meta|Shift)/.test(key)) {
        finish()
      }
    }

    const onRelease = (event: Event) => {
      // The browser cancels a finger that starts to pan, but it is still down: `touchend` follows.
      const panning = event.type === 'pointercancel' && (event as globalThis.PointerEvent).pointerType === 'touch'

      if (press.current && !timer.current && !panning) {
        wait()
      }
    }

    const releases = ['pointerup', 'pointercancel', 'touchend', 'touchcancel']
    releases.forEach(type => window.addEventListener(type, onRelease, true))
    window.addEventListener('keydown', onKey, true)

    return () => {
      releases.forEach(type => window.removeEventListener(type, onRelease, true))
      window.removeEventListener('keydown', onKey, true)
      window.clearTimeout(timer.current)
    }
  }, [finish, wait])

  const scrolled = () => {
    if (press.current) {
      press.current.scrolled = true
    }
  }

  const barProps = {
    onPointerCancel: scrolled,
    onPointerDownCapture: ({ target }: PointerEvent) => {
      // Nothing moves between a press and its release.
      window.clearTimeout(timer.current)
      timer.current = 0

      if (!(target as Element).closest('[data-tree-tab]')) {
        scrolled()
      } else if (scrollerRef.current) {
        // Writing the offset ends a scroll that still runs, such as a scroll arrow's.
        scrollerRef.current.scrollLeft += 0
      }
    }
  }

  const holdTab = (id: string) => {
    press.current = { id, scrolled: false, wheel: 0 }
    wait()
  }

  return { barProps, holdTab, press }
}

/** Scroll `activeId`'s tab into view whenever the activation or the tab set
 *  changes, and keep it there while tabs or the strip change width. The final
 *  tab brings the "+" along.
 *
 *  Spread `barProps` on the bar, and call `holdTab` when a press opens a tab:
 *  the row then waits until the press is over. A tab opened any other way shows
 *  at once. */
export function useActiveTabVisible(
  scrollerRef: RefObject<HTMLDivElement | null>,
  activeId: string,
  { enabled, shown }: { enabled: boolean; shown: readonly string[] }
) {
  const last = shown.at(-1) === activeId
  const tabCount = shown.length
  const settle = useRef<(press: TabPress) => void>(undefined)
  const { barProps, holdTab, press } = useTabPress(scrollerRef, settle)

  // Layout effect: the scroll write lands in the same frame as the tab's
  // insertion, so a new tab never paints off-screen first.
  useLayoutEffect(() => {
    // Another tab took over, so coming back to the pressed one is no longer its press.
    if (press.current?.id !== activeId) {
      press.current = null
    }

    const scroller = scrollerRef.current

    if (!enabled || !scroller) {
      return
    }

    const find = () => scroller.querySelector<HTMLElement>(`[data-tree-tab="${CSS.escape(activeId)}"]`)
    const found = find()

    if (!found) {
      return
    }

    let tab = found

    const target = () => {
      // Right-to-left strips start at the right edge, and Chromium counts their
      // scrollLeft from 0 down to -max: measure from the start edge and flip the
      // sign. Read each time: a language switch flips it without a remount.
      const sign = getComputedStyle(scroller).direction === 'rtl' ? -1 : 1
      // Rects, not offsetLeft: the tab's offsetParent is the header strip (the
      // scroller itself isn't positioned), so offsets would be measured against
      // the wrong origin.
      const view = scroller.getBoundingClientRect()
      const scrolled = sign * scroller.scrollLeft

      const edges = (element: Element) => {
        const rect = element.getBoundingClientRect()
        const start = (sign > 0 ? rect.left - view.left : view.right - rect.right) + scrolled

        return { end: start + rect.width, start }
      }

      const { end: tabEnd, start: tabStart } = edges(tab)
      const close = tab.querySelector('[data-slot="pane-tab-close"]')

      return (
        sign *
        tabStripScrollLeft({
          clientWidth: scroller.clientWidth,
          close: close ? edges(close) : undefined,
          last,
          scrollLeft: scrolled,
          scrollWidth: scroller.scrollWidth,
          tabEnd,
          tabStart
        })
      )
    }

    // A pixel off counts as there: at fractional zoom the browser rounds the offset
    // it was given (323 reads back as 323.2), and a right-to-left strip stops a whole
    // pixel short of its rounded scrollWidth.
    const inView = () => Math.abs(target() - scroller.scrollLeft) < 2

    const reveal = () => {
      if (tab.isConnected && press.current?.id !== activeId && !inView()) {
        scroller.scrollLeft = target()
      }
    }

    reveal()

    if (typeof ResizeObserver !== 'function') {
      return
    }

    // A width change with no scroll — a sent chat's title and status mark
    // landing in its tab, the strip's own scroll arrow appearing and narrowing
    // it — left the active tab clipped and pushed the "+" under that arrow, so
    // a click on "+" scrolled instead of opening a tab. Follow those changes
    // until the user scrolls the active tab out of view.
    let following = true
    let direction = getComputedStyle(scroller).direction

    // A draft that becomes a saved chat gets a new node for its tab.
    const findAgain = () => {
      const now = tab.isConnected ? null : find()

      if (now) {
        tab = now
        observeTabs()
      }
    }

    const onScroll = () => {
      findAgain()
      const now = getComputedStyle(scroller).direction

      // A direction switch (a right-to-left language turned on or off) makes the
      // browser reset the offset and fire a scroll of its own: not the user's.
      if (now !== direction) {
        direction = now

        if (following) {
          reveal()
        }

        return
      }

      following = inView()
    }
    const observer = new ResizeObserver(() => {
      findAgain()

      if (following) {
        reveal()
      }
    })

    // The tabs themselves: their session wrappers are display: contents and
    // never report a size of their own.
    const observeTabs = () => {
      for (const child of [...scroller.children, ...scroller.querySelectorAll('[data-tree-tab]')]) {
        observer.observe(child)
      }
    }

    observer.observe(scroller)
    observeTabs()

    // Ahead of the strip's own wheel handler. A few pixels already bring up the scroll arrow, which
    // pushes every tab aside.
    const onWheel = (event: WheelEvent) => {
      const held = press.current

      if (!held || held.scrolled) {
        return
      }

      held.wheel += Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY
      held.scrolled = Math.abs(held.wheel) >= WHEEL_JITTER_PX

      if (!held.scrolled) {
        event.preventDefault()
        event.stopImmediatePropagation()
      }
    }

    scroller.addEventListener('scroll', onScroll, { passive: true })
    scroller.addEventListener('wheel', onWheel, { capture: true, passive: false })

    settle.current = ({ id, scrolled }) => {
      following ||= id === activeId && !scrolled

      if (following) {
        reveal()
      }
    }

    return () => {
      settle.current = undefined
      observer.disconnect()
      scroller.removeEventListener('scroll', onScroll)
      scroller.removeEventListener('wheel', onWheel, true)
    }
  }, [activeId, enabled, last, press, scrollerRef, tabCount])

  return { barProps, holdTab }
}
