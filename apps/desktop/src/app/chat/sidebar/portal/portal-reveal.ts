import { type RefObject, useEffect, useRef } from 'react'

import { hasNativeResizeObserver } from '@/lib/native-observer'

/** How long a just-selected row keeps itself in view while the sidebar settles: the agents list
 *  shares its height with the sections under it, which grow and shrink as the new chat loads. */
const SETTLE_MS = 2000

/** The nearest ancestor that scrolls vertically: the sidebar's own list, never the window. */
function scrollerOf(el: HTMLElement): HTMLElement | null {
  for (let node = el.parentElement; node; node = node.parentElement) {
    if (/(auto|scroll)/.test(getComputedStyle(node).overflowY)) {
      return node
    }
  }

  return null
}

/** Scroll only `el`'s scroller, and only when `el` is not fully in view; it then lands in the
 *  middle, so the list's height changing a little afterwards cannot push it back out. */
export function revealInScroller(el: HTMLElement, scroller = scrollerOf(el)): void {
  if (!scroller) {
    return
  }

  const box = el.getBoundingClientRect()
  const view = scroller.getBoundingClientRect()

  if (box.top >= view.top && box.bottom <= view.bottom) {
    return
  }

  scroller.scrollTop += box.top - view.top - (view.height - box.height) / 2
}

/** Bring a selected agent into view: its open chat's row when the sidebar shows one, else the
 *  agent's own row. Any part of that chat in view is enough: a chat clicked in a long list leaves
 *  the list where it was, and going to the agent's row would carry it off screen (HADESK-1256). */
function revealAgent(heading: HTMLElement, scroller: HTMLElement): void {
  const chat = heading
    .closest('[data-slot="agent-group"]')
    ?.querySelector<HTMLElement>('[data-session-key] [aria-current="page"]')

  if (!chat || chat.closest('[hidden], [inert]')) {
    revealInScroller(heading, scroller)

    return
  }

  const box = chat.getBoundingClientRect()
  const view = scroller.getBoundingClientRect()

  if (box.bottom <= view.top || box.top >= view.bottom) {
    revealInScroller(chat, scroller)
  }
}

/** A row that becomes the selected agent scrolls itself into the sidebar's view: a new agent
 *  sorts wherever its name lands, often below the fold, and opening its chat used to leave the
 *  selected row out of sight. Already-visible rows do not move, and the list stops following
 *  the row the moment the user scrolls it themselves. */
export function useRevealWhenSelected<T extends HTMLElement>(selected: boolean): RefObject<null | T> {
  const ref = useRef<null | T>(null)

  useEffect(() => {
    const el = ref.current
    const scroller = el && selected ? scrollerOf(el) : null

    if (!el || !scroller) {
      return
    }

    const reveal = () => revealAgent(el, scroller)

    if (typeof ResizeObserver === 'undefined') {
      reveal()

      return
    }

    // Native ResizeObserver fires immediately after Blink's natural layout pass
    // before first paint; skip the synchronous getBoundingClientRect() reflow
    // during React commit and let the observer deliver it.
    if (!hasNativeResizeObserver()) {
      reveal()
    }

    const follow = new ResizeObserver(reveal)
    const stop = () => follow.disconnect()
    const timer = setTimeout(stop, SETTLE_MS)
    follow.observe(scroller)
    scroller.addEventListener('wheel', stop, { once: true, passive: true })
    scroller.addEventListener('pointerdown', stop, { once: true })

    return () => {
      clearTimeout(timer)
      stop()
      scroller.removeEventListener('wheel', stop)
      scroller.removeEventListener('pointerdown', stop)
    }
  }, [selected])

  return ref
}
