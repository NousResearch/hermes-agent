import { type RefObject, useEffect, useRef } from 'react'

import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { isTabClosing } from '@/store/session-open-intent'
import { isSessionRemovalPending } from '@/store/session-removal'

/** How long a just-selected row keeps itself in view while the sidebar settles: the agents list
 *  shares its height with the sections under it, which grow and shrink as the new chat loads. */
const SETTLE_MS = 2000

// Whether the selected agent is only the one left in front by a closed tab. Any later change to what
// selects an agent (the focused chat, or the window's own agent behind a draft) settles it again.
let selectedByTabClose = false

for (const store of [$focusedStoredSessionId, $activeGatewayProfile, $activeConnectionId]) {
  store.listen(() => {
    selectedByTabClose = isTabClosing()
  })
}

/** Nobody chose the selected agent: a closed tab left it in front, or the chat in front is being
 *  archived or deleted, whose row (and with it its agent) goes before its tab does. */
const selectedByRemoval = (): boolean => selectedByTabClose || isSessionRemovalPending($focusedStoredSessionId.get())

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

/** A row that becomes the selected agent scrolls itself into the sidebar's view: a new agent
 *  sorts wherever its name lands, often below the fold, and opening its chat used to leave the
 *  selected row out of sight. Already-visible rows do not move, a row nobody chose
 *  (`selectedByRemoval`) leaves the list still, and the list stops following the row the moment the
 *  user scrolls it themselves. */
export function useRevealWhenSelected<T extends HTMLElement>(selected: boolean): RefObject<null | T> {
  const ref = useRef<null | T>(null)

  useEffect(() => {
    const el = ref.current
    const scroller = el && selected && !selectedByRemoval() ? scrollerOf(el) : null

    if (!el || !scroller) {
      return
    }

    revealInScroller(el, scroller)

    if (typeof ResizeObserver === 'undefined') {
      return
    }

    const follow = new ResizeObserver(() => revealInScroller(el, scroller))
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
