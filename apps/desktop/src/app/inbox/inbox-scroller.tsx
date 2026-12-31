import { type ReactNode, useContext, useLayoutEffect, useRef } from 'react'

import { lastInputModality } from '@/lib/input-modality'

import { RouteTileContext } from '../overlays/overlay-view'

/** How a list was left: the first result on screen and those under it, how far that first one stood
 *  from the top edge, and the result on screen that had the focus. Row keys name the machine and the
 *  agent, so another agent's or machine's list matches none of them and starts at the top. */
interface Place {
  atTop: boolean
  focused?: string
  keys: string[]
  offset: number
}

/** The page and an Inbox in a split (`RouteTileContext`) each keep their own. */
const places = new Map<boolean, Place>()

const rowsOf = (scroller: HTMLElement) => [...scroller.querySelectorAll<HTMLElement>('[data-inbox-key]')]

function readPlace(scroller: HTMLElement): Place {
  const box = scroller.getBoundingClientRect()
  const rows = rowsOf(scroller).filter(row => row.getBoundingClientRect().bottom > box.top)

  // Opening a result leaves the focus on its row. Scrolled out of sight, it is not where you were.
  const focused = rows.find(row => row.matches(':focus-within') && row.getBoundingClientRect().top < box.bottom)

  return {
    // At the top, stay at the top: results that arrive meanwhile belong on screen.
    atTop: scroller.scrollTop <= 0,
    focused: focused?.dataset.inboxKey,
    keys: rows.map(row => row.dataset.inboxKey!),
    offset: rows.length ? rows[0].getBoundingClientRect().top - box.top : 0
  }
}

function restorePlace(scroller: HTMLElement, place: Place): void {
  const rows = new Map(rowsOf(scroller).map(row => [row.dataset.inboxKey, row]))
  const anchor = place.atTop ? undefined : rows.get(place.keys.find(key => rows.has(key)))

  if (anchor) {
    scroller.scrollTop += anchor.getBoundingClientRect().top - scroller.getBoundingClientRect().top - place.offset
  }

  if (place.focused === undefined || lastInputModality() !== 'keyboard') {
    return
  }

  // Under Unread the opened result has left the list by now: go on from the one after it, else before it.
  const at = place.keys.indexOf(place.focused)
  const nearest = [...place.keys.slice(at), ...place.keys.slice(0, at).reverse()].find(key => rows.has(key))
  const focused = rows.get(nearest)

  if (focused) {
    focused.querySelector('button')?.focus({ preventScroll: true })
    focused.scrollIntoView({ block: 'nearest' })
  }
}

/** The list's scroll box. It mounts together with its rows and keeps your place for the window's
 *  life, anchored on a row: results that arrive above it do not move what you were reading. */
export function InboxScroller({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)
  const inSplit = useContext(RouteTileContext)

  useLayoutEffect(() => {
    const scroller = ref.current!
    const place = places.get(inSplit)
    const width = scroller.clientWidth

    // The page mounts beside the chat list and is widened before it is painted: previews above the place
    // that wrapped for that moment would leave it short. Reports once, with the width it is painted at.
    const settled = new ResizeObserver(() => {
      settled.disconnect()

      if (place && scroller.clientWidth !== width) {
        restorePlace(scroller, place)
      }
    })

    if (place) {
      restorePlace(scroller, place)
      settled.observe(scroller)
    }

    return () => {
      settled.disconnect()
      places.set(inSplit, readPlace(scroller))
    }
  }, [inSplit])

  return (
    <div className="inbox-list h-full overflow-y-auto [scrollbar-gutter:stable]" ref={ref}>
      {children}
    </div>
  )
}
