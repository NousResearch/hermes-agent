import { type ReactNode, useContext, useLayoutEffect, useRef } from 'react'

import { lastInputModality } from '@/lib/input-modality'

import { RouteTileContext } from '../overlays/overlay-view'

import { type Anchor, keepPlace, readAnchors, rowsOf } from './inbox-list'

/** How a list was left: where its results stood (none at the top), those on screen or below it, and the one
 *  on screen that had the focus. Row keys name the machine and the agent, so another agent's or machine's
 *  list matches none of them and starts at the top. */
interface Place {
  anchors: Anchor[]
  focused?: string
  keys: string[]
}

/** The page and an Inbox in a split (`RouteTileContext`) each keep their own. */
const places = new Map<boolean, Place>()

function readPlace(scroller: HTMLElement): Place {
  const box = scroller.getBoundingClientRect()
  const rows = rowsOf(scroller).filter(row => row.getBoundingClientRect().bottom > box.top)

  // Opening a result leaves the focus on its row. Scrolled out of sight, it is not where you were.
  const focused = rows.find(row => row.matches(':focus-within') && row.getBoundingClientRect().top < box.bottom)

  return {
    // Without the elements, which are about to leave the page.
    anchors: readAnchors(scroller).map(({ key, top, weight }) => ({ key, top, weight })),
    focused: focused?.dataset.inboxKey,
    keys: rows.map(row => row.dataset.inboxKey!)
  }
}

function restorePlace(scroller: HTMLElement, place: Place): void {
  keepPlace(scroller, place.anchors)

  if (place.focused === undefined || lastInputModality() !== 'keyboard') {
    return
  }

  const rows = new Map(rowsOf(scroller).map(row => [row.dataset.inboxKey, row]))
  // Under Unread the opened result has left the list by now: go on from the one after it, else before it, else
  // the first (its routine's next one, until now folded below it).
  const at = place.keys.indexOf(place.focused)
  const nearest = [...place.keys.slice(at), ...place.keys.slice(0, at).reverse()].find(key => rows.has(key))
  const focused = rows.get(nearest) ?? rows.values().next().value

  if (focused) {
    focused.querySelector('button')?.focus({ preventScroll: true })
    focused.scrollIntoView({ block: 'nearest' })
  }
}

/** The list's scroll box. It mounts together with its rows and keeps your place for the window's
 *  life, by the same rule `InboxList` uses while it is on the page: results that arrive do not move it. */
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
