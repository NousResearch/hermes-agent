import { type ReactNode, useLayoutEffect, useRef } from 'react'

import { lastInputModality } from '@/lib/input-modality'

/** Where the list was left: the first result on screen and those under it, and how far that first
 *  one stood from the top edge. Row keys name the machine and the agent, so another agent's or
 *  machine's list matches none of them and starts at the top. */
let place: null | { keys: string[]; offset: number } = null
let openedKey: null | string = null

/** Remember the result being opened, so coming back by keyboard lands on it. */
export function rememberOpenedResult(key: string): void {
  openedKey = key
}

const rowsOf = (scroller: HTMLElement) => [...scroller.querySelectorAll<HTMLElement>('[data-inbox-key]')]
const topIn = (scroller: HTMLElement, row: HTMLElement) =>
  row.getBoundingClientRect().top - scroller.getBoundingClientRect().top

function savePlace(scroller: HTMLElement): void {
  const rows = rowsOf(scroller)
  const first = rows.findIndex(row => row.getBoundingClientRect().bottom > scroller.getBoundingClientRect().top)

  // At the top, stay at the top: results that arrive meanwhile belong on screen.
  place =
    scroller.scrollTop > 0 && first !== -1
      ? { keys: rows.slice(first).map(row => row.dataset.inboxKey!), offset: topIn(scroller, rows[first]) }
      : null
}

function restorePlace(scroller: HTMLElement): void {
  const rows = new Map(rowsOf(scroller).map(row => [row.dataset.inboxKey, row]))
  const anchor = rows.get(place?.keys.find(key => rows.has(key)))

  if (place && anchor) {
    scroller.scrollTop += topIn(scroller, anchor) - place.offset
  }

  const opened = openedKey === null ? undefined : rows.get(openedKey)
  openedKey = null

  if (opened && lastInputModality() === 'keyboard') {
    opened.querySelector('button')?.focus({ preventScroll: true })
    opened.scrollIntoView({ block: 'nearest' })
  }
}

/** The list's scroll box. It mounts together with its rows and keeps your place for the window's
 *  life, anchored on a row: results that arrive above it do not move what you were reading. */
export function InboxScroller({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)

  useLayoutEffect(() => {
    const scroller = ref.current!
    restorePlace(scroller)

    return () => savePlace(scroller)
  }, [])

  return (
    <div className="h-full overflow-y-auto [scrollbar-gutter:stable]" ref={ref}>
      {children}
    </div>
  )
}
