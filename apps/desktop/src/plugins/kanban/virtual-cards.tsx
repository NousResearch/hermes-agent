/**
 * A column's cards, virtualized once there are enough of them to matter.
 *
 * The done column is a board's whole history, which on a long-lived board is thousands of rows.
 * Mounting all of them on every board change is what made the page crawl, so past VIRTUALIZE_AT rows
 * the column renders a scroll area sized for every card and mounts only the ones near the viewport
 * plus a small overscan. Nothing is capped or filtered out: every card is one scroll away.
 *
 * Rows are measured (`measureElement`), so a two-line title and a four-line summary both get the room
 * they paint. House pattern: `app/chat/sidebar/virtual-session-list.tsx`.
 *
 * Two behaviours keep a virtual list from feeling worse than a long one:
 *  - what the reader is looking at holds its place when cards land, leave or turn out taller above it (a
 *    completion lands at the top of done and, without this, pushes what they were reading down a row), and
 *  - a row in use (focused, being dragged, its menu open) stays mounted, so scrolling or a board change
 *    never drops the keyboard's place or the drag.
 *
 * This module is the window only: the caller renders each slot's own card, so it never imports the
 * board's card component (no cycle with board.tsx).
 */

import { useVirtualizer } from '@tanstack/react-virtual'
import { type RefObject, useCallback, useLayoutEffect, useMemo, useReducer, useRef, useState } from 'react'

/** The 0.5rem (gap-2) the column puts between cards; the virtualizer lays rows out on its own. */
const ROW_GAP_PX = 8

/** Cold-start height of one card: a two-line title, a two-line summary and the footer row. Rows are
 *  measured on first paint, so this only has to be close enough that the scroll thumb does not jump. */
export const CARD_ROW_ESTIMATE_PX = 96

const OVERSCAN_ROWS = 8

/** Below this a column keeps the plain list: a virtualizer over twelve cards buys nothing and costs a
 *  resize observer, a sizer element and an absolutely placed row per card. */
export const VIRTUALIZE_AT = 40

/** A card the user is holding: focus inside it, a drag that started on it, or its open context menu. */
const HELD_CARD = '[data-kanban-card]:is([data-dragging], [data-state="open"], :focus, :focus-within)'

/** One mounted row: where it goes, and what to attach its measurement to. */
export interface VirtualSlot {
  index: number
  item: { id: string }
  measure: (element: Element | null) => void
  style: { transform: string }
}

/** A laid-out row: which card, and where in the scroll area. */
interface Row {
  end: number
  id: string
  start: number
}

/**
 * How far what the reader sees moved between two layouts, from the rows around the viewport in the old one.
 * The rows that kept their order are the list the reader is in; the first of them in view is what must stay
 * put. A card that itself went elsewhere (a priority change) is out of order and is not followed. When fewer
 * than two thirds kept it the list was sorted anew: there is no place to keep, and nothing moves.
 */
export function readerShift(before: Row[], startOf: (id: string) => number | undefined, view: Omit<Row, 'id'>): number {
  const rows = before.flatMap(row => {
    const now = startOf(row.id)

    return now === undefined ? [] : [{ ...row, now }]
  })

  // Longest run of rows, ending at each, that are still in order.
  const runs = rows.reduce<Array<typeof rows>>((all, row) => {
    const longest = all.reduce<typeof rows>(
      (best, run) => (run.at(-1)!.now < row.now && run.length > best.length ? run : best),
      []
    )

    return [...all, [...longest, row]]
  }, [])

  const kept = runs.reduce<typeof rows>((best, run) => (run.length > best.length ? run : best), [])
  const held = kept.find(row => row.end > view.start && row.start < view.end)

  return held && kept.length * 3 >= rows.length * 2 ? held.now - held.start : 0
}

/** The scroll element, handed to the virtualizer once it exists. The first render has no element, so a
 *  callback ref is what lets the virtualizer see one. */
export function useScrollerElement(): [(element: HTMLDivElement | null) => void, HTMLElement | null] {
  const [element, setElement] = useState<HTMLDivElement | null>(null)
  const attach = useCallback((node: HTMLDivElement | null) => setElement(node), [])

  return [attach, element]
}

/**
 * The slots to mount for `items`, inside a scroll area (`ref={sizer}`) `totalSize` tall. The caller renders
 * each slot's own card and gives it `ref={slot.measure}` and `style={slot.style}`.
 */
export function useCardWindow<T extends { id: string }>(
  items: T[],
  scroller: HTMLElement | null
): { sizer: RefObject<HTMLDivElement | null>; slots: VirtualSlot[]; totalSize: number } {
  const indexOf = useMemo(() => new Map(items.map((entry, index) => [entry.id, index])), [items])

  const virtualizer = useVirtualizer({
    count: items.length,
    estimateSize: () => CARD_ROW_ESTIMATE_PX,
    gap: ROW_GAP_PX,
    getItemKey: index => items[index]?.id ?? index,
    getScrollElement: () => scroller,
    // A column that grows past VIRTUALIZE_AT is already scrolled; the default of 0 would send it to the top.
    initialOffset: () => scroller?.scrollTop ?? 0,
    // jsdom and the first frame have no measured rect yet; the real one takes over on observe.
    initialRect: { height: 800, width: 256 },
    // The browser's own offsetHeight: unlike a bounding rect it ignores the row's translateY.
    measureElement: element => (element as HTMLElement | null)?.offsetHeight ?? 0,
    overscan: OVERSCAN_ROWS,
    // The window, plus the rows in use: unmounting one would drop focus to the body, or end the drag's
    // own events while the pointer is still down.
    rangeExtractor: range => {
      const indexes = new Set<number>()

      for (let i = range.startIndex - range.overscan; i <= range.endIndex + range.overscan; i += 1) {
        if (i >= 0 && i < items.length) {
          indexes.add(i)
        }
      }

      for (const held of scroller?.querySelectorAll<HTMLElement>(HELD_CARD) ?? []) {
        const index = indexOf.get(held.dataset.kanbanCard ?? '')

        if (index !== undefined) {
          indexes.add(index)
        }
      }

      return [...indexes].sort((a, b) => a - b)
    }
  })

  // The layout effect below keeps the reader's place for every reason at once; the virtualizer's own
  // correction for a row that turned out taller would be added on top of it.
  virtualizer.shouldAdjustScrollPositionOnItemSizeChange = () => false

  const slots = virtualizer.getVirtualItems().flatMap(item => {
    const entry = items[item.index]

    return entry
      ? [
          {
            index: item.index,
            item: entry,
            measure: virtualizer.measureElement,
            style: { transform: `translateY(${item.start}px)` }
          }
        ]
      : []
  })

  // ---- keep the reader's place ----------------------------------------------

  const sizer = useRef<HTMLDivElement>(null)
  /** The rows around the viewport as last laid out. */
  const laidOut = useRef<Row[]>([])
  const [, showNewWindow] = useReducer((n: number) => n + 1, 0)

  // After every commit: the refs above have measured the rows it mounted, so these are the real positions.
  useLayoutEffect(() => {
    const totalSize = virtualizer.getTotalSize()

    const startOf = (id: string) => {
      const index = indexOf.get(id)

      return index === undefined ? undefined : virtualizer.measurementsCache[index]?.start
    }

    // Where the reader was. Not `scroller.scrollTop`: a list that got shorter has already pulled that back.
    const top = virtualizer.scrollOffset ?? 0
    const before = laidOut.current

    // At the very top nothing is held: a card that lands first belongs on screen, as in a plain list.
    const shift =
      scroller && top > 0
        ? readerShift(before, startOf, { end: top + scroller.clientHeight, start: top })
        : 0

    if (scroller && Math.abs(shift) >= 1) {
      // The area still has the height it was rendered with, which may be too short to scroll to the place.
      sizer.current!.style.height = `${totalSize}px`
      scroller.scrollTop = top + shift
      virtualizer.scrollOffset = scroller.scrollTop
      // The same rows at their new positions, then a render for the window around them, before the paint.
      laidOut.current = before.flatMap(({ end, id, start }) => {
        const now = startOf(id)

        return now === undefined ? [] : [{ end: now + end - start, id, start: now }]
      })
      showNewWindow()

      return
    }

    laidOut.current = virtualizer.getVirtualItems().map(({ end, key, start }) => ({ end, id: String(key), start }))
  })

  return { sizer, slots, totalSize: virtualizer.getTotalSize() }
}
