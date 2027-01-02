import {
  elementScroll,
  measureElement,
  observeElementOffset,
  observeElementRect,
  type Rect,
  useVirtualizer,
  type Virtualizer
} from '@tanstack/react-virtual'
import { createContext, type ReactNode, useContext, useLayoutEffect, useRef, useState } from 'react'

/** Lists up to this many rows render every row; longer ones mount only what the sidebar shows. */
export const WINDOW_ROWS_AT = 60

const OVERSCAN_ROWS = 12

/** The sidebar's request to bring a chat into view (resuming a pinned chat): a windowed list holding
 *  it scrolls it into its window, where the reveal's own DOM lookup can find it. Each request object
 *  is acted on once, so a repeat of the same chat is a new request and a remounted list ignores an old one. */
export const RevealRowContext = createContext<{ key: string } | null>(null)
const revealsHandled = new WeakSet<object>()
const ROW_ESTIMATE_PX = 40

export function scrollParent(node: HTMLElement | null): HTMLElement | null {
  for (let el = node?.parentElement ?? null; el; el = el.parentElement) {
    const { overflowY } = getComputedStyle(el)

    if (overflowY === 'auto' || overflowY === 'scroll') {
      return el
    }
  }

  return null
}

/**
 * Rows of a long list mounted only near the viewport of the scroller they sit in (the sidebar's
 * own, shared with every other section), in normal flow: padding stands in for the rows above
 * and below, so row styles, hover, drag transforms and the parent's gap behave as before.
 */
export function WindowedRows({
  keys,
  renderRow
}: {
  keys: readonly string[]
  renderRow: (index: number) => ReactNode
}) {
  const listRef = useRef<HTMLDivElement>(null)
  const count = keys.length
  const getKey = useStableKeyGetter(keys)
  const reveal = useContext(RevealRowContext)
  const [scroller, setScroller] = useState<HTMLElement | null>(null)
  const [scrollMargin, setScrollMargin] = useState(0)
  const [gap, setGap] = useState(0)

  // Where this list starts inside its scroller: anything above it (other agents, projects opening,
  // closing or moving) moves it, so re-read it when a section resizes or the scroller's DOM changes.
  useLayoutEffect(() => {
    const list = listRef.current
    const parent = scroller ?? scrollParent(list)

    if (!list || !parent) {
      return
    }

    const sync = () => {
      const offset = list.getBoundingClientRect().top - parent.getBoundingClientRect().top + parent.scrollTop
      setScrollMargin(current => (Math.abs(current - offset) > 0.5 ? offset : current))
      setGap(parseFloat(getComputedStyle(list).rowGap) || 0)
    }
    sync()

    if (parent !== scroller) {
      setScroller(parent)

      return
    }

    // Sections are the scroller's children: watch each one's size. A section added, removed or
    // reordered (an open project moving above this list) resizes nothing, so watch the DOM too,
    // except this list's own rows mounting as it scrolls.
    const sizes = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(sync)

    const watch = () => {
      sizes?.disconnect()
      // A density change can resize the list without resizing its enclosing section.
      sizes?.observe(list)

      for (const child of parent.children) {
        sizes?.observe(child)
      }
    }

    // Rows mounting inside any windowed list move nothing outside it; a section they resize is
    // caught by the size watch.
    const moves = new MutationObserver(records => {
      if (records.every(insideWindowedRows)) {
        return
      }

      watch()
      sync()
    })

    watch()
    moves.observe(parent, { childList: true, subtree: true })

    return () => {
      moves.disconnect()
      sizes?.disconnect()
    }
  }, [scroller])

  const virtualizer = useVirtualizer({
    count,
    estimateSize: () => ROW_ESTIMATE_PX,
    gap,
    getItemKey: getKey,
    getScrollElement: () => scroller,
    // jsdom and the first paint have no scroller yet; the real rect takes over on first observe.
    initialRect: { height: 800, width: 300 },
    measureElement: measureVisibleRow,
    observeElementRect: observeVisibleRect,
    observeElementOffset: observeScrollTop,
    overscan: OVERSCAN_ROWS,
    scrollMargin,
    scrollToFn: scrollToIfMoved
  })

  // Asked to reveal one of this list's chats that is not mounted: scroll it into the window.
  useLayoutEffect(() => {
    const index = reveal && scroller && !revealsHandled.has(reveal) ? keys.indexOf(reveal.key) : -1

    if (index < 0) {
      return
    }

    revealsHandled.add(reveal!)

    if (!listRef.current?.querySelector(`[data-index="${index}"]`)) {
      virtualizer.scrollToIndex(index, { align: 'center' })
    }
    // Only a new reveal request (or this list finding its scroller) asks again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reveal, scroller])

  const items = virtualizer.getVirtualItems()
  const first = items[0]
  const last = items[items.length - 1]
  const paddingTop = first ? first.start - scrollMargin : 0
  const paddingBottom = last ? Math.max(0, virtualizer.getTotalSize() - (last.end - scrollMargin)) : 0

  return (
    <div
      data-clipped-end={last && last.index < count - 1 ? '' : undefined}
      data-clipped-start={first && first.index > 0 ? '' : undefined}
      data-slot="windowed-rows"
      ref={listRef}
      // The virtualizer owns scroll position for its rows. Left to the browser, scroll anchoring
      // shifts scrollTop when the window swaps rows for padding, the virtualizer re-windows to
      // that offset, and near the end of a list the two re-trigger each other every frame.
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 'inherit',
        overflowAnchor: 'none',
        paddingBottom,
        paddingTop
      }}
    >
      {items.map(item => (
        <div data-index={item.index} key={item.key} ref={virtualizer.measureElement}>
          {renderRow(item.index)}
        </div>
      ))}
    </div>
  )
}

function insideWindowedRows(record: MutationRecord) {
  const target = record.target instanceof Element ? record.target : record.target.parentElement

  return Boolean(target?.closest('[data-slot="windowed-rows"]'))
}

// Keep the last row heights while the sidebar is display:none so the list returns at the same offset.
function measureVisibleRow<T extends Element>(
  element: Element,
  entry: ResizeObserverEntry | undefined,
  instance: Virtualizer<T, Element>
) {
  const height = measureElement(element, entry, instance)

  if (height !== 0 || element.getClientRects().length > 0) {
    return height
  }

  const index = instance.indexFromElement(element)

  return instance.itemSizeCache.get(instance.options.getItemKey(index)) ?? instance.options.estimateSize(index)
}

// Dropping all rows when the sidebar hides leaves the content-sized viewport stuck at zero height.
function observeVisibleRect<T extends Element>(instance: Virtualizer<T, Element>, cb: (rect: Rect) => void) {
  return observeElementRect(instance, rect => {
    if (rect.width === 0 || rect.height === 0) {
      return
    }

    cb(rect)
  })
}

// Seed the offset on attach so crossing WINDOW_ROWS_AT keeps the shared scroller's position.
function observeScrollTop<T extends Element>(
  instance: Virtualizer<T, Element>,
  cb: (offset: number, isScrolling: boolean) => void
) {
  const scroller = instance.scrollElement

  if (!scroller) {
    return
  }

  cb(scroller.scrollTop, false)

  return observeElementOffset(instance, (offset, isScrolling) => {
    // The scroll-end timer reads 0 when the sidebar hides right after a scroll: keep the last offset.
    const hidden = offset === 0 && scroller.getClientRects().length === 0

    cb(hidden ? (instance.scrollOffset ?? 0) : offset, isScrolling)
  })
}

// Skip no-op scrollTo writes so attaching a windowed list never interrupts active scrolling.
function scrollToIfMoved<T extends Element>(
  offset: number,
  options: Parameters<typeof elementScroll<T>>[1],
  instance: Virtualizer<T, Element>
) {
  const el = instance.scrollElement
  const target = offset + (options.adjustments ?? 0)

  if (el && Math.abs(el.scrollTop - target) < 0.5) {
    return
  }

  elementScroll(offset, options, instance)
}

/** One key getter per distinct key order: the virtualizer rebuilds every row's measurement when
 *  its getter changes, and the list re-renders (status dots, the minute clock) far more often than
 *  its chats change. */
function useStableKeyGetter(keys: readonly string[]) {
  const latest = useRef<{ getter: (index: number) => string; keys: readonly string[] } | null>(null)
  const prev = latest.current

  if (!prev || prev.keys.length !== keys.length || prev.keys.some((key, index) => key !== keys[index])) {
    latest.current = { getter: index => keys[index], keys }
  }

  return latest.current!.getter
}
