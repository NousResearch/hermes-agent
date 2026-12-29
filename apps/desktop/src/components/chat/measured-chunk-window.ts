import { defaultRangeExtractor, observeElementRect, useVirtualizer } from '@tanstack/react-virtual'
import { type RefObject, useLayoutEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

import type { LineChunk } from '@/components/chat/fixed-row-window'
import { registerFindVirtualSource } from '@/lib/find-virtual-source'

const LINE_PX = 20
// Only sizes chunks that have not been on screen yet; mounted ones are measured.
const ESTIMATED_COLUMNS = 90
const UNMEASURED_PANE = { height: 800, width: 600 }

interface MeasuredChunkWindowOptions<T> {
  /** The row at the top of the pane. Scrolled to on mount and written back on unmount, so a view
   *  that replaces this one (wrapping switched off) stays at the same line. */
  anchorRow?: RefObject<number>
  chunkRows: number
  chunks: Array<LineChunk<T>>
  /** Every row's text as it renders, for find-in-page. Omit to leave the scroller unregistered. */
  findRows?: readonly string[]
  overscan: number
  /** The attribute that carries a row's index in the DOM. */
  rowAttr: string
  rowText: (row: T) => string
}

/** How many lines a wrapped row is likely to take. */
export function estimateWrappedLines(text: string, columns = ESTIMATED_COLUMNS): number {
  return Math.max(1, Math.ceil(text.length / columns))
}

/** The variable-height sibling of `useFixedRowWindow`, for wrapped lines: whole chunks are windowed
 *  and measured once mounted. */
export function useMeasuredChunkWindow<T>({
  anchorRow,
  chunkRows,
  chunks,
  findRows,
  overscan,
  rowAttr,
  rowText
}: MeasuredChunkWindowOptions<T>) {
  const scrollerRef = useRef<HTMLDivElement | null>(null)
  const pendingAnchor = useRef<null | number>(null)
  // Find-in-page and the anchor need their row mounted before the scroll reaches it.
  const [revealed, setRevealed] = useState(0)

  const estimateSize = (index: number) =>
    chunks[index]!.lines.reduce((px, row) => px + estimateWrappedLines(rowText(row)) * LINE_PX, 0)

  const virtualizer = useVirtualizer<HTMLDivElement, HTMLDivElement>({
    count: chunks.length,
    estimateSize,
    getScrollElement: () => scrollerRef.current,
    initialRect: UNMEASURED_PANE,
    measureElement: element => element.offsetHeight || estimateSize(Number(element.dataset.index)),
    // A pane with no layout yet still renders its first rows.
    observeElementRect: (instance, onRect) =>
      observeElementRect(instance, rect => onRect(rect.height ? rect : UNMEASURED_PANE)),
    overscan,
    rangeExtractor: range =>
      [...new Set([...defaultRangeExtractor(range), Math.min(revealed, chunks.length - 1)])].sort((a, b) => a - b)
  })

  useLayoutEffect(() => {
    const node = scrollerRef.current

    if (!node || !anchorRow) {
      return
    }

    // The replaced view wrote the row while unmounting, after this one rendered: mount its chunk now,
    // before the paint, and let the next effect scroll to it.
    pendingAnchor.current = anchorRow.current
    setRevealed(Math.floor(anchorRow.current / chunkRows))

    return () => {
      const { top } = node.getBoundingClientRect()
      const first = [...node.querySelectorAll(`[${rowAttr}]`)].find(el => el.getBoundingClientRect().bottom > top + 1)

      if (first && pendingAnchor.current === null) {
        anchorRow.current = Number(first.getAttribute(rowAttr))
      }
    }
  }, [anchorRow, chunkRows, rowAttr])

  useLayoutEffect(() => {
    const node = scrollerRef.current
    const row = pendingAnchor.current === null ? null : node?.querySelector(`[${rowAttr}="${pendingAnchor.current}"]`)

    if (node && row) {
      pendingAnchor.current = null
      node.scrollTop += row.getBoundingClientRect().top - node.getBoundingClientRect().top
    }
  }, [revealed, rowAttr])

  useLayoutEffect(() => {
    const node = scrollerRef.current

    if (!node || !findRows) {
      return
    }

    return registerFindVirtualSource(node, {
      revealRow: row => {
        flushSync(() => setRevealed(Math.floor(row / chunkRows)))
        node.querySelector(`[${rowAttr}="${row}"]`)?.scrollIntoView?.({ block: 'nearest' })
      },
      rows: findRows
    })
  }, [chunkRows, findRows, rowAttr])

  // Values, not the virtualizer: it mutates in place, and the React Compiler would cache a caller's
  // `getVirtualItems()` on its unchanged identity.
  const items = virtualizer.getVirtualItems()

  return {
    items,
    measureRef: virtualizer.measureElement,
    paneWidth: virtualizer.scrollRect?.width || UNMEASURED_PANE.width,
    scrollerRef,
    totalPx: virtualizer.getTotalSize()
  }
}
