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

// A row counts as settled after this many frames without a correction.
const STEADY_FRAMES = 3
const MAX_HOLD_FRAMES = 60

/** A row kept in place while the chunks around it are measured. */
interface HeldRow {
  frames: number
  /** Distance from the pane's top; `null` only keeps the row in view. */
  offset: null | number
  row: number
  steady: number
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
  const held = useRef<HeldRow | null>(null)
  const holdFrame = useRef(0)
  // The top row as last scrolled to: by the time a new width is known, the rows have already reflowed.
  const lastTop = useRef<null | { offset: number; row: number }>(null)
  const sizedFor = useRef<null | { chunks: unknown; paneWidth: number }>(null)
  // A held row needs its chunk mounted before the scroll reaches it.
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

  const paneWidth = virtualizer.scrollRect?.width || UNMEASURED_PANE.width

  /** Scroll the held row back to its place. True when it had moved. */
  const alignHeldRow = () => {
    const node = scrollerRef.current
    const target = held.current
    const row = target && node?.querySelector(`[${rowAttr}="${target.row}"]`)

    if (!node || !target || !row) {
      return false
    }

    const before = node.scrollTop
    const pane = node.getBoundingClientRect()

    if (target.offset === null) {
      const match = row.querySelector('mark[data-find-active]') ?? row
      const { bottom, top } = match.getBoundingClientRect()

      if (top < pane.top || bottom > pane.bottom) {
        match.scrollIntoView?.({ block: 'nearest' })
      }
    } else {
      node.scrollTop += row.getBoundingClientRect().top - pane.top - target.offset
    }

    return Math.abs(node.scrollTop - before) > 1
  }

  // Chunks start at an estimated height and move the rows below them once measured, so one scroll is
  // not enough: keep the row in place until it stops moving.
  const holdRow = (row: number, offset: null | number) => {
    held.current = { frames: 0, offset, row, steady: 0 }
    setRevealed(Math.floor(row / chunkRows))
    cancelAnimationFrame(holdFrame.current)

    const step = () => {
      const target = held.current

      if (!target) {
        return
      }

      target.steady = alignHeldRow() ? 0 : target.steady + 1
      target.frames += 1

      if (target.steady >= STEADY_FRAMES || target.frames >= MAX_HOLD_FRAMES) {
        held.current = null
      } else {
        holdFrame.current = requestAnimationFrame(step)
      }
    }

    holdFrame.current = requestAnimationFrame(step)
  }

  const topRow = (node: HTMLElement) => {
    const { top } = node.getBoundingClientRect()
    const row = [...node.querySelectorAll(`[${rowAttr}]`)].find(el => el.getBoundingClientRect().bottom > top + 1)

    return row ? { offset: row.getBoundingClientRect().top - top, row: Number(row.getAttribute(rowAttr)) } : null
  }

  const holdRowRef = useRef(holdRow)
  const topRowRef = useRef(topRow)

  useLayoutEffect(() => {
    holdRowRef.current = holdRow
    topRowRef.current = topRow
  })

  useLayoutEffect(() => {
    const node = scrollerRef.current

    if (!node) {
      return
    }

    // The user's own scroll wins over a row still being held.
    const release = () => {
      held.current = null
    }

    const noteTop = () => {
      lastTop.current = topRowRef.current(node)
    }

    node.addEventListener('scroll', noteTop, { passive: true })

    const events = ['wheel', 'pointerdown', 'keydown'] as const

    events.forEach(event => node.addEventListener(event, release, { passive: true }))

    return () => {
      node.removeEventListener('scroll', noteTop)
      events.forEach(event => node.removeEventListener(event, release))
      cancelAnimationFrame(holdFrame.current)
    }
  }, [])

  useLayoutEffect(() => {
    const node = scrollerRef.current

    if (!node || !anchorRow) {
      return
    }

    // The replaced view wrote the row while unmounting, after this one rendered.
    if (anchorRow.current > 0) {
      holdRowRef.current(anchorRow.current, 0)
    }

    return () => {
      const row = held.current?.row ?? topRowRef.current(node)?.row

      if (row !== undefined) {
        anchorRow.current = row
      }
    }
  }, [anchorRow])

  // Heights are cached by position, so other rows or another width make them wrong.
  useLayoutEffect(() => {
    const node = scrollerRef.current
    const known = sizedFor.current
    sizedFor.current = { chunks, paneWidth }

    if (!node || !known || (known.chunks === chunks && known.paneWidth === paneWidth)) {
      return
    }

    const top = node.scrollTop > 0 && !held.current ? lastTop.current : null

    virtualizer.measure()
    // `resizeItem` compares with the last computed sizes: compute them without the old heights first.
    virtualizer.getTotalSize()
    node.querySelectorAll<HTMLElement>('[data-index]').forEach(element => {
      if (element.offsetHeight) {
        virtualizer.resizeItem(Number(element.dataset.index), element.offsetHeight)
      }
    })

    if (top) {
      holdRowRef.current(top.row, top.offset)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- runs when the rows or the width change
  }, [chunks, paneWidth])

  // Every render while a row is held, so a new measurement is corrected before it is painted.
  useLayoutEffect(() => void alignHeldRow())

  useLayoutEffect(() => {
    const node = scrollerRef.current

    if (!node || !findRows) {
      return
    }

    return registerFindVirtualSource(node, {
      revealRow: row => {
        flushSync(() => holdRowRef.current(row, null))
        node.querySelector(`[${rowAttr}="${row}"]`)?.scrollIntoView?.({ block: 'nearest' })
      },
      rows: findRows
    })
  }, [findRows, rowAttr])

  // Values, not the virtualizer: it mutates in place, and the React Compiler would cache a caller's
  // `getVirtualItems()` on its unchanged identity.
  const items = virtualizer.getVirtualItems()

  return {
    items,
    measureRef: virtualizer.measureElement,
    paneWidth,
    scrollerRef,
    totalPx: virtualizer.getTotalSize()
  }
}
