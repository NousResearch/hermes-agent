import { type ReactNode, type RefObject, useLayoutEffect, useRef } from 'react'

import { editorPlaceIn, type LinePlace } from '@/components/chat/code-editor-place'
import { findVirtualSourceIn, type FoundVirtualSource } from '@/lib/find-virtual-source'

/** On every row of a read view that knows its line in the file: `data-source-line`. */
const ROWS = '[data-source-line]'

const lineOf = (row: HTMLElement) => Number(row.dataset.sourceLine)

/** Where the reader is in the file, carried between the read view and the editor. */
export interface ReadingPlace extends LinePlace {
  /** Taken from rendered Markdown, whose heights say nothing about the source: there `line` starts the
   *  block being read, and `top` only means something in that same view. */
  rendered: boolean
  /** The text this place was last shown on. A reload to other text starts at the top, as it always did. */
  text?: string
}

type PlaceRef = RefObject<null | ReadingPlace>

const topIn = (scroller: HTMLElement, row: HTMLElement) =>
  row.getBoundingClientRect().top - scroller.getBoundingClientRect().top

function readScroller(root: HTMLElement) {
  const virtual = findVirtualSourceIn(root)

  return { scroller: virtual?.element ?? root.querySelector<HTMLElement>('[data-preview-body]'), virtual }
}

/** The place on screen in the read view, or null at its very top. */
export function readingPlace(root: HTMLElement | null): null | ReadingPlace {
  const { scroller, virtual } = root ? readScroller(root) : {}

  if (!scroller || scroller.scrollTop <= 0) {
    return null
  }

  const rows = [...scroller.querySelectorAll<HTMLElement>(ROWS)]

  const row = virtual
    ? rows.find(el => topIn(scroller, el) + el.offsetHeight > 1)
    : rows.findLast(el => topIn(scroller, el) <= 1)

  return row ? { line: lineOf(row), rendered: !virtual, top: topIn(scroller, row) } : null
}

/** The same place for the editor. A rendered block opens with its first line at the top. */
export function editorStart({ current }: PlaceRef): LinePlace | null {
  return current && { line: current.line, top: current.rendered ? 0 : current.top }
}

/** Mounts the row of `line` in a windowed view. Removed lines in a diff push it further down than its number says. */
function revealLine({ element, source }: FoundVirtualSource, line: number): HTMLElement | undefined {
  const last = source.rows.length - 1
  let index = Math.min(line - 1, last)

  for (;;) {
    source.revealRow(index)
    const row = [...element.querySelectorAll<HTMLElement>(ROWS)].findLast(el => lineOf(el) <= line)

    if (!row || lineOf(row) === line || index === last) {
      return row
    }

    index = Math.min(index + line - lineOf(row), last)
  }
}

function showPlace(root: HTMLElement, { line, rendered, top }: ReadingPlace): void {
  const { scroller, virtual } = readScroller(root)

  if (!scroller) {
    return
  }

  const row = virtual
    ? revealLine(virtual, line)
    : [...scroller.querySelectorAll<HTMLElement>(ROWS)].findLast(el => lineOf(el) <= line)

  if (row) {
    scroller.scrollTop += topIn(scroller, row) - (rendered === !virtual ? top : 0)
  }
}

/** The editor's box. When it goes, the line at its top is where the read view continues. */
export function EditorPlaceBox({ children, place }: { children: ReactNode; place: PlaceRef }) {
  const ref = useRef<HTMLDivElement>(null)

  useLayoutEffect(() => {
    const host = ref.current

    return () => {
      const now = host && editorPlaceIn(host)
      const opened = place.current

      // Rendered blocks and source lines have different heights, so while the block that was being read
      // is still in sight, its old spot is the better answer.
      if (now && !(opened?.rendered && now.shows(opened.line))) {
        place.current = { line: now.line, rendered: false, top: now.top }
      }
    }
  }, [place])

  return (
    <div className="min-h-0 flex-1 overflow-hidden" ref={ref}>
      {children}
    </div>
  )
}

/** Mounts with each read view (give it the view's mode as `key`) and scrolls it to the place the editor left. */
export function RestoreReadingPlace({
  place,
  root,
  text
}: {
  place: PlaceRef
  root: RefObject<HTMLElement | null>
  text: string
}) {
  useLayoutEffect(() => {
    const target = place.current

    if (!target) {
      return
    }

    if ((target.text ?? text) !== text) {
      place.current = null

      return
    }

    target.text = text
    // Still before the paint, but after this commit: revealing a row renders synchronously.
    queueMicrotask(() => root.current && showPlace(root.current, target))
    // Only as the view mounts: later the reader is the one who scrolls.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return null
}
