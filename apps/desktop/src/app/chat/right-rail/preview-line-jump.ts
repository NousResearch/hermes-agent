import { EditorView } from '@codemirror/view'
import type { LineRange } from '@hermes/shared'
import { useEffect, useRef } from 'react'

import { findVirtualSourceIn } from '@/lib/find-virtual-source'
import { finishPreviewLine, usePreviewLine } from '@/store/preview-line'

/** Frames the line must stay put before the view counts as settled: rows are measured, and the pane
 *  may still be sliding open. */
const STEADY_FRAMES = 10
const MAX_FRAMES = 120
const READER_INPUT = ['keydown', 'pointerdown', 'wheel'] as const

/** `range` within the lines `text` has: past the end is the last line. */
export function clampLines({ end, start }: LineRange, text: string): LineRange {
  const rows = text.split('\n')
  const last = Math.max(1, rows.at(-1) === '' ? rows.length - 1 : rows.length)

  return { end: Math.min(end, last), start: Math.min(start, last) }
}

/** Put `line` a third of the way down `scroller`. Returns whether that moved anything. */
function scrollToLine(scroller: HTMLElement, line: number): boolean {
  const cell = () => scroller.querySelector(`[data-source-line="${line}"]`)

  if (!cell()) {
    findVirtualSourceIn(scroller)?.source.revealRow(line - 1)
  }

  const box = scroller.getBoundingClientRect()
  const top = cell()?.getBoundingClientRect().top

  if (top === undefined) {
    return true
  }

  // Rects are on-screen pixels; under interface zoom, scroll offsets are not.
  const scale = box.height / scroller.offsetHeight || 1
  const before = scroller.scrollTop
  scroller.scrollTop = before + (top - box.top) / scale - scroller.clientHeight / 3

  return Math.abs(scroller.scrollTop - before) > 1
}

/** Keep `line` in place while rows are measured and the pane is laid out, until the reader moves. */
function holdAtLine(scroller: HTMLElement, line: number, onReaderMoved: () => void): () => void {
  let frame = 0
  let frames = 0
  let steady = 0
  let placedAt = 0

  const place = () => {
    steady = scrollToLine(scroller, line) ? 0 : steady + 1
    placedAt = scroller.scrollTop
    frame = steady < STEADY_FRAMES && ++frames < MAX_FRAMES ? requestAnimationFrame(place) : 0
  }

  const hold = () => {
    frames = 0
    steady = 0
    frame ||= requestAnimationFrame(place)
  }

  const onScroll = () => {
    if (!frame && Math.abs(scroller.scrollTop - placedAt) > 1) {
      onReaderMoved()
    }
  }

  const resized = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(hold)

  hold()
  resized?.observe(scroller)
  scroller.addEventListener('scroll', onScroll)
  READER_INPUT.forEach(type => scroller.addEventListener(type, onReaderMoved, { passive: true }))

  return () => {
    cancelAnimationFrame(frame)
    resized?.disconnect()
    scroller.removeEventListener('scroll', onScroll)
    READER_INPUT.forEach(type => scroller.removeEventListener(type, onReaderMoved))
  }
}

/** Shows the line a link asked this tab for, selected as if picked in the gutter. Attach the returned
 *  ref to an element holding the source view's scroller. A reload replaces the view: while the reader
 *  has not moved it lands on the line again, afterwards the request is over. */
export function useSourceLineJump(tabId: string | undefined, text: string, select: (range: LineRange) => void) {
  const rootRef = useRef<HTMLDivElement>(null)
  const request = usePreviewLine(tabId)

  useEffect(() => {
    const scroller = rootRef.current && findVirtualSourceIn(rootRef.current)?.element

    if (!tabId || !request || request.done || !scroller) {
      return
    }

    const range = clampLines(request, text)
    select(range)

    return holdAtLine(scroller, range.start, () => finishPreviewLine(tabId, request.seq))
  }, [request, select, tabId, text])

  return rootRef
}

/** The file view's side of a line link: it shows the source (`atLine`), whatever view was picked before,
 *  and an open editor keeps its text and moves its cursor there. Attach the ref around the editor. */
export function usePreviewLineView(tabId: string, editing: boolean, clearPickedView: () => void) {
  const editorRef = useRef<HTMLDivElement>(null)
  const clearRef = useRef(clearPickedView)
  clearRef.current = clearPickedView
  const request = usePreviewLine(tabId)
  const seq = request?.seq

  useEffect(() => {
    if (seq) {
      clearRef.current()
    }
  }, [seq])

  useEffect(() => {
    const content = editorRef.current?.querySelector<HTMLElement>('.cm-content')
    const editor = editing && content ? EditorView.findFromDOM(content) : null

    if (!editor || !request || request.done) {
      return
    }

    const { doc } = editor.state
    const at = doc.line(clampLines(request, doc.toString()).start).from

    editor.dispatch({
      effects: EditorView.scrollIntoView(at, { y: 'start', yMargin: editor.scrollDOM.clientHeight / 3 }),
      selection: { anchor: at }
    })
    editor.focus()
    finishPreviewLine(tabId, request.seq)
  }, [editing, request, tabId])

  return { atLine: Boolean(request), editorRef }
}
