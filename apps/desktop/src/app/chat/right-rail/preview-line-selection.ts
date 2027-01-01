import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useEffect, useRef } from 'react'

import { requestComposerFocus, requestComposerInsertRefs } from '@/app/chat/composer/focus'
import { droppedFileInlineRef } from '@/app/chat/composer/inline-refs'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { registerSelectionSender } from '@/app/chat/composer/selection-chord'

import { activatePreviewChat } from './preview-chat-target'
import { previewSelectAllText } from './preview-select-all'

/** 1-based, both ends included. */
export interface LineSelection {
  end: number
  start: number
}

/** 0-based row and column. */
interface Point {
  col: number
  row: number
}

interface SelectionEnd {
  node: Node
  point: Point
}

interface SelectionEnds {
  anchor: SelectionEnd
  focus: SelectionEnd
}

/** The clicked line numbers, in the one file (`owner`, its view) they were clicked in. One for the whole
 *  window: a click in another file or newly selected text is newer, and Ctrl+L sends the newest. */
const $clickedLines = atom<{ lines: LineSelection; owner: object } | null>(null)

const linesClickedIn = (owner: object) => {
  const clicked = $clickedLines.get()

  return clicked?.owner === owner ? clicked.lines : null
}

/** The page's selection, unless it is in a message box: that is text to send with, not to send. */
function selectionOutsideComposer(): null | Selection {
  const selection = window.getSelection()
  const { anchorNode } = selection ?? {}
  const element = anchorNode instanceof Element ? anchorNode : anchorNode?.parentElement

  return element?.closest(`[data-slot="${RICH_INPUT_SLOT}"]`) ? null : selection
}

const ROWS = '[data-find-row-start]'

const rowStart = (cell: Element) => Number(cell.getAttribute('data-find-row-start'))

function pointInCell(cell: Element, node: Node, offset: number): Point {
  const before = document.createRange()
  before.setStart(cell, 0)
  before.setEnd(node, offset)
  const lines = before.toString().split('\n')

  return { col: lines.at(-1)!.length, row: rowStart(cell) + lines.length - 1 }
}

/** The text position of a selection end. An end between rows (a drag that stops beside the code, a
 *  triple-click) counts for the nearest row the selection covers. */
function pointAt(root: HTMLElement, node: Node, offset: number, opens: boolean, rows: readonly string[]): Point {
  const last: Point = { col: rows.at(-1)?.length ?? 0, row: rows.length - 1 }

  // Dragged out of the file: everything on that side is selected, rows that are not mounted included.
  if (!root.contains(node)) {
    return opens ? { col: 0, row: 0 } : last
  }

  const cell = (node instanceof Element ? node : node.parentElement)?.closest(ROWS)

  if (cell) {
    return pointInCell(cell, node, offset)
  }

  const end = document.createRange()
  end.setStart(node, offset)
  const cells = [...root.querySelectorAll(ROWS)]

  if (opens) {
    const next = cells.find(candidate => end.comparePoint(candidate, 0) > 0)

    return next ? { col: 0, row: rowStart(next) } : last
  }

  const previous = cells.findLast(candidate => end.comparePoint(candidate, 0) < 0)

  return previous ? pointInCell(previous, previous, previous.childNodes.length) : { col: 0, row: 0 }
}

/** Where the page's selection starts and ends in this file (one point for a bare caret), or null when
 *  it is somewhere else. `known` keeps an end whose row was unmounted by scrolling: the browser moves such an end to
 *  whatever is left on the page, which is another line. */
function readEnds(root: HTMLElement, rows: readonly string[], known: null | SelectionEnds): null | SelectionEnds {
  const selection = window.getSelection()
  const { anchorNode, focusNode } = selection ?? {}

  if (!selection || !anchorNode || !focusNode || !root.contains(anchorNode)) {
    return null
  }

  const range = selection.getRangeAt(0)
  const forward = range.startContainer === anchorNode && range.startOffset === selection.anchorOffset

  const unmounted = (end?: SelectionEnd) => (end && !end.node.isConnected ? end : null)

  const read = (node: Node, offset: number, opens: boolean): SelectionEnd => ({
    node,
    point: pointAt(root, node, offset, opens, rows)
  })

  return {
    // Extending never moves the anchor, so one that left the page is still where it was.
    anchor: unmounted(known?.anchor) ?? read(anchorNode, selection.anchorOffset, forward),
    // A new focus is in text; the browser parks an unmounted one on an element.
    focus:
      (focusNode instanceof Element ? unmounted(known?.focus) : null) ??
      read(focusNode, selection.focusOffset, !forward)
  }
}

function linesOf({ anchor, focus }: SelectionEnds, rows: readonly string[]): LineSelection | null {
  const [from, to] = [anchor.point, focus.point].sort((a, b) => a.row - b.row || a.col - b.col)

  if (from.row === to.row && from.col === to.col) {
    return null
  }

  // The break that ends a file is not a line of it.
  const total = rows.length > 1 && rows.at(-1) === '' ? rows.length - 1 : rows.length
  const start = Math.min(from.row + 1, total)

  return { end: Math.max(start, Math.min(to.col === 0 && to.row > from.row ? to.row : to.row + 1, total)), start }
}

/**
 * The lines of a read-only file that ⌘/Ctrl+L sends to the chat: the clicked line numbers or the
 * selected text, whichever is newer. Selecting text anywhere clears the clicked numbers, so the highlight
 * never names lines that would not be sent. `rootRef` goes on an element around the rows; `tabId` is the
 * preview tab they are in, whose chat gets the lines.
 */
export function useLineSelection(filePath: string | undefined, text: string, tabId: string) {
  const rootRef = useRef<HTMLDivElement>(null)
  useStore($clickedLines)

  useEffect(
    () => () => {
      if (linesClickedIn(rootRef)) {
        $clickedLines.set(null)
      }
    },
    []
  )

  useEffect(() => {
    const root = rootRef.current

    if (!filePath || !root) {
      return
    }

    const rows = text.split('\n')
    let ends: null | SelectionEnds = null

    const selectedLines = (): LineSelection | null => {
      ends = readEnds(root, rows, ends)

      if (!ends || window.getSelection()?.isCollapsed) {
        return null
      }

      return previewSelectAllText() === null
        ? linesOf(ends, rows)
        : { end: Math.max(1, rows.at(-1) === '' ? rows.length - 1 : rows.length), start: 1 }
    }

    // A plain press starts a new selection; with Shift it extends the one whose start may be unmounted.
    const onPointerDown = (event: PointerEvent) => {
      if (!event.shiftKey) {
        ends = null
      }
    }

    const onSelectionChange = () => {
      // Read on every change, so an end that scrolling unmounts later keeps its line.
      selectedLines()

      if (selectionOutsideComposer()?.isCollapsed === false) {
        $clickedLines.set(null)
      }
    }

    const unregister = registerSelectionSender(root, () => {
      const lines = selectedLines() ?? linesClickedIn(rootRef)

      if (!lines) {
        return null
      }

      return () => {
        const lineEnd = lines.end > lines.start ? lines.end : undefined
        const ref = droppedFileInlineRef({ line: lines.start, lineEnd, path: filePath }, activatePreviewChat(tabId))

        requestComposerInsertRefs(ref ? [ref] : [])
        requestComposerFocus('active')
      }
    })

    document.addEventListener('pointerdown', onPointerDown, { capture: true })
    document.addEventListener('selectionchange', onSelectionChange)

    return () => {
      unregister()
      document.removeEventListener('pointerdown', onPointerDown, { capture: true })
      document.removeEventListener('selectionchange', onSelectionChange)
    }
  }, [filePath, tabId, text])

  /** Clicked numbers are newer than any selected text, which goes, and this file takes the focus: a
   *  Shift-click leaves it in an editor whose own selection would still answer. */
  const clickLines = (lines: LineSelection | null) => {
    selectionOutsideComposer()?.removeAllRanges()
    rootRef.current?.querySelector<HTMLElement>('[data-preview-body]')?.focus({ preventScroll: true })
    $clickedLines.set(lines && { lines, owner: rootRef })
  }

  return { clickLines, rootRef, selection: linesClickedIn(rootRef) }
}
