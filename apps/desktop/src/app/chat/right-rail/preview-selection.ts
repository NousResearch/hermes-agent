import { useEffect } from 'react'

import { dispatchPreviewSelection, type PreviewSelection } from '@/contrib/preview-selection'

// A drag fires `selectionchange` on every mouse move, so the raw event is the
// gesture in progress, not the selection the user meant. Deliver one per settled
// selection, and never the same one twice — a plugin that keys on the selection
// would otherwise record every intermediate state of the same drag.
const SETTLE_MS = 150

let mountedBodies = 0
let settleTimer: ReturnType<typeof setTimeout> | undefined
let stopObserver: (() => void) | undefined
let lastDelivered = ''

function elementOf(node: Node | null): Element | null {
  return node instanceof Element ? node : (node?.parentElement ?? null)
}

/** The source line (1-based) a node's text came from. Every read-view row that
 *  knows its line in the file carries `data-source-line` — the markdown pass
 *  stamps each block, the windowed source view each row, the diff each line. */
function sourceLineForNode(node: Node | null): null | number {
  const element = elementOf(node)
  const line = Number(element?.closest('[data-source-line]')?.getAttribute('data-source-line'))

  return Number.isInteger(line) && line > 0 ? line : null
}

/** The file-preview selection this window currently holds, or null when the
 *  selection is not inside a preview body that belongs to a file. */
export function previewSelectionFromFilePreview(): PreviewSelection | null {
  const selection = window.getSelection()

  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return null
  }

  const anchor = elementOf(selection.anchorNode)
  const body = anchor?.closest('[data-preview-file]')
  const file = body?.getAttribute('data-preview-file')

  if (!body || !file || !body.contains(selection.focusNode)) {
    return null
  }

  const start = sourceLineForNode(selection.anchorNode)
  const end = sourceLineForNode(selection.focusNode)

  if (start === null || end === null) {
    return null
  }

  const excerpt = selection.toString()

  if (!excerpt) {
    return null
  }

  return { excerpt, file, line_end: Math.max(start, end), line_start: Math.min(start, end) }
}

function installObserver(): () => void {
  const onSelectionChange = () => {
    if (settleTimer) {
      clearTimeout(settleTimer)
    }

    settleTimer = setTimeout(() => {
      settleTimer = undefined

      const selection = previewSelectionFromFilePreview()

      if (!selection) {
        return
      }

      const key = `${selection.file}:${selection.line_start}-${selection.line_end}:${selection.excerpt}`

      if (key === lastDelivered) {
        return
      }

      lastDelivered = key
      dispatchPreviewSelection(selection)
    }, SETTLE_MS)
  }

  document.addEventListener('selectionchange', onSelectionChange)

  return () => {
    if (settleTimer) {
      clearTimeout(settleTimer)
    }

    document.removeEventListener('selectionchange', onSelectionChange)
  }
}

/**
 * Makes a file-preview body a source of selections: it stamps the file the body
 * is showing, and while any file-preview body is mounted the document's
 * `selectionchange` is read and handed to `PREVIEW_SELECTION_AREA`.
 *
 * Nothing is stored here. Core only reports what the user selected in a file it
 * was already showing; what a plugin does with that is the plugin's business.
 */
export function usePreviewSelectionCapture(filePath?: string) {
  useEffect(() => {
    if (!filePath) {
      return undefined
    }

    if (mountedBodies++ === 0) {
      lastDelivered = ''
      stopObserver = installObserver()
    }

    return () => {
      if (--mountedBodies === 0) {
        stopObserver?.()
        stopObserver = undefined
      }
    }
  }, [filePath])

  return filePath ? { 'data-preview-file': filePath } : {}
}
