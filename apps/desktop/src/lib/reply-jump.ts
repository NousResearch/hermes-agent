import { scrollForReader } from '@/components/assistant-ui/thread/use-thread-resize-pin'
import { prefersReducedMotion } from '@/hooks/use-media-query'
import type { ReplyTarget } from '@/store/reply-target'

const HIGHLIGHT_ATTR = 'data-reply-highlight'
const THREAD_CONTENT_SELECTOR = '[data-slot="aui_thread-content"]'
const HIGHLIGHT_MS = 1600
let highlightTimer: number | undefined
let highlightedElement: HTMLElement | null = null

function targetElement(
  target: Pick<ReplyTarget, 'messageId' | 'rowId'>,
  container?: Element | null
): HTMLElement | null {
  // A split layout mounts several transcripts; resolve inside the one the
  // clicked header lives in. An element outside any thread container (or no
  // container at all) falls back to the document-wide lookup.
  const root: Document | Element = container?.matches(THREAD_CONTENT_SELECTOR)
    ? container
    : (container?.closest(THREAD_CONTENT_SELECTOR) ?? document)
  const byRow =
    target.rowId !== undefined
      ? root.querySelector<HTMLElement>(`[data-reply-row-id="${target.rowId}"]`)
      : null

  if (byRow) {
    return byRow
  }

  // The original may have been compacted away or not be mounted on this window's
  // page — a missing anchor is a no-op, never an error.
  const escaped = typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(target.messageId) : target.messageId

  return root.querySelector<HTMLElement>(`[data-message-id="${escaped}"]`)
}

/** Scroll the replied-to message into view and pulse it. False when it is not
 *  currently rendered (a compacted/history-only original). `container` is the
 *  clicked quote header (or its transcript): split panes pass it so the query
 *  never jumps to the same id in a sibling pane. `block` is where it lands. */
export function jumpToReplyTarget(
  target: Pick<ReplyTarget, 'messageId' | 'rowId'>,
  container?: Element | null,
  block: ScrollLogicalPosition = 'center'
): boolean {
  const element = targetElement(target, container)

  if (!element) {
    return false
  }

  // One pulse at a time: a previous target keeps its attribute and timer
  // cleared before the new one takes over.
  if (highlightedElement && highlightedElement !== element) {
    highlightedElement.removeAttribute(HIGHLIGHT_ATTR)
  }

  window.clearTimeout(highlightTimer)

  // A chat parked at the end would read this scroll as layout and pull back (#175897).
  const smooth = !prefersReducedMotion()
  scrollForReader(
    element,
    () => element.scrollIntoView?.({ behavior: smooth ? 'smooth' : 'auto', block }),
    smooth ? 'any' : 'up'
  )
  element.removeAttribute(HIGHLIGHT_ATTR)
  // Restart the CSS animation when the same node is jumped to twice.
  void element.offsetWidth
  element.setAttribute(HIGHLIGHT_ATTR, '')
  highlightedElement = element
  highlightTimer = window.setTimeout(() => {
    if (highlightedElement === element) {
      highlightedElement = null
    }

    element.removeAttribute(HIGHLIGHT_ATTR)
  }, HIGHLIGHT_MS)

  return true
}
