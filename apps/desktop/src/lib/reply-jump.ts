import { prefersReducedMotion } from '@/hooks/use-media-query'
import type { ReplyTarget } from '@/store/reply-target'

const HIGHLIGHT_ATTR = 'data-reply-highlight'
const HIGHLIGHT_MS = 1600
let highlightTimer: number | undefined

function targetElement(target: Pick<ReplyTarget, 'messageId' | 'rowId'>): HTMLElement | null {
  const byRow =
    target.rowId !== undefined
      ? document.querySelector<HTMLElement>(`[data-reply-row-id="${target.rowId}"]`)
      : null

  if (byRow) {
    return byRow
  }

  // The original may have been compacted away or not be mounted on this window's
  // page — a missing anchor is a no-op, never an error.
  const escaped = typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(target.messageId) : target.messageId

  return document.querySelector<HTMLElement>(`[data-message-id="${escaped}"]`)
}

/** Scroll the replied-to message into view and pulse it. False when it is not
 *  currently rendered (a compacted/history-only original). */
export function jumpToReplyTarget(target: Pick<ReplyTarget, 'messageId' | 'rowId'>): boolean {
  const element = targetElement(target)

  if (!element) {
    return false
  }

  element.scrollIntoView?.({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'center' })
  element.removeAttribute(HIGHLIGHT_ATTR)
  // Restart the CSS animation when the same node is jumped to twice.
  void element.offsetWidth
  element.setAttribute(HIGHLIGHT_ATTR, '')
  window.clearTimeout(highlightTimer)
  highlightTimer = window.setTimeout(() => element.removeAttribute(HIGHLIGHT_ATTR), HIGHLIGHT_MS)

  return true
}
