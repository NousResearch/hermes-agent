import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from '@/components/assistant-ui/thread/timeline-data'
import { jumpToReplyTarget } from '@/lib/reply-jump'
import { $selectedStoredSessionId } from '@/store/session'

import type { ItemSource } from './item-source'

const GIVE_UP_MS = 20_000
const RETRY_MS = 250
/** A chat that just opened restores its own scroll position; the jump has held once it outlasts that. */
const SETTLE_MS = 700
const EDGE_PX = 32

const pause = (ms: number) => new Promise<void>(resolve => window.setTimeout(resolve, ms))

/** The on-screen transcript of exactly this chat, once it has painted a message. */
function openTranscript(sessionId: string): HTMLElement | null {
  for (const surface of document.querySelectorAll<HTMLElement>('[data-chat-surface]')) {
    const anchor = surface.dataset.sessionAnchor
    const shows =
      anchor === `session-tile:${sessionId}` || (anchor === 'workspace' && $selectedStoredSessionId.get() === sessionId)
    const viewport = shows ? surface.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]') : null

    if (viewport?.getClientRects().length && viewport.querySelector('[data-message-id]')) {
      return viewport
    }
  }

  return null
}

/** Ask the transcript for the request's row, as its timeline does: it loads the page around it. */
const reveal = (viewport: HTMLElement, rowId: number, signal: AbortSignal) =>
  new Promise<false | string>(resolve => {
    signal.addEventListener('abort', () => resolve(false), { once: true })
    viewport.dispatchEvent(
      new CustomEvent<TimelineRevealRequest>(TIMELINE_REVEAL_EVENT, {
        detail: { complete: resolve, id: `history:${rowId}`, rowId, signal }
      })
    )
  })

function inView(viewport: HTMLElement, element: Element | null): boolean {
  if (!element) {
    return false
  }

  const frame = viewport.getBoundingClientRect()
  const box = element.getBoundingClientRect()

  return box.bottom > frame.top && box.top < frame.bottom
}

/** Center the reply and highlight it. One too tall for that starts right under its request, which
 *  stays pinned over the top of the transcript. */
function showReply(viewport: HTMLElement, target: HTMLElement, request: HTMLElement | null): void {
  const covered = (request && request !== target ? request.offsetHeight : 0) + EDGE_PX
  const tall = target.offsetHeight > viewport.clientHeight - 2 * covered

  target.style.scrollMarginTop = tall ? `${covered}px` : ''
  jumpToReplyTarget(
    { messageId: target.dataset.messageId ?? '', rowId: undefined },
    target.closest('[data-slot="aui_thread-content"]'),
    tall ? 'start' : 'center'
  )
}

/** After the item's chat was opened: bring the reply that delivered it into view and highlight it,
 *  or the request when that reply is folded elsewhere. False when the chat never showed either. The
 *  user scrolling, clicking or typing meanwhile keeps the screen where they put it. */
export async function jumpToItemSource(sessionId: string, source: ItemSource): Promise<boolean> {
  const requestRow = source.request?.rowId
  const replyRow = source.reply?.rowId
  const controller = new AbortController()
  const { signal } = controller
  const stop = () => controller.abort()
  const deadline = Date.now() + GIVE_UP_MS
  const gestures = ['wheel', 'pointerdown', 'keydown'] as const

  gestures.forEach(name => window.addEventListener(name, stop, { capture: true, passive: true }))

  try {
    while (!signal.aborted && Date.now() < deadline) {
      const viewport = openTranscript(sessionId)
      const revealed = viewport && requestRow !== undefined ? await reveal(viewport, requestRow, signal) : false

      if (viewport && !signal.aborted) {
        const request = revealed
          ? viewport.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(revealed)}"]`)
          : null
        const find = () =>
          (replyRow !== undefined && viewport.querySelector<HTMLElement>(`[data-reply-row-id="${replyRow}"]`)) ||
          request
        const target = find()

        if (target) {
          showReply(viewport, target, request)
          await pause(SETTLE_MS)

          if (signal.aborted || inView(viewport, find())) {
            return true
          }
        }
      }

      await pause(RETRY_MS)
    }

    return signal.aborted
  } finally {
    gestures.forEach(name => window.removeEventListener(name, stop, { capture: true }))
  }
}
