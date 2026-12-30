import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from '@/components/assistant-ui/thread/timeline-data'
import { queryAllVisible } from '@/components/pane-shell/pane-visibility'
import { jumpToReplyTarget } from '@/lib/reply-jump'
import { $selectedStoredSessionId, $sessions, idsShareLineage } from '@/store/session'

import type { ItemSource } from './item-source'

const GIVE_UP_MS = 20_000
const RETRY_MS = 250
/** How long one dispatch waits for a transcript to take it. A transcript whose reveal listener is
 *  mounted takes it at once, so an unanswered dispatch means nobody is listening yet: retry. */
const TAKE_MS = 500
/** A chat that just opened restores its own scroll position; the jump has held once it outlasts that. */
const SETTLE_MS = 700
const EDGE_PX = 32

const pause = (ms: number) => new Promise<void>(resolve => window.setTimeout(resolve, ms))

/** The on-screen transcript of this chat, once it has painted a message. */
function openTranscript(sessionId: string): HTMLElement | null {
  // Compression rotates a conversation's tip: the item's chat may now be stored under any of its ids.
  const rows = $sessions.get()
  const selected = $selectedStoredSessionId.get()
  const tilePrefix = 'session-tile:'

  // Only visible surfaces count: an inactive keep-alive tab stays mounted with the same layout box
  // (see pane-visibility.ts), so its rect cannot tell it apart from the transcript being read.
  for (const surface of queryAllVisible<HTMLElement>('[data-chat-surface]')) {
    const anchor = surface.dataset.sessionAnchor
    const tileId = anchor?.startsWith(tilePrefix) ? anchor.slice(tilePrefix.length) : null
    const shows =
      anchor === 'workspace'
        ? selected !== null && idsShareLineage(selected, sessionId, rows)
        : tileId !== null && idsShareLineage(tileId, sessionId, rows)
    const viewport = shows ? surface.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]') : null

    if (viewport?.getClientRects().length && viewport.querySelector('[data-message-id]')) {
      return viewport
    }
  }

  return null
}

/** Ask the transcript for the request's row, as its timeline does: it loads the page around it.
 *  Resolves false for an attempt the transcript did not take (its listener is not mounted yet), so
 *  the caller can retry rather than wait out the whole jump. */
const reveal = (viewport: HTMLElement, rowId: number, signal: AbortSignal): Promise<false | string> => {
  const { promise, resolve } = Promise.withResolvers<false | string>()
  let settled = false
  let taken = false

  const finish = (result: false | string) => {
    if (settled) {
      return
    }

    settled = true
    window.clearTimeout(untaken)
    signal.removeEventListener('abort', cancel)
    resolve(result)
  }
  const cancel = () => finish(false)
  const untaken = window.setTimeout(() => {
    if (!taken) {
      finish(false)
    }
  }, TAKE_MS)

  if (signal.aborted) {
    finish(false)

    return promise
  }

  signal.addEventListener('abort', cancel, { once: true })
  viewport.dispatchEvent(
    new CustomEvent<TimelineRevealRequest>(TIMELINE_REVEAL_EVENT, {
      detail: {
        accept: () => {
          taken = true
          window.clearTimeout(untaken)
        },
        complete: finish,
        id: `history:${rowId}`,
        rowId,
        signal
      }
    })
  )

  return promise
}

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
  let interrupted = false
  const stop = () => {
    interrupted = true
    controller.abort()
  }
  // The deadline aborts in place too: nothing the jump awaits may outlive it, and the gesture
  // listeners must come off whether the transcript ever answered or not.
  const expiry = window.setTimeout(() => controller.abort(), GIVE_UP_MS)
  const gestures = ['wheel', 'pointerdown', 'keydown'] as const

  gestures.forEach(name => window.addEventListener(name, stop, { capture: true, passive: true }))

  try {
    while (!signal.aborted) {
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

    // A gesture is the user taking over; the deadline is a jump that failed and must say so.
    return interrupted
  } finally {
    window.clearTimeout(expiry)
    gestures.forEach(name => window.removeEventListener(name, stop, { capture: true }))
  }
}
