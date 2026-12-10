import './message-reveal.css'

import { useStore } from '@nanostores/react'
import { type RefObject, useEffect } from 'react'

import { requestComposerFocus } from '@/app/chat/composer/focus'
import { useSessionView } from '@/app/chat/session-view'
import { translateNow } from '@/i18n'
import { $messageReveal, takeMessageReveal } from '@/store/message-reveal'
import { notify } from '@/store/notifications'

import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from './timeline-data'

/** How long a revealed message keeps its highlight. */
export const REVEAL_HIGHLIGHT_MS = 2400
const REVEAL_TIMEOUT_MS = 15000

function scrollToNode(viewport: HTMLElement, node: HTMLElement): void {
  const turn = node.closest<HTMLElement>('[data-slot="aui_turn-pair"]') ?? node
  const offset = turn.getBoundingClientRect().top - viewport.getBoundingClientRect().top
  viewport.scrollTop = Math.max(0, viewport.scrollTop + offset - viewport.clientHeight / 3)
}

function highlight(node: HTMLElement): void {
  node.setAttribute('data-revealed', '')
  window.setTimeout(() => node.removeAttribute('data-revealed'), REVEAL_HIGHLIGHT_MS)
}

/** Ask this thread's own reveal machinery (``use-timeline-reveal``: it pages the row in) for the row. */
function revealRow(viewport: HTMLElement, rowId: number): Promise<string | false> {
  return new Promise(resolve => {
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), REVEAL_TIMEOUT_MS)

    const detail: TimelineRevealRequest = {
      id: `history:${rowId}`,
      rowId,
      signal: controller.signal,
      complete: result => {
        window.clearTimeout(timeout)
        resolve(result)
      }
    }

    viewport.dispatchEvent(new CustomEvent(TIMELINE_REVEAL_EVENT, { detail }))
  })
}

/** Scroll ``viewport`` to message row ``rowId`` and highlight it; a row that is gone (or null) lands
 *  on the newest message with one line saying so. Then the composer takes focus. True when found. */
export async function revealMessage(viewport: HTMLElement, rowId: null | number): Promise<boolean> {
  const id = rowId === null ? false : await revealRow(viewport, rowId)
  const node = id ? viewport.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(id)}"]`) : null

  if (node) {
    scrollToNode(viewport, node)
    highlight(node)
  } else {
    viewport.scrollTop = viewport.scrollHeight
    notify({ kind: 'info', message: translateNow('inbox.messageGone') })
  }

  requestComposerFocus('active')

  return Boolean(node)
}

/**
 * The Inbox's "reveal message" for the session this thread shows: once its
 * transcript has loaded, scroll to the requested message and highlight it, or
 * (gone) land on the newest message and say so; then the composer takes focus.
 */
export function useMessageReveal(viewport: RefObject<HTMLElement | null>, loaded: boolean): void {
  const view = useSessionView()
  const storedId = useStore(view.$transcriptStoredId)
  const request = useStore($messageReveal)

  useEffect(() => {
    const element = viewport.current

    if (!element || !loaded || !request || request.sessionId !== storedId) {
      return
    }

    const taken = takeMessageReveal(storedId)

    if (!taken) {
      return
    }

    void revealMessage(element, taken.rowId)
  }, [loaded, request, storedId, viewport])
}
