// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from '@/components/assistant-ui/thread/timeline-data'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import type { ItemSource } from './item-source'
import { jumpToItemSource } from './item-source-jump'

const SESSION = 'chat-1'
const REPLY_ROW = 7
const REQUEST_ROW = 3
const SOURCE: ItemSource = {
  related: [],
  reply: { rowId: REPLY_ROW, text: 'Here is the poster.' },
  request: { hasAttachments: false, rowId: REQUEST_ROW, text: 'Draw a harbor poster' },
  toolName: 'image_generate'
}

/** Both endpoints agree, so a scroll anywhere reads as the target being in view. */
const frame = { bottom: 600, top: 0 } as DOMRect

beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(frame)
  vi.spyOn(HTMLElement.prototype, 'getClientRects').mockReturnValue([frame] as unknown as DOMRectList)
})

afterEach(() => {
  document.body.innerHTML = ''
  $sessions.set([])
  $selectedStoredSessionId.set(null)
  vi.useRealTimers()
  vi.restoreAllMocks()
})

interface Mounted {
  /** Every reveal request the surface's own (mounted) timeline heard. */
  heard: TimelineRevealRequest[]
  viewport: HTMLElement
}

const replyRow = () => `<div data-message-id="reply-msg" data-reply-row-id="${REPLY_ROW}">Here is the poster.</div>`

/** One chat surface whose transcript holds the request row, and the reply row once it has loaded.
 *  A hidden pane keeps the tab mounted with the same layout box, as the keep-alive renderer does. */
function mountTranscript(anchor: string, options: { hidden?: boolean; reply?: boolean } = {}): Mounted {
  const pane = document.createElement('div')
  if (options.hidden) {
    pane.dataset.paneHidden = ''
  }

  const surface = document.createElement('div')
  surface.dataset.chatSurface = ''
  surface.dataset.sessionAnchor = anchor

  const content = document.createElement('div')
  content.dataset.slot = 'aui_thread-content'

  const viewport = document.createElement('div')
  viewport.dataset.slot = 'aui_thread-viewport'
  viewport.innerHTML = '<div data-message-id="request-msg">Draw a harbor poster</div>'

  if (options.reply) {
    viewport.insertAdjacentHTML('beforeend', replyRow())
  }

  const heard: TimelineRevealRequest[] = []

  viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
    heard.push((event as CustomEvent<TimelineRevealRequest>).detail)
  })

  content.append(viewport)
  surface.append(content)
  pane.append(surface)
  document.body.append(pane)

  return { heard, viewport }
}

/** The transcript's reveal listener: it takes the request, loads the reply row into the page and
 *  answers with the request's mounted id. */
function serveTranscript(viewport: HTMLElement): TimelineRevealRequest[] {
  const accepted: TimelineRevealRequest[] = []

  viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
    const request = (event as CustomEvent<TimelineRevealRequest>).detail

    accepted.push(request)
    request.accept?.()

    if (!viewport.querySelector(`[data-reply-row-id="${REPLY_ROW}"]`)) {
      viewport.insertAdjacentHTML('beforeend', replyRow())
    }

    request.complete('request-msg')
  })

  return accepted
}

describe('jumping to an item’s source', () => {
  it('gives up cleanly, and releases its listeners, when no transcript answers', async () => {
    mountTranscript('workspace')
    $selectedStoredSessionId.set(SESSION)

    const added = vi.spyOn(window, 'addEventListener')
    const removed = vi.spyOn(window, 'removeEventListener')

    const jump = jumpToItemSource(SESSION, SOURCE)
    await vi.advanceTimersByTimeAsync(21_000)

    await expect(jump).resolves.toBe(false)

    for (const gesture of ['wheel', 'pointerdown', 'keydown']) {
      const adds = added.mock.calls.filter(([name]) => name === gesture)
      const removes = removed.mock.calls.filter(([name]) => name === gesture)

      expect(adds).toHaveLength(1)
      expect(removes).toHaveLength(1)
    }
  })

  it('retries a reveal fired before the transcript listened', async () => {
    const { viewport } = mountTranscript('session-tile:old-tip')

    $selectedStoredSessionId.set('another-chat')
    // Compression rotated the chat's tip; the item still names the old one.
    $sessions.set([
      { _lineage_ids: ['old-tip'], _lineage_root_id: 'new-tip', id: 'new-tip', profile: 'design' } as SessionInfo
    ])

    const dispatched: number[] = []
    viewport.addEventListener(TIMELINE_REVEAL_EVENT, () => dispatched.push(1))

    const jump = jumpToItemSource('new-tip', SOURCE)
    // The first dispatch lands before the transcript's effect attached its listener.
    await vi.advanceTimersByTimeAsync(600)

    const accepted = serveTranscript(viewport)
    await vi.advanceTimersByTimeAsync(1_600)

    await expect(jump).resolves.toBe(true)
    expect(dispatched.length).toBeGreaterThan(1)
    expect(accepted).toHaveLength(1)
    expect(accepted[0]?.signal.aborted).toBe(false)
    expect(viewport.querySelector(`[data-reply-row-id="${REPLY_ROW}"]`)).not.toBeNull()
  })

  it('lands on the visible tab, not a keep-alive one showing the same chat', async () => {
    const hidden = mountTranscript('workspace', { hidden: true, reply: true })
    const shown = mountTranscript(`session-tile:${SESSION}`, { reply: true })
    $selectedStoredSessionId.set(SESSION)

    serveTranscript(hidden.viewport)
    const accepted = serveTranscript(shown.viewport)

    const jump = jumpToItemSource(SESSION, SOURCE)
    await vi.advanceTimersByTimeAsync(1_200)

    await expect(jump).resolves.toBe(true)
    expect(hidden.heard).toHaveLength(0)
    expect(accepted).toHaveLength(1)
    expect(shown.viewport.querySelector('[data-reply-highlight]')).not.toBeNull()
    expect(hidden.viewport.querySelector('[data-reply-highlight]')).toBeNull()
  })
})
