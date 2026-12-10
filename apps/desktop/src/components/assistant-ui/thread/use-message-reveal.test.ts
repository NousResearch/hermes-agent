// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

const { notify, requestComposerFocus } = vi.hoisted(() => ({ notify: vi.fn(), requestComposerFocus: vi.fn() }))

vi.mock('@/store/notifications', () => ({ notify }))
vi.mock('@/app/chat/composer/focus', () => ({ requestComposerFocus }))

import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from './timeline-data'
import { REVEAL_HIGHLIGHT_MS, revealMessage } from './use-message-reveal'

function thread(rows: number[]) {
  const viewport = document.createElement('div')

  for (const row of rows) {
    const message = document.createElement('div')
    message.dataset.messageId = `m-${row}`
    viewport.append(message)
  }

  // The list's reveal machinery (use-timeline-reveal): pages the row in and names its message.
  viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
    const request = (event as CustomEvent<TimelineRevealRequest>).detail
    request.complete(rows.includes(request.rowId!) ? `m-${request.rowId}` : false)
  })
  document.body.append(viewport)

  return viewport
}

afterEach(() => {
  document.body.innerHTML = ''
  notify.mockReset()
  requestComposerFocus.mockReset()
  vi.useRealTimers()
})

describe('revealing the message an Inbox row points at', () => {
  it('highlights that message briefly and puts focus in the composer', async () => {
    vi.useFakeTimers()
    const viewport = thread([41, 42, 43])

    expect(await revealMessage(viewport, 42)).toBe(true)
    const node = viewport.querySelector('[data-message-id="m-42"]')!
    expect(node.hasAttribute('data-revealed')).toBe(true)
    expect(viewport.querySelectorAll('[data-revealed]')).toHaveLength(1)
    expect(requestComposerFocus).toHaveBeenCalledWith('active')
    expect(notify).not.toHaveBeenCalled()

    vi.advanceTimersByTime(REVEAL_HIGHLIGHT_MS)
    expect(node.hasAttribute('data-revealed')).toBe(false)
  })

  it('opens at the bottom with one line when the message is gone', async () => {
    const viewport = thread([41])

    expect(await revealMessage(viewport, 99)).toBe(false)
    expect(await revealMessage(viewport, null)).toBe(false)
    expect(notify).toHaveBeenCalledTimes(2)
    expect(notify.mock.calls[0]![0]).toMatchObject({ kind: 'info', message: expect.stringMatching(/no longer in the chat/) })
    expect(viewport.querySelector('[data-revealed]')).toBeNull()
    expect(requestComposerFocus).toHaveBeenCalledTimes(2)
  })
})
