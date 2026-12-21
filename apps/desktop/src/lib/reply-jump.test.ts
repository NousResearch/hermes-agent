// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { jumpToReplyTarget } from './reply-jump'

const HIGHLIGHT_ATTR = 'data-reply-highlight'

function mountTranscript(): { header: HTMLButtonElement; target: HTMLElement } {
  const root = document.createElement('div')

  root.dataset.slot = 'aui_thread-content'

  const header = document.createElement('button')

  root.append(header)

  const target = document.createElement('div')

  target.dataset.messageId = 'message-1'
  target.dataset.replyRowId = '7'
  root.append(target)
  document.body.append(root)

  return { header, target }
}

beforeEach(() => {
  document.body.innerHTML = ''
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
  document.body.innerHTML = ''
})

describe('jumpToReplyTarget (HADESK-838)', () => {
  it('scopes the lookup to the clicked transcript and clears the previous pulse', () => {
    const first = mountTranscript()
    const second = mountTranscript()

    expect(jumpToReplyTarget({ messageId: 'message-1', rowId: 7 }, first.header)).toBe(true)
    expect(first.target.hasAttribute(HIGHLIGHT_ATTR)).toBe(true)
    expect(second.target.hasAttribute(HIGHLIGHT_ATTR)).toBe(false)

    expect(jumpToReplyTarget({ messageId: 'message-1', rowId: 7 }, second.header)).toBe(true)
    expect(first.target.hasAttribute(HIGHLIGHT_ATTR)).toBe(false)
    expect(second.target.hasAttribute(HIGHLIGHT_ATTR)).toBe(true)

    vi.advanceTimersByTime(1600)
    expect(second.target.hasAttribute(HIGHLIGHT_ATTR)).toBe(false)
  })

  it('falls back to the document when no transcript container is supplied', () => {
    const { target } = mountTranscript()

    expect(jumpToReplyTarget({ messageId: 'message-1', rowId: 7 })).toBe(true)
    expect(target.hasAttribute(HIGHLIGHT_ATTR)).toBe(true)
  })
})
