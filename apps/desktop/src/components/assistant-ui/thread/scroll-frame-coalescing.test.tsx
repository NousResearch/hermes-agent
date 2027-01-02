import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $promptPinned } from '@/store/prompt-pin'

import { useMessagesBelow } from './use-messages-below'
import { useStickyPromptClip } from './use-sticky-prompt-clip'

const rect = (top: number, height: number) => ({ top, bottom: top + height, height }) as DOMRect

afterEach(() => {
  cleanup()
  $promptPinned.set(true)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

/**
 * The two per-frame readers of the transcript share one animation frame: every
 * box read lands before the sticky clip's style write. This is the pair the
 * shared scheduler exists for, so it is asserted over the real hooks.
 */
function transcript(trace: string[]) {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  viewport.append(content)
  let viewportRectReads = 0
  vi.spyOn(viewport, 'getBoundingClientRect').mockImplementation(() => {
    viewportRectReads += 1

    return rect(0, 500)
  })

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.position = 'sticky'
  prompt.style.top = '5px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)
  vi.spyOn(group, 'getBoundingClientRect').mockImplementation(() => {
    trace.push('read')

    return rect(0, 900)
  })
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(5, 60))
  vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(-10, 900))

  return {
    content,
    promptRect,
    reply,
    viewport,
    resetViewportReads: () => {
      viewportRectReads = 0
    },
    viewportRectReads: () => viewportRectReads
  }
}

it('measures every subscribed reader before the sticky clip writes, in one frame', () => {
  const trace: string[] = []
  const { content, promptRect, reply, resetViewportReads, viewport, viewportRectReads } = transcript(trace)

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)

  let frame: FrameRequestCallback | undefined
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frame = callback

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {
    frame = undefined
  })

  const setProperty = CSSStyleDeclaration.prototype.setProperty
  vi.spyOn(CSSStyleDeclaration.prototype, 'setProperty').mockImplementation(function (
    this: CSSStyleDeclaration,
    property: string,
    value: string | null,
    priority?: string
  ) {
    if (property === '--sticky-prompt-clip') {
      trace.push('write')
    }

    setProperty.call(this, property, value, priority)
  })

  renderHook(() => {
    useMessagesBelow({
      contentRef: { current: content },
      scrollRef: { current: viewport },
      isAtBottom: false,
      paneVisible: true,
      rows: null,
      sessionKey: 'stored-a',
      sessionId: 'runtime-a'
    })
    useStickyPromptClip({
      contentRef: { current: content },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  })

  // The mount reconcile wrote the mask before paint, outside any scroll frame.
  expect(reply.getAttribute('data-sticky-prompt-clip')).toBe('')

  // Move the prompt so the frame has a real clip value to write.
  promptRect.mockReturnValue(rect(5, 120))
  trace.length = 0
  resetViewportReads()

  // A scroll burst is one frame: one viewport box, every read before the write.
  act(() => {
    for (let event = 0; event < 5; event++) {
      viewport.dispatchEvent(new Event('scroll'))
    }
  })
  act(() => {
    const run = frame
    frame = undefined
    run?.(0)
  })

  expect(trace.filter(entry => entry === 'read')).toHaveLength(1)
  expect(trace.filter(entry => entry === 'write')).toHaveLength(1)
  expect(trace.at(-1)).toBe('write')
  expect(viewportRectReads()).toBe(1)
})
