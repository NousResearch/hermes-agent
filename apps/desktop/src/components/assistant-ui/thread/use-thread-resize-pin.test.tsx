// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import type { RefObject } from 'react'
import type { StickToBottomState } from 'use-stick-to-bottom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { performScopedFind, releaseFindScope } from '@/lib/find-in-page-scope'
import { jumpToReplyTarget } from '@/lib/reply-jump'
import type { ThreadScrollState } from '@/store/thread-scroll'

import type { ReaderHold } from './use-reader-hold'
import { hasInlineEditor, registerInlineEditor, useThreadResizePin } from './use-thread-resize-pin'

class TestResizeObserver {
  static all: TestResizeObserver[] = []

  readonly targets = new Set<Element>()

  constructor(private readonly callback: ResizeObserverCallback) {
    TestResizeObserver.all.push(this)
  }

  observe(target: Element) {
    this.targets.add(target)
  }

  unobserve(target: Element) {
    this.targets.delete(target)
  }

  disconnect() {
    this.targets.clear()
  }

  fire() {
    this.callback([], this as unknown as ResizeObserver)
  }
}

const CLIENT_HEIGHT = 600
const BOTTOM_SCROLL_HEIGHT = 5000

/** A viewport whose geometry reads are counted, the way a forced synchronous layout shows up. */
function makeViewport() {
  const el = globalThis.document.createElement('div')
  const reads = { clientHeight: 0, scrollHeight: 0 }
  let scrollHeight = BOTTOM_SCROLL_HEIGHT
  let scrollTop = BOTTOM_SCROLL_HEIGHT - CLIENT_HEIGHT

  Object.defineProperty(el, 'clientHeight', {
    configurable: true,
    get: () => {
      reads.clientHeight += 1

      return CLIENT_HEIGHT
    }
  })
  Object.defineProperty(el, 'scrollHeight', {
    configurable: true,
    get: () => {
      reads.scrollHeight += 1

      return scrollHeight
    }
  })
  Object.defineProperty(el, 'scrollTop', {
    configurable: true,
    get: () => scrollTop,
    set: value => {
      scrollTop = value
    }
  })

  return {
    el,
    reads,
    resetReads: () => {
      reads.clientHeight = 0
      reads.scrollHeight = 0
    },
    setScrollHeight: (value: number) => {
      scrollHeight = value
    },
    getScrollTop: () => scrollTop
  }
}

function mountResizePin(isRunning: boolean) {
  const content = globalThis.document.createElement('div')
  const viewport = makeViewport()
  const hold: ReaderHold = {
    active: false,
    set(value: boolean) {
      hold.active = value
    }
  }
  const liveScrollStateRef: RefObject<ThreadScrollState> = { current: { kind: 'bottom' } }
  const loadSettledRef = { current: true }
  const clearanceRef: RefObject<HTMLDivElement | null> = { current: null }
  const stickState = {
    isAtBottom: true,
    lastScrollTop: viewport.getScrollTop(),
    resizeDifference: 0
  } as unknown as StickToBottomState

  const scrollToBottom = vi.fn()
  const hook = renderHook(() =>
    useThreadResizePin({
      clearanceRef,
      hold,
      isHistorical: false,
      isRunningRef: { current: isRunning },
      isSelecting: () => false,
      liveScrollStateRef,
      loadSettledRef,
      paneVisible: true,
      stick: {
        contentRef: Object.assign(() => undefined, { current: content }),
        scrollRef: Object.assign(() => undefined, { current: viewport.el }),
        scrollToBottom,
        state: stickState
      }
    })
  )

  return { ...viewport, hook, content, hold, liveScrollStateRef, scrollToBottom }
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
  releaseFindScope()
  globalThis.document.body.innerHTML = ''
})

describe('useThreadResizePin layout reads', () => {
  it('releases a reader who wheels back to the fractional end at 125% zoom', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    vi.stubGlobal('devicePixelRatio', 1.25)
    const { el, hold, scrollToBottom } = mountResizePin(true)
    const move = (deltaY: number, top: number) => {
      el.dispatchEvent(new WheelEvent('wheel', { deltaY }))
      el.scrollTop = top
      el.dispatchEvent(new Event('scroll'))
    }

    move(-400, 4000)
    move(395, 4395)
    expect(hold.active).toBe(true)
    // Chromium clamps to a device pixel; the two integer heights imply 4400.
    move(400, 4398.6)
    expect(hold.active).toBe(false)
    expect(scrollToBottom).toHaveBeenCalledWith('instant')
  })

  it('compensates a sidebar width change above a held reply, but never fights a pending scroll', () => {
    TestResizeObserver.all = []
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    const { el, hold, liveScrollStateRef } = mountResizePin(false)
    const observer = TestResizeObserver.all.find(entry => entry.targets.has(el))!
    const reply = el.ownerDocument.createElement('div')
    reply.dataset.role = 'assistant'
    reply.dataset.replyRowId = '42'
    el.append(reply)
    hold.set(true)
    el.scrollTop = 3000
    el.dispatchEvent(new Event('scroll'))
    liveScrollStateRef.current = { anchor: { rowId: 42, y: 50 }, fromBottom: 1400, kind: 'offset' }
    let width = 900
    Object.defineProperty(el, 'clientWidth', { get: () => width })
    let rowTop = 3050
    reply.getBoundingClientRect = () => new DOMRect(0, rowTop - el.scrollTop, 400, 200)
    act(() => observer.fire())
    width = 520
    rowTop += 130
    act(() => observer.fire())
    expect(el.scrollTop).toBe(3130)
    el.scrollTop = 2950
    width = 900
    rowTop -= 130
    act(() => observer.fire())
    expect(el.scrollTop).toBe(2950)
  })

  it.each(['scroll-first', 'resize-first', 'wheel'])('handles a sidebar closing past a held offset (%s)', order => {
    TestResizeObserver.all = []
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    const { el, hold, liveScrollStateRef, setScrollHeight, content } = mountResizePin(false)
    const observer = TestResizeObserver.all.find(entry => entry.targets.has(el))!
    let width = 876
    let rowTop = 3401
    Object.defineProperty(el, 'clientWidth', { get: () => width })
    el.getBoundingClientRect = () => new DOMRect(0, 0, width, CLIENT_HEIGHT)
    const group = el.ownerDocument.createElement('div')
    group.dataset.slot = 'aui_message-group'
    const reply = el.ownerDocument.createElement('div')
    reply.dataset.role = 'assistant'
    reply.dataset.replyRowId = '42'
    group.getBoundingClientRect = reply.getBoundingClientRect = () => new DOMRect(0, rowTop - el.scrollTop, width, 1500)
    el.append(content)
    content.append(group)
    group.append(reply)
    act(() => observer.fire())
    hold.set(true)
    el.dispatchEvent(new WheelEvent('wheel', { deltaY: -500 }))
    el.scrollTop = 3900
    el.dispatchEvent(new Event('scroll'))
    width = 496
    rowTop += 1280
    setScrollHeight(6280)
    act(() => observer.fire())
    expect(el.scrollTop).toBe(5180)
    el.dispatchEvent(new Event('scroll'))
    width = 876
    rowTop -= 1280
    setScrollHeight(5000)
    if (order === 'wheel') {
      el.dispatchEvent(new WheelEvent('wheel', { deltaY: -100 }))
    }
    el.scrollTop = 4400 // The old top no longer fits: Chrome clamps it to the new maximum.
    if (order === 'scroll-first') {
      el.dispatchEvent(new Event('scroll'))
    }
    act(() => observer.fire())
    el.dispatchEvent(new Event('scroll'))
    expect(el.scrollTop).toBe(order === 'wheel' ? 4400 : 3900)
    if (order !== 'wheel') {
      expect(liveScrollStateRef.current).toEqual({ anchor: { rowId: 42, y: -499 }, fromBottom: 500, kind: 'offset' })
    }
  })

  it('keeps the hold when a width correction lands at the end just after a wheel down', () => {
    TestResizeObserver.all = []
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    const { el, hold, liveScrollStateRef, scrollToBottom } = mountResizePin(false)
    const observer = TestResizeObserver.all.find(entry => entry.targets.has(el))!
    const reply = el.ownerDocument.createElement('div')
    reply.dataset.role = 'assistant'
    reply.dataset.replyRowId = '42'
    el.append(reply)
    hold.set(true)
    el.scrollTop = 3900
    el.dispatchEvent(new Event('scroll'))
    el.dispatchEvent(new WheelEvent('wheel', { deltaY: 100 }))
    el.scrollTop = 4000
    el.dispatchEvent(new Event('scroll'))
    liveScrollStateRef.current = { anchor: { rowId: 42, y: 50 }, fromBottom: 400, kind: 'offset' }
    Object.defineProperty(el, 'clientWidth', { value: 496 })
    reply.getBoundingClientRect = () => new DOMRect(0, 4450 - el.scrollTop, 400, 200)
    act(() => observer.fire())
    expect(el.scrollTop).toBe(4400)
    el.dispatchEvent(new Event('scroll'))
    expect(hold.active).toBe(true)
    expect(scrollToBottom).not.toHaveBeenCalled()
  })

  it('classifies a scroll tick from the metrics it already read, not a second layout', () => {
    TestResizeObserver.all = []
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    const viewport = mountResizePin(false)
    viewport.resetReads()

    act(() => {
      viewport.el.dispatchEvent(new Event('scroll'))
    })

    expect(viewport.reads.clientHeight).toBe(1)
    expect(viewport.reads.scrollHeight).toBe(1)
  })

  it('pins a streaming resize without re-reading the box after writing scrollTop', () => {
    TestResizeObserver.all = []
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    const viewport = mountResizePin(true)
    const observer = TestResizeObserver.all.find(entry => entry.targets.has(viewport.content))
    expect(observer).toBeTruthy()

    viewport.setScrollHeight(BOTTOM_SCROLL_HEIGHT + 600)
    viewport.resetReads()

    act(() => observer!.fire())

    expect(viewport.getScrollTop()).toBe(BOTTOM_SCROLL_HEIGHT + 600 - CLIENT_HEIGHT)
    expect(viewport.reads.clientHeight).toBe(1)
    expect(viewport.reads.scrollHeight).toBe(1)
  })

  it('skips scheduling a redundant reconcile rAF on steady-state streaming growth while pinned', () => {
    TestResizeObserver.all = []
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    const viewport = mountResizePin(true)
    const observer = TestResizeObserver.all.find(entry => entry.targets.has(viewport.content))
    expect(observer).toBeTruthy()

    const raf = vi.spyOn(window, 'requestAnimationFrame')
    raf.mockClear()

    viewport.setScrollHeight(BOTTOM_SCROLL_HEIGHT + 240)
    act(() => observer!.fire())

    expect(viewport.getScrollTop()).toBe(BOTTOM_SCROLL_HEIGHT + 240 - CLIENT_HEIGHT)
    expect(raf).not.toHaveBeenCalled()

    raf.mockRestore()
  })
})

describe('work fold reader ownership', () => {
  it('excludes follow, pending input, a timeline jump and an open editor', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    const { el, hook } = mountResizePin(true)
    const reader = hook.result.current.current
    expect(reader()).toBeNull()
    el.dispatchEvent(new WheelEvent('wheel', { deltaY: -100 }))
    el.scrollTop -= 100
    el.dispatchEvent(new Event('scroll'))
    expect(reader()).toBe(el)
    el.dataset.timelineJumping = ''
    expect(reader()).toBeNull()
    delete el.dataset.timelineJumping
    el.dataset.editing = ''
    expect(reader()).toBeNull()
    delete el.dataset.editing
    el.dispatchEvent(new WheelEvent('wheel', { deltaY: 30 }))
    expect(reader()).toBeNull()
  })

  it('tracks mounted inline editors without calling querySelector when none are open', () => {
    const scroller = window.document.createElement('div')
    const sibling = window.document.createElement('div')
    const editor = window.document.createElement('div')
    scroller.appendChild(editor)
    window.document.body.append(scroller, sibling)

    const querySpy = vi.spyOn(scroller, 'querySelector')
    expect(hasInlineEditor(scroller)).toBe(false)
    expect(querySpy).not.toHaveBeenCalled()

    const unregister = registerInlineEditor(editor)
    expect(hasInlineEditor(scroller)).toBe(true)
    expect(hasInlineEditor(sibling)).toBe(false)
    expect(querySpy).not.toHaveBeenCalled()

    unregister()
    expect(hasInlineEditor(scroller)).toBe(false)
    expect(querySpy).not.toHaveBeenCalled()

    scroller.remove()
    sibling.remove()
  })
})

describe('jumps by code from a chat parked at the end (#175897)', () => {
  const JUMP_TOP = 1000

  afterEach(() => {
    Reflect.deleteProperty(globalThis.HTMLElement.prototype, 'scrollIntoView')
  })

  /** A followed transcript whose `target` scrolls the viewport up when asked, as the browser would. */
  function mountParkedTranscript() {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    vi.useFakeTimers()
    const pin = mountResizePin(true)
    const content = globalThis.document.createElement('div')
    const target = globalThis.document.createElement('p')
    const bottom = pin.getScrollTop()

    pin.el.dataset.slot = 'aui_thread-viewport'
    content.dataset.slot = 'aui_thread-content'
    target.dataset.messageId = 'message-1'
    target.textContent = 'needle'
    content.append(target)
    pin.el.append(content)
    globalThis.document.body.append(pin.el)
    // jsdom has no layout or scrollIntoView: move the scroller and tell the pin.
    // On the prototype because Find scrolls the <mark> it wraps, not `target`.
    const scrollIntoView = vi.fn(() => {
      pin.el.scrollTop = JUMP_TOP
      window.setTimeout(() => pin.el.dispatchEvent(new Event('scroll'))) // the browser sends it later
    })

    globalThis.HTMLElement.prototype.scrollIntoView = scrollIntoView

    return { ...pin, bottom, content, scrollIntoView, target }
  }

  it('keeps the view where a reply-quote click scrolled it', () => {
    const { bottom, el, hold, target } = mountParkedTranscript()

    expect(jumpToReplyTarget({ messageId: 'message-1' }, target)).toBe(true)
    vi.advanceTimersByTime(100)
    expect(el.scrollTop).toBe(JUMP_TOP)
    expect(hold.active).toBe(true)
    expect(el.scrollTop).not.toBe(bottom)
  })

  it('keeps the view where Find in page scrolled it', () => {
    const { content, el, hold, scrollIntoView } = mountParkedTranscript()

    performScopedFind(content, 'needle', { forward: true, findNext: false })
    vi.advanceTimersByTime(100)
    expect(el.scrollTop).toBe(JUMP_TOP)
    expect(hold.active).toBe(true)
    // The pinned prompt and the composer cover the edges 'nearest' would stop at.
    expect(scrollIntoView).toHaveBeenCalledWith(expect.objectContaining({ block: 'center' }))
  })

  it('still pulls back an upward move nobody asked for', () => {
    const { bottom, el, hold, target } = mountParkedTranscript()

    target.scrollIntoView()
    vi.advanceTimersByTime(100)
    expect(hold.active).toBe(false)
    expect(el.scrollTop).toBe(bottom)
  })
})
