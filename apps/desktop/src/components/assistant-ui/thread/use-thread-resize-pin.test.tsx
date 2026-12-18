// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import type { RefObject } from 'react'
import type { StickToBottomState } from 'use-stick-to-bottom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ThreadScrollState } from '@/store/thread-scroll'

import type { ReaderHold } from './use-reader-hold'
import { useThreadResizePin } from './use-thread-resize-pin'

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
    cause: 'scroll',
    set(value: boolean, cause: 'scroll' | 'clearance' = 'scroll') {
      hold.active = value
      hold.cause = value ? cause : 'scroll'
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
        scrollToBottom: vi.fn(),
        state: stickState
      }
    })
  )

  return { ...viewport, hook, content }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('useThreadResizePin layout reads', () => {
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
})
