// @vitest-environment jsdom
import { act, render } from '@testing-library/react'
import { useRef } from 'react'
import type { StickToBottomInstance } from 'use-stick-to-bottom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { THREAD_SCROLL_BOTTOM, type ThreadScrollState } from '@/store/thread-scroll'

import { estimateGroupIntrinsicHeightPx } from './use-thread-backfill'
import { isScrollbarThumbDragging, onScrollbarThumbDragEnd, useThreadResizePin } from './use-thread-resize-pin'
import { useTranscriptEdgePaging } from './use-transcript-edge-paging'

function setBox(
  el: HTMLElement,
  {
    clientHeight,
    clientWidth = 800,
    scrollHeight,
    scrollTop
  }: {
    clientHeight: number
    clientWidth?: number
    scrollHeight: number
    scrollTop: number
  }
) {
  let st = scrollTop
  Object.defineProperties(el, {
    clientHeight: { configurable: true, get: () => clientHeight },
    clientWidth: { configurable: true, get: () => clientWidth },
    scrollHeight: { configurable: true, get: () => scrollHeight },
    scrollTop: {
      configurable: true,
      get: () => st,
      set: (v: number) => {
        st = v
      }
    }
  })
}

describe('scrollbar thumb drag stability', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('tracks active scrollbar press across mousedown/mouseup and notifies listeners on release', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    window.document.body.appendChild(scrollEl)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 10000, scrollTop: 9200 })

    const onEnd = vi.fn()
    const unsub = onScrollbarThumbDragEnd(scrollEl, onEnd)
    const hold = {
      active: false,
      set: vi.fn((v: boolean) => {
        hold.active = v
      })
    }
    const stick = {
      scrollRef: { current: scrollEl },
      contentRef: { current: contentEl },
      scrollToBottom: vi.fn(),
      state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
    } as unknown as StickToBottomInstance

    function Harness() {
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(false)
      const liveScrollStateRef = useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM)
      const loadSettledRef = useRef(true)
      useThreadResizePin({
        clearanceRef,
        hold,
        isHistorical: false,
        isRunningRef,
        isSelecting: () => false,
        liveScrollStateRef,
        loadSettledRef,
        paneVisible: true,
        stick
      })
      return null
    }

    const { unmount } = render(<Harness />)
    expect(isScrollbarThumbDragging(scrollEl)).toBe(false)

    // Press via mousedown (covers Chromium compositor scrollbar drags that omit pointerdown).
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
    })
    expect(isScrollbarThumbDragging(scrollEl)).toBe(true)
    expect(onEnd).not.toHaveBeenCalled()

    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(isScrollbarThumbDragging(scrollEl)).toBe(false)
    expect(onEnd).toHaveBeenCalledTimes(1)

    unsub()
    unmount()
    scrollEl.remove()
  })

  it('defers showEarlier while dragging the scrollbar thumb and skips if released away from the top', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    window.document.body.appendChild(scrollEl)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 10000, scrollTop: 5000 })

    const showEarlier = vi.fn()
    const hold = { active: true, set: vi.fn() }
    const stick = {
      scrollRef: { current: scrollEl },
      contentRef: { current: contentEl },
      scrollToBottom: vi.fn(),
      state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
    } as unknown as StickToBottomInstance

    function Harness() {
      const scrollRef = useRef<HTMLElement | null>(scrollEl)
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(false)
      const liveScrollStateRef = useRef<ThreadScrollState>({ kind: 'offset', fromBottom: 5000 })
      const loadSettledRef = useRef(true)
      const restoreFromBottomRef = useRef<number | null>(null)
      const cancelRestoreRef = useRef<(() => void) | null>(null)
      useThreadResizePin({
        clearanceRef,
        hold,
        isHistorical: false,
        isRunningRef,
        isSelecting: () => false,
        liveScrollStateRef,
        loadSettledRef,
        paneVisible: true,
        stick
      })
      useTranscriptEdgePaging({
        scrollRef,
        sessionKey: 's1',
        paneVisible: true,
        hiddenCount: 20,
        olderAvailable: true,
        isAtBottom: false,
        isHistorical: false,
        newerAvailable: false,
        loadSettledRef,
        restoreFromBottomRef,
        cancelRestoreRef,
        stopScroll: vi.fn(),
        showEarlier,
        expandNewerWindow: vi.fn(),
        requestToLatest: vi.fn(),
        onNewerRequested: vi.fn()
      })
      return null
    }

    const { unmount } = render(<Harness />)

    // Grab thumb and drag all the way to the top edge (scrollTop = 0).
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      scrollEl.scrollTop = 0
      scrollEl.dispatchEvent(new Event('scroll'))
    })
    expect(showEarlier).not.toHaveBeenCalled()

    // Drag back down to the middle before releasing -> should NOT trigger showEarlier on release.
    act(() => {
      scrollEl.scrollTop = 4000
      scrollEl.dispatchEvent(new Event('scroll'))
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(showEarlier).not.toHaveBeenCalled()

    // Now drag to the top and release AT the top -> should trigger showEarlier once on release.
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      scrollEl.scrollTop = 0
      scrollEl.dispatchEvent(new Event('scroll'))
    })
    expect(showEarlier).not.toHaveBeenCalled()

    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(showEarlier).toHaveBeenCalledTimes(1)

    unmount()
    scrollEl.remove()
  })

  it('scales intrinsic height estimate with paint weight within safe bounds', () => {
    expect(estimateGroupIntrinsicHeightPx(1)).toBe(120)
    expect(estimateGroupIntrinsicHeightPx(10)).toBe(750)
    expect(estimateGroupIntrinsicHeightPx(100)).toBe(7500)
    expect(estimateGroupIntrinsicHeightPx(1000)).toBe(30_000)
  })
})
