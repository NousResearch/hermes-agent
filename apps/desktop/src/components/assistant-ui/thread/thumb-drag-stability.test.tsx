// @vitest-environment jsdom
import { act, render } from '@testing-library/react'
import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { StickToBottomInstance } from 'use-stick-to-bottom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { THREAD_SCROLL_BOTTOM, type ThreadScrollState } from '@/store/thread-scroll'

import { prependLandingFromBottom } from './prepend-anchor'
import { applyOrDeferPrependRestore, estimateGroupIntrinsicHeightPx, useThreadBackfill } from './use-thread-backfill'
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

  it('unsubscribes its drag-end listener when useThreadBackfill resumes after release', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    window.document.body.appendChild(scrollEl)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 10000, scrollTop: 5000 })

    const rafQueue: FrameRequestCallback[] = []
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(cb => {
      rafQueue.push(cb)
      return rafQueue.length
    })
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    const flushRaf = () => {
      const pending = rafQueue.splice(0)
      for (const cb of pending) {
        cb(0)
      }
    }

    const setRenderBudget = vi.fn()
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

    function Harness({ renderBudget }: { renderBudget: number }) {
      const scrollRef = useRef<HTMLElement | null>(scrollEl)
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(false)
      const liveScrollStateRef = useRef<ThreadScrollState>({ kind: 'offset', fromBottom: 5000 })
      const loadSettledRef = useRef(true)
      const settleActiveRef = useRef(false)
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
      useThreadBackfill({
        anchorBeforePrepend: vi.fn(),
        hasGroups: true,
        hiddenCount: 0,
        nextBudget: (b, p) => Math.min(p, b + 50),
        paneBudget: 100,
        renderBudget,
        scrollRef,
        setRenderBudget,
        settleActiveRef
      })
      return null
    }

    const { rerender, unmount } = render(<Harness renderBudget={20} />)
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      flushRaf()
    })
    expect(setRenderBudget).not.toHaveBeenCalled()

    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
      flushRaf()
    })
    expect(setRenderBudget).toHaveBeenCalledTimes(1)

    // Once backfill finishes (renderBudget === paneBudget), a later drag must not fire the old step.
    rerender(<Harness renderBudget={100} />)
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
      flushRaf()
    })
    expect(setRenderBudget).toHaveBeenCalledTimes(1)

    unmount()
    scrollEl.remove()
  })

  it('preserves pending showEarlier when hold.set(true) flips isAtBottom mid-drag from live bottom', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    window.document.body.appendChild(scrollEl)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 10000, scrollTop: 9200 })

    const showEarlier = vi.fn()
    const holdTransitions: boolean[] = []
    const stick = {
      scrollRef: { current: scrollEl },
      contentRef: { current: contentEl },
      scrollToBottom: vi.fn(),
      state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
    } as unknown as StickToBottomInstance

    function Harness() {
      const [reading, setReading] = useState(false)
      // Matches useReaderHold's stable-identity contract: hold.set mutates in place
      // and calls setReading, keeping useThreadResizePin mounted while flipping atLiveBottom.
      const hold = useMemo(
        () => ({
          active: false,
          readerScroll: false,
          set(next: boolean, direct = false) {
            holdTransitions.push(next)
            this.readerScroll = direct
            if (this.active !== next) {
              this.active = next
              setReading(next)
            }
          }
        }),
        []
      )
      const scrollRef = useRef<HTMLElement | null>(scrollEl)
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(false)
      const liveScrollStateRef = useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM)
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
        sessionKey: 's-flip',
        paneVisible: true,
        hiddenCount: 20,
        olderAvailable: true,
        isAtBottom: !reading,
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
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      scrollEl.scrollTop = 0
      scrollEl.dispatchEvent(new Event('scroll'))
    })
    // Real hold state flipped true during the drag (restarting the paging effect),
    // and showEarlier must stay deferred until release.
    expect(holdTransitions).toContain(true)
    expect(showEarlier).not.toHaveBeenCalled()

    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(showEarlier).toHaveBeenCalledTimes(1)

    unmount()
    scrollEl.remove()
  })

  it('keeps an active press across isHistorical restarts and resumes backfill once on release', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    window.document.body.appendChild(scrollEl)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 10000, scrollTop: 5000 })

    const releaseSpy = vi.fn()
    const stopListen = onScrollbarThumbDragEnd(scrollEl, releaseSpy)
    const hold = { active: true, set: vi.fn() }
    const isSelecting = () => false
    const stick = {
      scrollRef: { current: scrollEl },
      contentRef: { current: contentEl },
      scrollToBottom: vi.fn(),
      state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
    } as unknown as StickToBottomInstance

    function Harness({ isHistorical }: { isHistorical: boolean }) {
      const scrollRef = useRef<HTMLElement | null>(scrollEl)
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(false)
      const liveScrollStateRef = useRef<ThreadScrollState>({ kind: 'offset', fromBottom: 5000 })
      const loadSettledRef = useRef(true)
      useThreadResizePin({
        clearanceRef,
        hold,
        isHistorical,
        isRunningRef,
        isSelecting,
        liveScrollStateRef,
        loadSettledRef,
        paneVisible: true,
        stick
      })
      void scrollRef
      return null
    }

    const { rerender, unmount } = render(<Harness isHistorical={false} />)
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
    })
    expect(isScrollbarThumbDragging(scrollEl)).toBe(true)

    // Restart the resize-pin effect mid-press while the same scroller stays visible.
    rerender(<Harness isHistorical />)
    expect(isScrollbarThumbDragging(scrollEl)).toBe(true)
    expect(releaseSpy).toHaveBeenCalledTimes(0)

    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(isScrollbarThumbDragging(scrollEl)).toBe(false)
    expect(releaseSpy).toHaveBeenCalledTimes(1)

    stopListen()
    unmount()
    scrollEl.remove()
  })

  it('keeps bottom-follow when a stationary scrollbar press ends after streaming growth', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    window.document.body.appendChild(scrollEl)
    setBox(scrollEl, { clientHeight: 600, scrollHeight: 5000, scrollTop: 4400 })

    const rafQueue: FrameRequestCallback[] = []
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(cb => {
      rafQueue.push(cb)
      return rafQueue.length
    })
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)

    const hold = {
      active: false,
      set: vi.fn((v: boolean) => {
        hold.active = v
      })
    }
    const isSelecting = () => false
    const stick = {
      scrollRef: { current: scrollEl },
      contentRef: { current: contentEl },
      scrollToBottom: vi.fn(),
      state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
    } as unknown as StickToBottomInstance

    function Harness() {
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(true)
      const liveScrollStateRef = useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM)
      const loadSettledRef = useRef(true)
      useThreadResizePin({
        clearanceRef,
        hold,
        isHistorical: false,
        isRunningRef,
        isSelecting,
        liveScrollStateRef,
        loadSettledRef,
        paneVisible: true,
        stick
      })
      return null
    }

    const { unmount } = render(<Harness />)
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
    })
    // Content grows 200px while the user holds the scrollbar without moving scrollTop.
    setBox(scrollEl, { clientHeight: 600, scrollHeight: 5200, scrollTop: 4400 })

    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
      for (const cb of rafQueue.splice(0)) {
        cb(0)
      }
    })
    expect(hold.active).toBe(false)
    expect(scrollEl.scrollTop).toBe(4600)

    unmount()
    scrollEl.remove()
  })

  it('clears deferred prepend restore when recalculated landing differs, keeps reader at top, and lets next wheel load once', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    window.document.body.appendChild(scrollEl)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 10_000, scrollTop: 5000 })

    const restoreFromBottomRef: { current: number | null } = { current: 5000 }
    const loadSettledRef = { current: true }
    const applyRestoreRef: { current: (() => void) | null } = { current: null }
    const showEarlier = vi.fn()
    const hold = { active: true, set: vi.fn() }
    const isSelecting = () => false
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
      const liveScrollStateRef = useRef<ThreadScrollState>({ kind: 'offset', fromBottom: 4200 })
      const cancelRestoreRef = useRef<(() => void) | null>(null)
      useThreadResizePin({
        clearanceRef,
        hold,
        isHistorical: false,
        isRunningRef,
        isSelecting,
        liveScrollStateRef,
        loadSettledRef,
        paneVisible: true,
        stick
      })
      useTranscriptEdgePaging({
        scrollRef,
        sessionKey: 's-prepend-recalc',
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
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
    })
    // Reader drags to the top; older rows commit while held with recalculated landing 9000 !== original anchor 5000.
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 14_000, scrollTop: 0 })
    const stopDefer = applyOrDeferPrependRestore({
      applyRestoreRef,
      capturedAnchor: 5000,
      el: scrollEl,
      loadSettledRef,
      restoreFromBottom: 9000,
      restoreFromBottomRef
    })
    expect(stopDefer).toBeTypeOf('function')

    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    // Reader stays at the top and the pending restore ref is cleared.
    expect(scrollEl.scrollTop).toBe(0)
    expect(restoreFromBottomRef.current).toBeNull()
    expect(loadSettledRef.current).toBe(true)

    act(() => {
      scrollEl.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -120 }))
    })
    expect(showEarlier).toHaveBeenCalledTimes(1)

    // Stationary press with matching anchor still restores scrollTop and clears the ref.
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 10_000, scrollTop: 5000 })
    restoreFromBottomRef.current = 5000
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
    })
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 14_000, scrollTop: 5000 })
    const stopStationary = applyOrDeferPrependRestore({
      applyRestoreRef,
      capturedAnchor: 5000,
      el: scrollEl,
      loadSettledRef,
      restoreFromBottom: 5000,
      restoreFromBottomRef
    })
    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(scrollEl.scrollTop).toBe(9000)
    expect(restoreFromBottomRef.current).toBeNull()

    stopStationary?.()
    stopDefer?.()
    unmount()
    scrollEl.remove()
  })

  it('decides deferred edge paging from final release position even after a small reverse correction', async () => {
    const showEarlier = vi.fn()
    const expandNewerWindow = vi.fn().mockResolvedValue(undefined)
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 4000, scrollTop: 500 })
    window.document.body.appendChild(scrollEl)
    const hold = { active: true, set: vi.fn() }
    const stick = {
      scrollRef: { current: scrollEl },
      contentRef: { current: contentEl },
      scrollToBottom: vi.fn(),
      state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
    } as unknown as StickToBottomInstance

    function Harness(props: { hiddenCount: number; isHistorical: boolean; newerAvailable: boolean }) {
      const scrollRef = useRef<HTMLElement | null>(scrollEl)
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(false)
      const liveScrollStateRef = useRef<ThreadScrollState>({ fromBottom: 200, kind: 'offset' })
      const loadSettledRef = useRef(true)
      const restoreFromBottomRef = useRef<number | null>(null)
      const cancelRestoreRef = useRef<(() => void) | null>(null)
      useThreadResizePin({
        clearanceRef,
        hold,
        isHistorical: props.isHistorical,
        isRunningRef,
        isSelecting: () => false,
        liveScrollStateRef,
        loadSettledRef,
        paneVisible: true,
        stick
      })
      useTranscriptEdgePaging({
        scrollRef,
        sessionKey: 's-edge',
        paneVisible: true,
        hiddenCount: props.hiddenCount,
        olderAvailable: props.hiddenCount > 0,
        isAtBottom: false,
        isHistorical: props.isHistorical,
        newerAvailable: props.newerAvailable,
        loadSettledRef,
        restoreFromBottomRef,
        cancelRestoreRef,
        stopScroll: vi.fn(),
        showEarlier,
        expandNewerWindow,
        requestToLatest: vi.fn(),
        onNewerRequested: vi.fn()
      })
      return null
    }

    const { rerender, unmount } = render(<Harness hiddenCount={20} isHistorical={false} newerAvailable={false} />)
    await act(async () => {
      await new Promise(resolve => window.requestAnimationFrame(resolve))
    })

    // Live chat: drag to top, slip slightly back to 8px (still inside 48px edge), release -> earlier loads.
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      scrollEl.scrollTop = 0
      scrollEl.dispatchEvent(new Event('scroll'))
      scrollEl.scrollTop = 8
      scrollEl.dispatchEvent(new Event('scroll'))
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(showEarlier).toHaveBeenCalledTimes(1)

    // Historical window: drag to bottom, slip up to remaining=10px, release -> newer loads.
    showEarlier.mockClear()
    rerender(<Harness hiddenCount={20} isHistorical newerAvailable />)
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 4000, scrollTop: 500 })
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      scrollEl.scrollTop = 3200
      scrollEl.dispatchEvent(new Event('scroll'))
      scrollEl.scrollTop = 3190
      scrollEl.dispatchEvent(new Event('scroll'))
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(expandNewerWindow).toHaveBeenCalledTimes(1)
    expect(showEarlier).not.toHaveBeenCalled()

    // Releasing away from both edges loads nothing.
    expandNewerWindow.mockClear()
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      scrollEl.scrollTop = 0
      scrollEl.dispatchEvent(new Event('scroll'))
      scrollEl.scrollTop = 1000
      scrollEl.dispatchEvent(new Event('scroll'))
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(showEarlier).not.toHaveBeenCalled()
    expect(expandNewerWindow).not.toHaveBeenCalled()

    // Short historical window within both edges loads only one direction.
    setBox(scrollEl, { clientHeight: 800, scrollHeight: 820, scrollTop: 10 })
    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
      scrollEl.scrollTop = 0
      scrollEl.dispatchEvent(new Event('scroll'))
      scrollEl.scrollTop = 15
      scrollEl.dispatchEvent(new Event('scroll'))
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })
    expect(showEarlier.mock.calls.length + expandNewerWindow.mock.calls.length).toBe(1)

    unmount()
    scrollEl.remove()
  })

  it('keeps the first deferred scrollHeight across streamed growth and a second deferral in the same hold', () => {
    const scrollEl = window.document.createElement('div')
    const contentEl = window.document.createElement('div')
    scrollEl.appendChild(contentEl)
    setBox(scrollEl, { clientHeight: 500, scrollHeight: 1000, scrollTop: 0 })
    window.document.body.appendChild(scrollEl)
    const hold = { active: true, set: vi.fn() }
    const stick = {
      scrollRef: { current: scrollEl },
      contentRef: { current: contentEl },
      scrollToBottom: vi.fn(),
      state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
    } as unknown as StickToBottomInstance

    function PinHarness() {
      const clearanceRef = useRef<HTMLDivElement | null>(null)
      const isRunningRef = useRef(false)
      const liveScrollStateRef = useRef<ThreadScrollState>({ fromBottom: 200, kind: 'offset' })
      const loadSettledRef = useRef(false)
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
    const { unmount } = render(<PinHarness />)

    const applyRestoreRef = { current: null as (() => void) | null }
    const loadSettledRef = { current: false }
    const restoreFromBottomRef = { current: 200 as number | null }

    act(() => {
      scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
    })

    // First prepend commits at scrollHeight=1000 while thumb is held still.
    const stop1 = applyOrDeferPrependRestore({
      applyRestoreRef,
      capturedAnchor: 200,
      el: scrollEl,
      loadSettledRef,
      restoreFromBottom: 200,
      restoreFromBottomRef
    })

    // +300px streams in below during the hold; a second transcript change re-runs the effect.
    setBox(scrollEl, { clientHeight: 500, scrollHeight: 1300, scrollTop: 0 })
    stop1?.()
    const stop2 = applyOrDeferPrependRestore({
      applyRestoreRef,
      capturedAnchor: 200,
      el: scrollEl,
      loadSettledRef,
      restoreFromBottom: 200,
      restoreFromBottomRef
    })

    // Another +200px streams in before release.
    setBox(scrollEl, { clientHeight: 500, scrollHeight: 1500, scrollTop: 0 })
    act(() => {
      window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
    })

    expect(scrollEl.scrollTop).toBe(800)
    expect(restoreFromBottomRef.current).toBeNull()
    expect(loadSettledRef.current).toBe(true)
    stop2?.()

    // A deferral dropped mid-press (session switch) leaves nothing for a later press with the same anchor.
    const press = (scrollHeight: number, midPress: (stop?: () => void) => void) => {
      restoreFromBottomRef.current = 200
      setBox(scrollEl, { clientHeight: 500, scrollHeight, scrollTop: 0 })
      act(() => {
        scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
        midPress(
          applyOrDeferPrependRestore({
            applyRestoreRef,
            capturedAnchor: 200,
            el: scrollEl,
            loadSettledRef,
            restoreFromBottom: 200,
            restoreFromBottomRef
          })
        )
        window.document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }))
      })
    }
    press(1000, stop => stop?.())
    expect(scrollEl.scrollTop).toBe(0)
    press(2000, () => undefined)
    expect(scrollEl.scrollTop).toBe(1800)

    unmount()
    scrollEl.remove()
  })

  it.each([
    { anchor: 1000, end: 'mouseup', expected: 800, moveTo: null, reader: 'holds still' },
    { anchor: 1000, end: 'pointercancel', expected: 800, moveTo: null, reader: 'holds still' },
    { anchor: 1000, end: 'mouseup', expected: 60, moveTo: 60, reader: 'drags between the updates' },
    { anchor: 960, end: 'mouseup', expected: 0, moveTo: null, reader: 'dragged before the prepend landed' }
  ])(
    'judges a held prepend by its first landing when a second update re-measures it: $reader, $end',
    ({ anchor, end, expected, moveTo }) => {
      const inertObserver = globalThis.ResizeObserver
      const resizeCallbacks = new Set<() => void>()
      globalThis.ResizeObserver = class {
        private readonly run: () => void
        constructor(callback: ResizeObserverCallback) {
          this.run = () => callback([], this as unknown as ResizeObserver)
        }
        disconnect() {
          resizeCallbacks.delete(this.run)
        }
        observe() {
          resizeCallbacks.add(this.run)
        }
        unobserve() {}
      } as unknown as typeof ResizeObserver

      const scrollEl = window.document.createElement('div')
      const contentEl = window.document.createElement('div')
      scrollEl.appendChild(contentEl)
      window.document.body.appendChild(scrollEl)
      setBox(scrollEl, { clientHeight: 500, scrollHeight: 1000, scrollTop: 0 })
      const hold = { active: true, set: vi.fn() }
      const stick = {
        scrollRef: { current: scrollEl },
        contentRef: { current: contentEl },
        scrollToBottom: vi.fn(),
        state: { animation: undefined, escapedFromLock: false, ignoreEscapes: false, resizeDifference: 0 }
      } as unknown as StickToBottomInstance
      const applyRestoreRef = { current: null as (() => void) | null }
      const clearanceRef = { current: null }
      const isRunningRef = { current: true }
      const isSelecting = () => false
      const liveScrollStateRef = { current: { fromBottom: 500, kind: 'offset' } as ThreadScrollState }
      const loadSettledRef = { current: true }
      const restoreFromBottomRef = { current: null as number | null }
      const landings: number[] = []

      // The transcript's own order: the resize pin tracks the live position, the commit reads its landing from it.
      function Harness({ structure }: { structure: string }) {
        useThreadResizePin({
          clearanceRef,
          hold,
          isHistorical: false,
          isRunningRef,
          isSelecting,
          liveScrollStateRef,
          loadSettledRef,
          paneVisible: true,
          stick
        })
        useLayoutEffect(() => {
          const capturedAnchor = restoreFromBottomRef.current

          const restoreFromBottom = prependLandingFromBottom(
            capturedAnchor,
            liveScrollStateRef.current,
            scrollEl.clientHeight,
            { settled: loadSettledRef.current, target: THREAD_SCROLL_BOTTOM }
          )

          if (restoreFromBottom === null) {
            return
          }

          landings.push(restoreFromBottom)

          return applyOrDeferPrependRestore({
            applyRestoreRef,
            capturedAnchor,
            el: scrollEl,
            loadSettledRef,
            restoreFromBottom,
            restoreFromBottomRef
          })
        }, [structure])

        return null
      }

      const grow = (scrollHeight: number) => {
        setBox(scrollEl, { clientHeight: 500, scrollHeight, scrollTop: scrollEl.scrollTop })
        resizeCallbacks.forEach(run => run())
      }

      const { rerender, unmount } = render(<Harness structure="initial" />)

      try {
        act(() => {
          scrollEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))
        })
        restoreFromBottomRef.current = anchor

        // 800px of older rows land above, then 300px streams in below.
        setBox(scrollEl, { clientHeight: 500, scrollHeight: 1800, scrollTop: 0 })
        rerender(<Harness structure="prepend" />)
        grow(1800)
        grow(2100)

        if (moveTo !== null) {
          scrollEl.scrollTop = moveTo
          scrollEl.dispatchEvent(new Event('scroll'))
        }

        // A new message re-runs the commit effect against the re-measured position.
        rerender(<Harness structure="prepend+message" />)
        expect(landings).toEqual([1000, 2100 - (moveTo ?? 0)])
        grow(2300)
        act(() => {
          window.document.dispatchEvent(new MouseEvent(end, { bubbles: true, button: 0 }))
        })

        expect(scrollEl.scrollTop).toBe(expected)
        expect(restoreFromBottomRef.current).toBeNull()
      } finally {
        unmount()
        scrollEl.remove()
        globalThis.ResizeObserver = inertObserver
      }
    }
  )
})
