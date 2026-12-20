import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $threadJumpButtonVisibleBySession, $threadScrolledUpBySession, resetThreadScroll } from '@/store/thread-scroll'

import {
  COMPOSER_UNDIM_AFTER_STALL_MS,
  JUMP_BUTTON_HIDE_THRESHOLD_PX,
  JUMP_BUTTON_SHOW_THRESHOLD_PX,
  resolveThreadJumpButtonVisibility,
  threadScrollDistanceFromElement,
  useThreadBottomFollow
} from './use-thread-bottom-follow'

const SESSION = 'session-scroll'

type ObserverRecord = { callback: ResizeObserverCallback; targets: Element[] }

let observers: ObserverRecord[] = []

class TestResizeObserver {
  readonly targets: Element[] = []

  constructor(private readonly callback: ResizeObserverCallback) {
    observers.push(this as unknown as ObserverRecord)
  }

  disconnect() {}

  observe(target: Element) {
    this.targets.push(target)
  }

  unobserve() {}
}

function setMetrics(element: HTMLElement, distanceFromBottom: number, scrollHeight = 2000, clientHeight = 500) {
  Object.defineProperty(element, 'scrollHeight', { configurable: true, value: scrollHeight })
  Object.defineProperty(element, 'clientHeight', { configurable: true, value: clientHeight })
  // A positive distance is a real reading offset; distance 0 may be either the
  // true bottom or elastic overscroll past it — both clamp to 0.
  element.scrollTop = scrollHeight - clientHeight - distanceFromBottom
}

const scroll = (element: HTMLElement) => {
  element.dispatchEvent(new Event('scroll'))
}

const resizeTarget = (target: Element) => {
  for (const observer of observers) {
    if (observer.targets.includes(target)) {
      observer.callback([{ target } as ResizeObserverEntry], observer as unknown as ResizeObserver)
    }
  }
}

function mountFollow(initial: { isAtBottom: boolean; isHistorical?: boolean; paneVisible?: boolean }) {
  const scrollElement = window.document.createElement('div')
  const contentElement = window.document.createElement('div')
  const scrollRef = { current: scrollElement }
  const contentRef = { current: contentElement }
  const requestToLatest = vi.fn()

  const view = renderHook(
    ({
      isAtBottom,
      isHistorical = false,
      paneVisible = true
    }: {
      isAtBottom: boolean
      isHistorical?: boolean
      paneVisible?: boolean
    }) =>
      useThreadBottomFollow({
        contentRef,
        isAtBottom,
        isHistorical,
        paneVisible,
        requestToLatest,
        scrollRef,
        scrollSessionId: SESSION,
        scrollToBottomUnlessSelecting: vi.fn()
      }),
    { initialProps: initial }
  )

  return { ...view, contentElement, requestToLatest, scrollElement }
}

const jumpVisible = () => Boolean($threadJumpButtonVisibleBySession.get()[SESSION])
const composerDimmed = () => Boolean($threadScrolledUpBySession.get()[SESSION])

beforeEach(() => {
  vi.useFakeTimers()
  observers = []
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  resetThreadScroll(SESSION)
})

afterEach(() => {
  cleanup()
  resetThreadScroll(SESSION)
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('resolveThreadJumpButtonVisibility', () => {
  it('uses 48px to appear, keeps the latch between 17 and 48px, and hides at 16px', () => {
    const at = (distanceFromBottom: number, visible = false) =>
      resolveThreadJumpButtonVisibility({ distanceFromBottom, isAtBottom: false, isHistorical: false, visible })

    expect(at(JUMP_BUTTON_SHOW_THRESHOLD_PX)).toBe(false)
    expect(at(JUMP_BUTTON_SHOW_THRESHOLD_PX + 1)).toBe(true)
    expect(at(JUMP_BUTTON_HIDE_THRESHOLD_PX + 1, true)).toBe(true)
    expect(at(JUMP_BUTTON_HIDE_THRESHOLD_PX + 1)).toBe(false)
    expect(at(JUMP_BUTTON_HIDE_THRESHOLD_PX, true)).toBe(false)
  })

  it('always shows while viewing a historical window and always hides at the live bottom', () => {
    expect(
      resolveThreadJumpButtonVisibility({
        distanceFromBottom: 0,
        isAtBottom: true,
        isHistorical: true,
        visible: false
      })
    ).toBe(true)

    expect(
      resolveThreadJumpButtonVisibility({
        distanceFromBottom: 10_000,
        isAtBottom: true,
        isHistorical: false,
        visible: true
      })
    ).toBe(false)
  })
})

describe('threadScrollDistanceFromElement', () => {
  it('clamps elastic overscroll past the bottom edge to zero', () => {
    expect(threadScrollDistanceFromElement({ clientHeight: 500, scrollHeight: 2000, scrollTop: 1560 })).toBe(0)
    expect(threadScrollDistanceFromElement({ clientHeight: 500, scrollHeight: 2000, scrollTop: 1400 })).toBe(100)
  })
})

describe('useThreadBottomFollow', () => {
  it('never publishes a flash for trackpad bounce, jitter, or sub-threshold offsets', () => {
    const { contentElement, rerender, scrollElement } = mountFollow({ isAtBottom: true })
    const visibility = vi.fn()
    const dim = vi.fn()

    $threadJumpButtonVisibleBySession.subscribe(visibility)
    $threadScrolledUpBySession.subscribe(dim)
    // Nanostores delivers the current value on subscribe; only later writes count.
    visibility.mockClear()
    dim.mockClear()

    // Elastic overscroll bounces back to max: distance clamps to 0 throughout.
    setMetrics(scrollElement, 0, 2000, 500)
    scrollElement.scrollTop = 1540

    scroll(scrollElement)
    scrollElement.scrollTop = 1500
    scroll(scrollElement)

    // The library's wheel handler flips isAtBottom false on a finger-lift while
    // still exactly at the bottom; nothing may publish.
    rerender({ isAtBottom: false })
    scroll(scrollElement)
    rerender({ isAtBottom: true })
    rerender({ isAtBottom: false })
    scroll(scrollElement)

    // Sub-threshold offsets likewise stay invisible.
    setMetrics(scrollElement, JUMP_BUTTON_SHOW_THRESHOLD_PX)
    scroll(scrollElement)
    setMetrics(scrollElement, 30)
    scroll(scrollElement)
    resizeTarget(contentElement)

    expect(visibility).not.toHaveBeenCalled()
    expect(dim).not.toHaveBeenCalled()
    expect(jumpVisible()).toBe(false)
    expect(composerDimmed()).toBe(false)
  })

  it('reveals the pill and dims the composer past 48px, then undims after the stall', () => {
    const { scrollElement } = mountFollow({ isAtBottom: false })

    setMetrics(scrollElement, JUMP_BUTTON_SHOW_THRESHOLD_PX + 12)
    scroll(scrollElement)

    expect(jumpVisible()).toBe(true)
    expect(composerDimmed()).toBe(true)

    act(() => {
      vi.advanceTimersByTime(COMPOSER_UNDIM_AFTER_STALL_MS - 1)
    })

    expect(composerDimmed()).toBe(true)

    act(() => {
      vi.advanceTimersByTime(1)
    })

    expect(composerDimmed()).toBe(false)
    expect(jumpVisible()).toBe(true)

    // A new scroll re-dims the composer and re-arms the stall timer.
    act(() => scroll(scrollElement))

    expect(composerDimmed()).toBe(true)
    expect(jumpVisible()).toBe(true)
  })

  it('keeps the pill visible between 48px and 17px and hides it at 16px', () => {
    const { scrollElement } = mountFollow({ isAtBottom: false })

    setMetrics(scrollElement, 120)
    scroll(scrollElement)
    expect(jumpVisible()).toBe(true)

    for (const distance of [JUMP_BUTTON_SHOW_THRESHOLD_PX + 1, 32, JUMP_BUTTON_HIDE_THRESHOLD_PX + 1]) {
      setMetrics(scrollElement, distance)
      scroll(scrollElement)
      expect(jumpVisible()).toBe(true)
    }

    setMetrics(scrollElement, JUMP_BUTTON_HIDE_THRESHOLD_PX)
    scroll(scrollElement)

    expect(jumpVisible()).toBe(false)
    expect(composerDimmed()).toBe(false)
  })

  it('hides the pill the moment the live bottom is re-acquired', () => {
    const { rerender, scrollElement } = mountFollow({ isAtBottom: false })

    setMetrics(scrollElement, 400)
    scroll(scrollElement)
    expect(jumpVisible()).toBe(true)

    rerender({ isAtBottom: true })

    expect(jumpVisible()).toBe(false)
    expect(composerDimmed()).toBe(false)
  })

  it('reveals the pill when content growth pushes an escaped reader past the threshold', () => {
    const { contentElement, scrollElement } = mountFollow({ isAtBottom: false })

    setMetrics(scrollElement, 24, 1024, 500)
    scroll(scrollElement)

    expect(jumpVisible()).toBe(false)

    // Streaming growth without any scroll event: only observers watching content fire.
    setMetrics(scrollElement, 220, 1220, 500)
    act(() => resizeTarget(contentElement))

    expect(jumpVisible()).toBe(true)
    expect(composerDimmed()).toBe(true)
  })

  it('always shows the pill for a historical window even at distance zero', () => {
    const { scrollElement } = mountFollow({ isAtBottom: true, isHistorical: true })

    setMetrics(scrollElement, 0)
    scroll(scrollElement)

    expect(jumpVisible()).toBe(true)
  })

  it('does not flash a short, non-overflowing chat', () => {
    const { scrollElement } = mountFollow({ isAtBottom: false })

    setMetrics(scrollElement, 0, 300, 500)
    scroll(scrollElement)

    expect(jumpVisible()).toBe(false)
    expect(composerDimmed()).toBe(false)
  })

  it('clamps top-edge elastic overscroll (negative scrollTop) on short threads', () => {
    const { scrollElement } = mountFollow({ isAtBottom: false })

    Object.defineProperty(scrollElement, 'scrollHeight', { configurable: true, value: 510 })
    Object.defineProperty(scrollElement, 'clientHeight', { configurable: true, value: 500 })
    scrollElement.scrollTop = -45
    scroll(scrollElement)

    expect(threadScrollDistanceFromElement(scrollElement)).toBe(10)
    expect(jumpVisible()).toBe(false)
  })

  it('attaches no ResizeObserver on the live-bottom fast path or while hidden', () => {
    mountFollow({ isAtBottom: true, isHistorical: false, paneVisible: true })
    expect(observers).toHaveLength(0)

    mountFollow({ isAtBottom: false, isHistorical: false, paneVisible: false })
    expect(observers).toHaveLength(0)
  })
})
