// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { tabStripScrollLeft, useActiveTabVisible } from './tab-strip-scroll'

describe('tabStripScrollLeft', () => {
  // 300px window over 900px of tabs + "+" → 600px of scroll range.
  const strip = (over: Partial<Parameters<typeof tabStripScrollLeft>[0]> = {}) =>
    tabStripScrollLeft({
      clientWidth: 300,
      last: false,
      scrollLeft: 0,
      scrollWidth: 900,
      tabEnd: 0,
      tabStart: 0,
      ...over
    })

  it('scrolls to the end for the last tab so the "+" comes with it', () => {
    expect(strip({ last: true, scrollLeft: 0, tabEnd: 880, tabStart: 780 })).toBe(600)
  })

  it('keeps the last tab whole when the strip cannot fit it and the "+" together', () => {
    // 100px window, 120px last tab at 760 + 20px "+": the end would cut the title.
    expect(strip({ clientWidth: 100, last: true, tabEnd: 880, tabStart: 760 })).toBe(760)
  })

  it('leaves the offset alone when the tab is already fully visible', () => {
    expect(strip({ scrollLeft: 200, tabEnd: 400, tabStart: 300 })).toBe(200)
  })

  it('scrolls left to the tab start when it sits before the window', () => {
    expect(strip({ scrollLeft: 400, tabEnd: 200, tabStart: 100 })).toBe(100)
  })

  it('scrolls right just far enough to reveal a tab past the window', () => {
    expect(strip({ scrollLeft: 0, tabEnd: 450, tabStart: 350 })).toBe(150)
  })

  it('never exceeds the scrollable range', () => {
    expect(strip({ last: true, scrollWidth: 250 })).toBe(0)
    expect(strip({ scrollLeft: 0, tabEnd: 1200, tabStart: 1100 })).toBe(600)
  })
})

describe('useActiveTabVisible', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    window.document.body.replaceChildren()
  })

  it('re-reveals the active tab when the strip narrows after the first scroll', () => {
    // Real cause: scrolling makes the overflow chevrons mount, they take their
    // width out of the scroller, and the selected last tab ends up clipped.
    const observers: (() => void)[] = []
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: () => void) {
          observers.push(callback)
        }
        disconnect() {}
        observe() {}
        unobserve() {}
      }
    )

    const scroller = window.document.createElement('div')
    const tab = window.document.createElement('div')
    tab.dataset.treeTab = 'trace'
    scroller.append(tab)
    window.document.body.append(scroller)

    // 212px of content (tab at 105..188 + "+"); the scroller starts 182px wide.
    let clientWidth = 182
    Object.defineProperty(scroller, 'clientWidth', { get: () => clientWidth })
    Object.defineProperty(scroller, 'scrollWidth', { get: () => 212 })
    scroller.getBoundingClientRect = () => ({ left: 0 }) as DOMRect
    tab.getBoundingClientRect = () => ({ left: 105 - scroller.scrollLeft, width: 83 }) as DOMRect

    renderHook(() => useActiveTabVisible({ current: scroller }, 'trace', { enabled: true, last: true, tabCount: 2 }))
    expect(scroller.scrollLeft).toBe(30)

    // Both chevrons mount: 48px leave the scroller.
    clientWidth = 134

    for (const notify of observers) {
      notify()
    }

    expect(scroller.scrollLeft).toBe(78)
  })
})
