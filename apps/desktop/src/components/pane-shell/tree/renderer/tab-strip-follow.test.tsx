import { act, cleanup, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useActiveTabVisible } from './tab-strip-scroll'

// A 300px strip, scrolled to its end, whose last (active) tab then grows — the title and status
// mark a sent chat puts in its tab — with no scroll event of its own.
let resize: () => void = () => undefined
let tabWidth = 100
let contentWidth = 600

beforeEach(() => {
  resize = () => undefined
  tabWidth = 100
  contentWidth = 600
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(callback: () => void) {
        resize = callback
      }
      observe() {}
      disconnect() {}
    }
  )
})

afterEach(() => {
  vi.restoreAllMocks()
  cleanup()
  vi.unstubAllGlobals()
})

function Strip() {
  const ref = useRef<HTMLDivElement | null>(null)
  useActiveTabVisible(ref, 'b', { enabled: true, last: true, tabCount: 2 })

  return (
    <div ref={ref}>
      <div data-tree-tab="a" />
      <div data-tree-tab="b" />
    </div>
  )
}

function mountStrip() {
  const proto = HTMLElement.prototype
  vi.spyOn(proto, 'clientWidth', 'get').mockReturnValue(300)
  vi.spyOn(proto, 'scrollWidth', 'get').mockImplementation(() => contentWidth)
  vi.spyOn(proto, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const scroller = this.querySelector('[data-tree-tab]') ? this : null
    const left = scroller ? 0 : contentWidth - tabWidth - (this.parentElement?.scrollLeft ?? 0)

    return { left, width: scroller ? 300 : tabWidth } as DOMRect
  })
  const { container } = render(<Strip />)

  return container.firstElementChild as HTMLDivElement
}

it('keeps the last tab and its "+" in view when the tab grows without a scroll', () => {
  const strip = mountStrip()
  expect(strip.scrollLeft).toBe(300)

  tabWidth = 140
  contentWidth = 640
  act(() => resize())

  expect(strip.scrollLeft).toBe(340)
})

it('leaves the strip where the user scrolled it', () => {
  const strip = mountStrip()

  strip.scrollLeft = 0
  strip.dispatchEvent(new Event('scroll'))
  tabWidth = 140
  contentWidth = 640
  act(() => resize())

  expect(strip.scrollLeft).toBe(0)
})

// At 125% the browser stores 300 as 300.2; a right-to-left strip stops a pixel short of its rounded width.
it.each([0.2, -1])('keeps following where the offset reads back %d off', off => {
  const strip = mountStrip()
  // The browser fires its own scroll event for the write.
  let stored = strip.scrollLeft + off
  Object.defineProperty(strip, 'scrollLeft', {
    configurable: true,
    get: () => stored,
    set: (value: number) => {
      stored = value + off
    }
  })
  strip.dispatchEvent(new Event('scroll'))

  tabWidth = 140
  contentWidth = 640
  act(() => resize())

  expect(strip.scrollLeft).toBeCloseTo(340 + off)
})

it('keeps following across a direction switch, whose reset of the offset is not a user scroll', () => {
  const strip = mountStrip()
  expect(strip.scrollLeft).toBe(300)

  // The browser resets the offset on a switch to right-to-left and fires a scroll for it.
  strip.style.direction = 'rtl'
  strip.scrollLeft = 0
  strip.dispatchEvent(new Event('scroll'))
  strip.style.direction = 'ltr'
  strip.scrollLeft = 0
  strip.dispatchEvent(new Event('scroll'))

  tabWidth = 140
  contentWidth = 640
  act(() => resize())

  expect(strip.scrollLeft).toBe(340)
})
