import { act, cleanup, fireEvent, render } from '@testing-library/react'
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
  vi.useRealTimers()
  vi.restoreAllMocks()
  cleanup()
  vi.unstubAllGlobals()
})

let hold: (id: string) => void = () => undefined

function Strip({ active = 'b' }) {
  const ref = useRef<HTMLDivElement | null>(null)
  const { barProps, holdTab } = useActiveTabVisible(ref, active, { enabled: true, shown: ['a', 'b'] })
  hold = holdTab

  return (
    <div ref={ref} {...barProps}>
      <div data-tree-tab="a" />
      <div data-tree-tab="b" />
    </div>
  )
}

function mountStrip(active?: string) {
  const proto = HTMLElement.prototype
  vi.spyOn(proto, 'clientWidth', 'get').mockReturnValue(300)
  vi.spyOn(proto, 'scrollWidth', 'get').mockImplementation(() => contentWidth)
  vi.spyOn(proto, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const scroller = this.querySelector('[data-tree-tab]') ? this : null
    // The strip starts 50px into the page. An element that is out of it measures 0.
    const left = scroller ? 50 : 50 + contentWidth - tabWidth - (this.parentElement?.scrollLeft ?? 0)

    return (this.isConnected ? { left, width: scroller ? 300 : tabWidth } : { left: 0, width: 0 }) as DOMRect
  })
  const { container, rerender } = render(<Strip active={active} />)
  const strip = container.firstElementChild as HTMLDivElement

  return Object.assign(strip, { open: (id: string) => rerender(<Strip active={id} />) })
}

/** A press that opens the last tab, which the strip cuts off. */
function press(strip: ReturnType<typeof mountStrip>) {
  fireEvent.pointerDown(strip.lastElementChild!)
  fireEvent.pointerUp(strip.lastElementChild!)
  hold('b')
  strip.open('b')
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

it('shows a pressed tab whole once a double-click can no longer follow its last release', () => {
  vi.useFakeTimers()
  const strip = mountStrip('none')

  press(strip)
  // What is left of a scroll that the press ended.
  fireEvent.scroll(strip)
  vi.advanceTimersByTime(499)
  fireEvent.pointerDown(strip.lastElementChild!)
  vi.advanceTimersByTime(2000)
  press(strip)
  vi.advanceTimersByTime(499)
  expect(strip.scrollLeft).toBe(0)

  vi.advanceTimersByTime(1)
  expect(strip.scrollLeft).toBe(300)
})

it('waits while a finger pans the strip', () => {
  vi.useFakeTimers()
  const strip = mountStrip('none')

  press(strip)
  fireEvent.pointerDown(strip.firstElementChild!)
  fireEvent.pointerCancel(strip.firstElementChild!, { pointerType: 'touch' })
  vi.advanceTimersByTime(2000)
  expect(strip.scrollLeft).toBe(0)

  fireEvent.touchEnd(strip.firstElementChild!)
  vi.advanceTimersByTime(500)
  expect(strip.scrollLeft).toBe(300)
})

it('ignores a trackpad that trembles under the resting finger', () => {
  vi.useFakeTimers()
  const strip = mountStrip('none')
  const scrolls = vi.fn()
  strip.addEventListener('wheel', scrolls)

  press(strip)
  const moved = [3, -3, 3, -3, 3].map(deltaX => fireEvent.wheel(strip, { deltaX }))
  expect(moved).not.toContain(true)
  expect(scrolls).not.toHaveBeenCalled()

  vi.advanceTimersByTime(500)
  expect(strip.scrollLeft).toBe(300)
})

it('shows a pressed tab whole on time while the user already clicks elsewhere', () => {
  vi.useFakeTimers()
  const strip = mountStrip('none')

  press(strip)
  vi.advanceTimersByTime(499)
  fireEvent.pointerDown(strip.parentElement!)
  fireEvent.pointerUp(strip.parentElement!)
  vi.advanceTimersByTime(1)

  expect(strip.scrollLeft).toBe(300)
})

it.each(['Enter', 'ArrowLeft', 'Tab'])('shows a pressed tab whole at once when the keyboard takes over: %s', key => {
  vi.useFakeTimers()
  const strip = mountStrip('none')

  press(strip)
  fireEvent.keyDown(strip, { key: 'Shift' })
  expect(strip.scrollLeft).toBe(0)

  fireEvent.keyDown(strip, { key })
  expect(strip.scrollLeft).toBe(300)
})

it('leaves the strip where the user scrolls it right after a press', () => {
  vi.useFakeTimers()
  const strip = mountStrip('none')

  press(strip)
  fireEvent.wheel(strip, { deltaX: -260 })
  strip.scrollLeft = 40
  fireEvent.scroll(strip)
  vi.advanceTimersByTime(500)

  expect(strip.scrollLeft).toBe(40)
})

it('shows a pressed tab at once when it is opened again from elsewhere', () => {
  vi.useFakeTimers()
  const strip = mountStrip('none')

  press(strip)
  strip.open('a')
  strip.scrollLeft = 0
  strip.open('b')

  expect(strip.scrollLeft).toBe(300)
})

it('shows a pressed tab whole after its element was replaced', () => {
  vi.useFakeTimers()
  const strip = mountStrip('none')

  press(strip)
  // As when a draft becomes a saved chat and its tab gets a menu.
  strip.lastElementChild!.replaceWith(strip.lastElementChild!.cloneNode())
  act(() => resize())
  vi.advanceTimersByTime(500)

  expect(strip.scrollLeft).toBe(300)
})

it('keeps following a tab whose element was replaced while the strip scrolled', () => {
  const strip = mountStrip('a')

  strip.firstElementChild!.replaceWith(strip.firstElementChild!.cloneNode())
  fireEvent.scroll(strip)
  tabWidth = 140
  contentWidth = 640
  act(() => resize())

  expect(strip.scrollLeft).toBe(340)
})
