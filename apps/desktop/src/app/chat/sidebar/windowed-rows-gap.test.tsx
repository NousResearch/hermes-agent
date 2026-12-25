import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { WindowedRows } from './windowed-rows'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('updates the virtual scroll height after the mounted list gap changes', () => {
  const observers = new Set<{ callback: ResizeObserverCallback; targets: Set<Element> }>()
  vi.stubGlobal(
    'ResizeObserver',
    class {
      private readonly targets = new Set<Element>()

      constructor(callback: ResizeObserverCallback) {
        observers.add({ callback, targets: this.targets })
      }

      disconnect() {
        this.targets.clear()
      }

      observe(target: Element) {
        this.targets.add(target)
      }

      unobserve(target: Element) {
        this.targets.delete(target)
      }
    }
  )

  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
    return this.style.overflowY === 'auto' ? 400 : 40
  })
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(240)
  let gap = 8
  const computedStyle = window.getComputedStyle
  vi.spyOn(window, 'getComputedStyle').mockImplementation(element => {
    const style = computedStyle(element)

    if (element.getAttribute('data-slot') === 'windowed-rows') {
      style.rowGap = `${gap}px`
    }

    return style
  })

  const keys = Array.from({ length: 100 }, (_, index) => String(index))
  const { container } = render(
    <div style={{ overflowY: 'auto' }}>
      <div>
        <WindowedRows keys={keys} renderRow={index => <div>{keys[index]}</div>} />
      </div>
    </div>
  )
  const list = container.querySelector<HTMLElement>('[data-slot="windowed-rows"]')!
  const readHeight = () =>
    parseFloat(list.style.paddingTop) +
    parseFloat(list.style.paddingBottom) +
    list.childElementCount * 40 +
    (list.childElementCount - 1) * gap

  expect(list.childElementCount).toBeLessThan(keys.length)
  expect(readHeight()).toBe(100 * 40 + 99 * 8)

  gap = 24
  act(() => {
    for (const { callback, targets } of observers) {
      if (targets.has(list)) {
        callback([], {} as ResizeObserver)
      }
    }
  })

  expect(readHeight()).toBe(100 * 40 + 99 * 24)
})
