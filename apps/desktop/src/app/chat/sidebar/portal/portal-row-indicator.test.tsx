// @vitest-environment jsdom
import { act, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type TitleRevealMaskState, useTitleRevealMask } from './portal-row-indicator'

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

  fire(target: Element, width: number) {
    this.callback(
      [{ contentRect: { width } as DOMRect, target } as ResizeObserverEntry],
      this as unknown as ResizeObserver
    )
  }
}

let api: TitleRevealMaskState

function Row({ tick }: { tick: number }) {
  api = useTitleRevealMask()

  return (
    <span data-testid="title" data-tick={tick} ref={api.titleRef}>
      A title the status label can cover
    </span>
  )
}

function mountRow() {
  vi.stubGlobal('ResizeObserver', TestResizeObserver)

  const view = render(<Row tick={0} />)
  const title = view.getByTestId('title')

  return { ...view, title }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('useTitleRevealMask width tracking', () => {
  it('never reads clientWidth from a render, only from the shared resize observer', () => {
    const { rerender, title } = mountRow()
    let reads = 0

    Object.defineProperty(title, 'clientWidth', {
      configurable: true,
      get: () => {
        reads += 1

        return 260
      }
    })

    for (let tick = 1; tick <= 10; tick += 1) {
      rerender(<Row tick={tick} />)
    }

    expect(reads).toBe(0)
  })

  it('reveals from the width the observer reported before the label shrank', () => {
    const { title } = mountRow()

    Object.defineProperty(title, 'clientWidth', { configurable: true, get: () => 300 })
    Object.defineProperty(title, 'scrollWidth', { configurable: true, get: () => 1000 })

    const observer = TestResizeObserver.all.find(entry => entry.targets.has(title))
    expect(observer).toBeTruthy()

    // The label still covers 40px of the title; this is the frame before it shrinks.
    act(() => observer!.fire(title, 260))

    act(() => api.onTransitionStart(0))

    const style = api.titleStyle as Record<string, string> | undefined
    expect(api.revealing).toBe(true)
    expect(style?.['--rv-from']).toBe(`${260 + 32}px`)
    expect(style?.['--rv-to']).toBe('300px')
  })
})
